import os
import tempfile
import subprocess
import shutil
import re
import logging
import warnings
from .validators import require_float_gt, require_int_ge, require_optional_int_ge

logger = logging.getLogger(__name__)


def _run_ffmpeg_command(cmd, quiet=True):
    stdout = subprocess.DEVNULL if quiet else None
    stderr = subprocess.DEVNULL if quiet else None
    subprocess.run(cmd, check=True, stdout=stdout, stderr=stderr)


def extract_audio(input_path, output_path=None):
    """Extracts audio from video file and returns path to a temporary WAV file."""
    temp_wav = output_path or tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_path, "-acodec", "pcm_s16le", temp_wav],
            check=True,
            capture_output=True,
            text=True,
        )
        return temp_wav
    except Exception as e:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
        details = getattr(e, "stderr", None)
        if isinstance(details, bytes):
            details = details.decode(errors="replace")
        raise RuntimeError(f"FFmpeg error: {details if details else e}")

def cleanup_audio(path):
    """Removes the temporary audio file."""
    if path and os.path.exists(path):
        os.remove(path)

def get_duration(input_path):
    """Returns the duration of the input file in seconds."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", input_path],
            capture_output=True,
            text=True,
        )
        output = f"{result.stdout or ''}\n{result.stderr or ''}"
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:[.,]\d+)?)", output)
        if not match:
            raise ValueError("Duration field not found in ffmpeg output.")

        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3).replace(",", "."))
        return (hours * 3600) + (minutes * 60) + seconds
    except Exception as e:
        logger.warning(
            f"[AUDIO] Failed to probe input duration ({e}); "
            "reporting metrics as unknown"
        )
        return None


def _find_demucs_vocals_path(output_root):
    for root, _, files in os.walk(output_root):
        if "vocals.wav" in files:
            return os.path.join(root, "vocals.wav")
    return None


def _run_demucs_inprocess(input_path, model_name, output_root, device):
    from demucs import separate as demucs_separate

    demucs_device = "cuda" if device == "gpu" else "cpu"
    opts = [
        "-n",
        model_name,
        "--two-stems=vocals",
        input_path,
        "-o",
        output_root,
        "-d",
        demucs_device,
    ]
    try:
        # torchaudio>=2.9 routes save() through TorchCodec and emits these
        # compatibility warnings for Demucs' save options. Suppress only them.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"The 'encoding' parameter is not fully supported by TorchCodec AudioEncoder\.",
                category=UserWarning,
                module=r"torchaudio(\..*)?",
            )
            warnings.filterwarnings(
                "ignore",
                message=r"The 'bits_per_sample' parameter is not directly supported by TorchCodec AudioEncoder\.",
                category=UserWarning,
                module=r"torchaudio(\..*)?",
            )
            demucs_separate.main(opts)
    except SystemExit as e:
        raise RuntimeError(f"demucs exited with code {e.code}") from e


def run_separate_vocals(input_path, model_name="htdemucs", output_path=None, temp_manager=None, device="cpu"):
    """
    Uses Demucs to separate vocals and returns the path to the vocals-only file.
    """
    logger.info(f"[AUDIO] Separating vocals (demucs_model={model_name})")
    if temp_manager is not None:
        temp_out = temp_manager.new_dir(prefix="demucs_")
    else:
        temp_out = tempfile.mkdtemp(prefix="qwen_demucs_")

    def _separate_once(active_device):
        _run_demucs_inprocess(
            input_path=input_path,
            model_name=model_name,
            output_root=temp_out,
            device=active_device,
        )
        vocals_path = _find_demucs_vocals_path(temp_out)
        if not vocals_path:
            raise RuntimeError("demucs completed without producing vocals.wav")
        final_vocal_path = output_path or (input_path + ".vocals.wav")
        shutil.move(vocals_path, final_vocal_path)
        return final_vocal_path

    try:
        return _separate_once(device)
    except Exception as e:
        if device == "gpu":
            logger.warning(
                f"[AUDIO] Vocal separation failed on GPU ({e}); retrying on CPU"
            )
            try:
                return _separate_once("cpu")
            except Exception as cpu_error:
                logger.warning(
                    f"[AUDIO] Vocal separation failed on CPU ({cpu_error}); "
                    "using original audio"
                )
        else:
            logger.warning(f"[AUDIO] Vocal separation failed ({e}); using original audio")
    finally:
        shutil.rmtree(temp_out, ignore_errors=True)

    return input_path

def apply_eq_filter(input_path, hpf_freq=None, output_path=None):
    """
    Applies high-pass filtering to the audio for better speech detection.
    hpf_freq: High-pass filter cutoff frequency (e.g., 80 Hz)
    Returns path to the filtered audio file.
    """
    if hpf_freq is None:
        return input_path
    require_optional_int_ge("hpf_freq", hpf_freq, 20)
    
    filters = []
    if hpf_freq:
        filters.append(f"highpass=f={hpf_freq}")
        logger.info(f"[AUDIO] Applying high-pass filter (cutoff={hpf_freq}Hz)")
    
    filter_str = ",".join(filters)
    output_path = output_path or (input_path + ".eq.wav")
    
    try:
        _run_ffmpeg_command(
            ["ffmpeg", "-y", "-i", input_path, "-af", filter_str, "-acodec", "pcm_s16le", output_path],
            quiet=True,
        )
        return output_path
    except Exception as e:
        logger.warning(f"[AUDIO] EQ filter failed ({e}); using original audio")
        return input_path

def apply_loudness_norm_2pass(input_path, target_i=-16.0, target_tp=-1.0, target_lra=11.0, output_path=None):
    """
    Applies high-quality 2-pass EBU R128 loudness normalization.
    
    Pipeline:
    1. Pass 1: Analyze audio to measure integrated loudness (I), true peak (TP), and LRA.
    2. Pass 2: Apply loudnorm with measured values for high-precision normalization.
    """
    import json
    import re
    import subprocess
    
    logger.info(
        f"[AUDIO] Applying 2-pass loudness normalization "
        f"(target_i={target_i} LUFS, target_tp={target_tp} dBTP)"
    )
    
    output_path = output_path or (input_path + ".norm.wav")
    
    try:
        # Pass 1: Analyze
        logger.info("[AUDIO] Loudnorm pass 1: analyzing")
        analyze_filter = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json"
        
        cmd_pass1 = [
            "ffmpeg", "-y", "-i", input_path,
            "-af", analyze_filter,
            "-f", "null", "/dev/null"
        ]
        
        result = subprocess.run(cmd_pass1, capture_output=True, text=True)
        stderr_output = result.stderr
        
        # Parse JSON stats from loudnorm output
        json_match = re.search(r'\{[^{}]*"input_i"[^{}]*\}', stderr_output, re.DOTALL)
        
        if not json_match:
            logger.warning(
                "[AUDIO] Could not parse loudnorm pass 1 stats; "
                "using single-pass fallback"
            )
            _run_ffmpeg_command(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    input_path,
                    "-af",
                    f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}",
                    "-acodec",
                    "pcm_s16le",
                    output_path,
                ],
                quiet=True,
            )
            return output_path
        
        stats = json.loads(json_match.group())
        logger.info(
            f"[AUDIO] Loudnorm pass 1 input: "
            f"i={stats.get('input_i', 'N/A')} LUFS, "
            f"tp={stats.get('input_tp', 'N/A')} dBTP"
        )
        
        # Pass 2: Apply
        pass2_filter = (
            f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
            f"measured_I={stats.get('input_i', target_i)}:"
            f"measured_TP={stats.get('input_tp', target_tp)}:"
            f"measured_LRA={stats.get('input_lra', target_lra)}:"
            f"measured_thresh={stats.get('input_thresh', -24)}:"
            f"offset={stats.get('target_offset', 0)}:"
            f"linear=true"
        )
        
        logger.info("[AUDIO] Loudnorm pass 2: normalizing")
        _run_ffmpeg_command(
            ["ffmpeg", "-y", "-i", input_path, "-af", pass2_filter, "-acodec", "pcm_s16le", output_path],
            quiet=True,
        )
        
        return output_path
        
    except Exception as e:
        logger.warning(
            f"[AUDIO] 2-pass loudness normalization failed ({e}); "
            "using original audio"
        )
        return input_path

def split_audio_into_chunks(
    input_path,
    chunk_duration=60,
    min_chunk_duration=5.0,
    use_vad=False,
    temp_dir=None,
    vad_device="cpu",
    allow_online=False,
    vad_threshold=0.45,
    speech_pad_ms=150,
    vad_chunking_mode="speech_merge",
    vad_search_window=10.0,
):
    """
    Splits the audio into chunks of specified duration (seconds).
    Returns a list of (start_offset, chunk_path) tuples.
    If last chunk would be shorter than min_chunk_duration, it is merged into the previous chunk.
    If use_vad=True, uses Silero VAD for chunk boundaries.
    vad_threshold controls VAD speech sensitivity, and speech_pad_ms pads segment boundaries.
    vad_chunking_mode selects algorithm:
      - speech_merge: merge consecutive speech regions into target-sized chunks
      - silence_search: choose split points near silence around target points
    """
    valid_chunking_modes = ("speech_merge", "silence_search")
    require_int_ge("chunk_duration", chunk_duration, 5)
    require_float_gt("vad_threshold", vad_threshold, 0.0)
    if vad_threshold >= 1.0:
        raise ValueError(f"vad_threshold must be < 1.0 (got: {vad_threshold})")
    require_int_ge("speech_pad_ms", speech_pad_ms, 0)
    require_float_gt("vad_search_window", vad_search_window, 0.0)
    if vad_chunking_mode not in valid_chunking_modes:
        raise ValueError(
            f"vad_chunking_mode must be one of {valid_chunking_modes} "
            f"(got: {vad_chunking_mode})"
        )
    if vad_chunking_mode == "silence_search" and vad_search_window > chunk_duration:
        raise ValueError(
            f"vad_search_window must be <= chunk_duration in silence_search mode "
            f"(got vad_search_window={vad_search_window}, chunk_duration={chunk_duration})"
        )
    duration = get_duration(input_path)
    if duration is None:
        logger.warning("[AUDIO] Duration probe failed; using single-chunk fallback")
        return [(0.0, input_path)]
    if duration <= chunk_duration + 1.0: # Small margin
        return [(0.0, input_path)]
    
    chunk_boundaries = None

    if use_vad:
        _run_vad = None
        try:
            from .vad import find_chunk_boundaries_with_vad, release_vad_model

            def _run_vad(active_device):
                try:
                    return find_chunk_boundaries_with_vad(
                        input_path,
                        target_chunk_duration=chunk_duration,
                        min_chunk_duration=min_chunk_duration,
                        vad_onset=vad_threshold,
                        speech_pad_ms=speech_pad_ms,
                        chunking_mode=vad_chunking_mode,
                        vad_search_window=vad_search_window,
                        device=active_device,
                        allow_online=allow_online,
                    )
                finally:
                    release_vad_model(active_device)

            chunk_boundaries = _run_vad(vad_device)
        except Exception as e:
            if vad_device == "gpu" and _run_vad is not None:
                logger.warning(
                    f"[AUDIO] VAD chunking failed on GPU ({e}); retrying on CPU"
                )
                try:
                    chunk_boundaries = _run_vad("cpu")
                except Exception as cpu_error:
                    logger.warning(
                        f"[AUDIO] VAD chunking failed on CPU ({cpu_error}); "
                        "using fixed chunking"
                    )
                    chunk_boundaries = None
            else:
                logger.warning(
                    f"[AUDIO] VAD chunking failed ({e}); using fixed chunking"
                )
                chunk_boundaries = None
    
    # Fall back to fixed chunking if VAD not used or failed
    if chunk_boundaries is None:
        chunk_boundaries = []
        current_start = 0.0
        while current_start < duration:
            chunk_end = min(current_start + chunk_duration, duration)
            remaining = duration - chunk_end
            
            if 0 < remaining < min_chunk_duration:
                chunk_end = duration
            
            chunk_boundaries.append((current_start, chunk_end - current_start))
            current_start = chunk_end
            
            if current_start >= duration:
                break

    chunking_mode_used = (
        vad_chunking_mode if use_vad and chunk_boundaries is not None else "fixed"
    )
    logger.info(
        f"[AUDIO] Chunk boundary count: {len(chunk_boundaries)} "
        f"(mode={chunking_mode_used})"
    )
    
    if not chunk_boundaries:
        return [(0.0, input_path)]
    
    created_temp_dir = False
    if temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="qwen_chunks_")
        created_temp_dir = True
    chunks = []
    
    try:
        for i, (start, dur) in enumerate(chunk_boundaries):
            chunk_path = os.path.join(temp_dir, f"chunk_{i:03d}.wav")
            
            # Extract chunk using -ss (seek) and -t (duration)
            _run_ffmpeg_command(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    str(start),
                    "-t",
                    str(dur),
                    "-i",
                    input_path,
                    "-acodec",
                    "pcm_s16le",
                    chunk_path,
                ],
                quiet=True,
            )
            
            chunks.append((start, chunk_path))
            
        logger.info(f"[AUDIO] Chunk files generated: {len(chunks)}")
        return chunks
    except Exception as e:
        logger.warning(f"[AUDIO] Audio split failed ({e}); using full file")
        if created_temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        return [(0.0, input_path)]

def ensure_asr_format(input_path, output_path=None):
    """
    Converts audio to the standardized format required for VAD and ASR:
    16kHz, Mono, 16-bit PCM.
    Returns path to the standardized audio file.
    """
    logger.info("[AUDIO] Converting to ASR format (16kHz mono PCM)")
    output_path = output_path or (input_path + ".asr.wav")
    try:
        _run_ffmpeg_command(
            ["ffmpeg", "-y", "-i", input_path, "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", output_path],
            quiet=True,
        )
        return output_path
    except Exception as e:
        logger.warning(f"[AUDIO] ASR format conversion failed ({e}); using input as-is")
        return input_path
