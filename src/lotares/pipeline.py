import time
from dataclasses import dataclass
import subprocess
from urllib.parse import urlparse
import ipaddress
import logging

import requests
import torch

from .aligner import generate_srt
from .asr import Qwen3ASR
from .audio import (
    apply_eq_filter,
    apply_loudness_norm_2pass,
    ensure_asr_format,
    extract_audio,
    get_duration,
    run_separate_vocals,
    split_audio_into_chunks,
)
from .mapping import get_word_pool, map_segments_to_timestamps_with_stats
from .model_config import LLM_MODEL_TAGS, get_asr_model_bundle
from .normalizers import (
    chunk_text_from_results,
    fallback_segment_for_chunk,
    segments_from_asr_results,
    segments_from_llm_mapped_dicts,
)
from .output_manager import (
    reset_llm_debug_files,
    write_align_raw,
    write_asr_raw,
    write_srt,
)
from .runtime_preflight import check_torchaudio_audio_io_stack, run_cuda_canary
from .temp_resources import TempResourceManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    output_path: str
    input_duration: float | None
    total_time: float

    @property
    def rtf(self):
        if self.input_duration is None:
            return None
        return self.total_time / self.input_duration if self.input_duration > 0 else 0.0


@dataclass(frozen=True)
class RuntimeDevices:
    vad: str
    demucs: str
    asr: str
    aligner: str
    llm: str
    llm_note: str | None


def _resolve_llm_model(llm_size):
    return LLM_MODEL_TAGS.get(llm_size)

def _is_local_ollama_url(ollama_url):
    parsed = urlparse(ollama_url)
    host = parsed.hostname
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False

def _fetch_ollama_models(ollama_url):
    resp = requests.get(f"{ollama_url}/api/tags", timeout=10)
    resp.raise_for_status()
    data = resp.json() or {}
    return {m.get("name") for m in data.get("models", []) if m.get("name")}

def _resolve_device_choice(device, cuda_available=None):
    if device == "auto":
        if cuda_available is None:
            cuda_available = torch.cuda.is_available()
        return "gpu" if cuda_available else "cpu"
    return device


def _resolve_llm_device_choice(device, ollama_url, cuda_available=None):
    if device != "auto":
        return device, None
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    if _is_local_ollama_url(ollama_url):
        resolved = "gpu" if cuda_available else "cpu"
        return resolved, f"auto-local -> {resolved}"
    return "gpu", "auto-remote (server-managed; no num_gpu override)"


def _resolve_runtime_devices(config):
    cuda_available = torch.cuda.is_available()
    llm_device, llm_note = _resolve_llm_device_choice(
        config.llm_device,
        config.ollama_url,
        cuda_available=cuda_available,
    )
    return (
        RuntimeDevices(
            vad=_resolve_device_choice(config.vad_device, cuda_available=cuda_available),
            demucs=_resolve_device_choice(config.demucs_device, cuda_available=cuda_available),
            asr=_resolve_device_choice(config.asr_device, cuda_available=cuda_available),
            aligner=_resolve_device_choice(config.aligner_device, cuda_available=cuda_available),
            llm=llm_device,
            llm_note=llm_note,
        ),
        cuda_available,
    )


def _ensure_ollama_model_available(ollama_url, llm_model, allow_online=False):
    try:
        model_names = _fetch_ollama_models(ollama_url)
    except Exception as e:
        raise RuntimeError(f"Failed to query Ollama models at {ollama_url}: {e}")

    if llm_model in model_names:
        return

    if not allow_online:
        raise RuntimeError(
            f"Ollama model '{llm_model}' is not installed. "
            "Run `lotares --setup` (or `lotares --setup --setup-llm ...`) "
            "or install it manually with `ollama pull`."
        )

    if not _is_local_ollama_url(ollama_url):
        raise RuntimeError(
            f"Ollama model '{llm_model}' is missing on remote server {ollama_url}. "
            "Automatic pull is only supported for local loopback Ollama URLs "
            "(allowed: localhost, 127.0.0.0/8, ::1)."
        )

    logger.info(f"[PIPELINE] LLM model missing locally; pulling: {llm_model}")
    try:
        subprocess.run(["ollama", "pull", llm_model], check=True)
    except Exception as e:
        raise RuntimeError(f"Failed to auto-pull Ollama model '{llm_model}': {e}")

    model_names = _fetch_ollama_models(ollama_url)
    if llm_model not in model_names:
        raise RuntimeError(
            f"Auto-pull completed but model '{llm_model}' is still unavailable in Ollama."
        )


def _run_llm_segmentation(results_by_chunk, config, llm_model, llm_device=None):
    from .llm import call_ollama_segmentation, unload_model

    logger.info(f"[PIPELINE] Starting LLM segmentation (model={llm_model})")
    reset_llm_debug_files(config.save_llm_input, config.save_llm_raw)
    mapped_segments = []
    if llm_device is None:
        llm_device = config.llm_device

    for i, (offset, chunk_results) in enumerate(results_by_chunk):
        logger.info(f"[PIPELINE] Processing chunk text {i+1}/{len(results_by_chunk)}")
        chunk_text = chunk_text_from_results(chunk_results)
        if not chunk_text.strip():
            continue

        llm_lines = call_ollama_segmentation(
            chunk_text,
            model=llm_model,
            ollama_url=config.ollama_url,
            prompt_style=config.prompt,
            save_input=config.save_llm_input,
            save_raw=config.save_llm_raw,
            llm_device=llm_device,
        )

        if llm_lines:
            chunk_word_pool = []
            for t in chunk_results:
                chunk_word_pool.extend(get_word_pool(t, offset=offset))
            mapping_result = map_segments_to_timestamps_with_stats(llm_lines, chunk_word_pool)
            mapped_segs = segments_from_llm_mapped_dicts(
                mapping_result["segments"],
                source="llm_mapped",
            )
            if _should_failover_mapping(mapping_result):
                logger.warning(
                    f"[PIPELINE] LLM mapping quality low for chunk {i+1}; "
                    "using chunk-level fallback timestamps"
                )
                fallback = fallback_segment_for_chunk(
                    offset,
                    chunk_results,
                    source="llm_mapping_fallback",
                )
                if fallback is not None:
                    mapped_segments.append(fallback)
            elif mapped_segs:
                mapped_segments.extend(mapped_segs)
            else:
                logger.warning(
                    f"[PIPELINE] LLM mapping failed for chunk {i+1}; "
                    "using chunk-level fallback timestamps"
                )
                fallback = fallback_segment_for_chunk(
                    offset,
                    chunk_results,
                    source="llm_mapping_fallback",
                )
                if fallback is not None:
                    mapped_segments.append(fallback)
        else:
            logger.warning(
                f"[PIPELINE] LLM segmentation failed for chunk {i+1}; "
                "using original timestamps"
            )
            fallback = fallback_segment_for_chunk(
                offset,
                chunk_results,
                source="llm_generation_fallback",
            )
            if fallback is not None:
                mapped_segments.append(fallback)

    unload_model(model=llm_model, ollama_url=config.ollama_url)
    return mapped_segments


def _should_failover_mapping(mapping_result):
    total_lines = mapping_result.get("total_lines", 0)
    failed_lines = mapping_result.get("failed_lines", 0)
    consecutive_fail_max = mapping_result.get("consecutive_fail_max", 0)
    if total_lines <= 2:
        return failed_lines >= 2
    return failed_lines >= 2 or consecutive_fail_max >= 2


def _validate_local_gpu_requirements(config, devices, cuda_available):
    gpu_stages = []
    if devices.vad == "gpu":
        gpu_stages.append("VAD")
    if devices.demucs == "gpu" and config.separate_vocals:
        gpu_stages.append("Demucs")
    if devices.asr == "gpu":
        gpu_stages.append("Qwen3-ASR")
    if devices.aligner == "gpu":
        gpu_stages.append("Forced Aligner")

    if gpu_stages and not cuda_available:
        stages = ", ".join(gpu_stages)
        raise ValueError(
            f"GPU requested for [{stages}] but CUDA is not available. "
            "Install GPU runtime dependencies and a CUDA-enabled PyTorch build, "
            "or set those stages to cpu."
        )


def _resolve_stage_runtime_preferences(config, devices):
    use_vad_runtime = config.use_vad
    vad_device_runtime = devices.vad
    demucs_device_runtime = devices.demucs

    if config.separate_vocals and demucs_device_runtime == "gpu":
        canary_ok, canary_error = run_cuda_canary()
        if not canary_ok:
            logger.warning(
                "[PIPELINE] Demucs GPU canary failed "
                f"({canary_error}); falling back to CPU for Demucs stage"
            )
            demucs_device_runtime = "cpu"

    if config.use_vad:
        vad_stack_ok, vad_stack_error = check_torchaudio_audio_io_stack()
        if not vad_stack_ok:
            logger.warning(
                "[PIPELINE] VAD preflight failed "
                f"({vad_stack_error}); disabling VAD and using fixed chunking"
            )
            use_vad_runtime = False
        elif vad_device_runtime == "gpu":
            canary_ok, canary_error = run_cuda_canary()
            if not canary_ok:
                logger.warning(
                    "[PIPELINE] VAD GPU canary failed "
                    f"({canary_error}); falling back to CPU for VAD stage"
                )
                vad_device_runtime = "cpu"

    return use_vad_runtime, vad_device_runtime, demucs_device_runtime


def run_pipeline(config):
    start_time = time.time()
    devices, cuda_available = _resolve_runtime_devices(config)
    _validate_local_gpu_requirements(config, devices, cuda_available)
    (
        use_vad_runtime,
        vad_device_runtime,
        demucs_device_runtime,
    ) = _resolve_stage_runtime_preferences(config, devices)
    model_load_mode = "offline-only (cache required)"
    logger.info(f"[PIPELINE] Model load mode: {model_load_mode}")
    temp_manager = TempResourceManager()
    asr = None
    try:
        input_duration = get_duration(config.input_path)

        logger.info(f"[PIPELINE] Extracting audio: {config.input_path}")
        working_wav = extract_audio(
            config.input_path,
            output_path=temp_manager.new_file(suffix=".wav", prefix="extract_"),
        )

        if config.separate_vocals:
            sep_model = config.vocal_model or "htdemucs"
            logger.info(f"[PIPELINE] Demucs device: {demucs_device_runtime}")
            working_wav = run_separate_vocals(
                working_wav,
                model_name=sep_model,
                output_path=temp_manager.new_file(suffix=".wav", prefix="vocals_"),
                temp_manager=temp_manager,
                device=demucs_device_runtime,
            )

        if config.hpf:
            working_wav = apply_eq_filter(
                working_wav,
                hpf_freq=config.hpf,
                output_path=temp_manager.new_file(suffix=".wav", prefix="eq_"),
            )

        if config.loudnorm:
            working_wav = apply_loudness_norm_2pass(
                working_wav,
                output_path=temp_manager.new_file(suffix=".wav", prefix="norm_"),
            )

        working_wav = ensure_asr_format(
            working_wav,
            output_path=temp_manager.new_file(suffix=".wav", prefix="asr_"),
        )

        if use_vad_runtime:
            logger.info(f"[PIPELINE] VAD device: {vad_device_runtime}")
        logger.info(
            f"[PIPELINE] Splitting audio for ASR (target_chunk={config.chunk_duration}s)"
        )
        audio_chunks = split_audio_into_chunks(
            working_wav,
            chunk_duration=config.chunk_duration,
            use_vad=use_vad_runtime,
            temp_dir=temp_manager.new_dir(prefix="chunks_"),
            vad_device=vad_device_runtime,
            allow_online=False,
            vad_threshold=config.vad_threshold,
            speech_pad_ms=config.speech_pad_ms,
            vad_chunking_mode=config.vad_chunking_mode,
            vad_search_window=config.vad_search_window,
        )

        asr_bundle = get_asr_model_bundle(config.model)
        logger.info(
            f"[PIPELINE] ASR device: {devices.asr}; aligner device: {devices.aligner}"
        )
        asr = Qwen3ASR(
            model_id=asr_bundle.asr_model_id,
            model_revision=asr_bundle.asr_revision,
            forced_aligner_model_id=asr_bundle.forced_aligner_model_id,
            forced_aligner_revision=asr_bundle.forced_aligner_revision,
            max_inference_batch_size=config.max_batch_size,
            max_new_tokens=config.max_new_tokens,
            asr_device=devices.asr,
            aligner_device=devices.aligner,
            allow_online=False,
            trust_remote_code=False,
        )
        results_by_chunk = []
        for i, (offset, chunk_path) in enumerate(audio_chunks):
            logger.info(
                f"[PIPELINE] Transcribing chunk {i+1}/{len(audio_chunks)} "
                f"(offset={offset:.2f}s)"
            )
            chunk_results = asr.transcribe(chunk_path, language=config.lang)
            results_by_chunk.append((offset, chunk_results))

        full_asr_results = [item for (_, chunk_results) in results_by_chunk for item in chunk_results]
        logger.info(
            f"[PIPELINE] ASR chunk count: {len(results_by_chunk)}; "
            f"utterance count: {len(full_asr_results)}"
        )
        write_asr_raw(config.save_asr_raw, full_asr_results)
        write_align_raw(config.save_align_raw, results_by_chunk)

        asr.release_memory()
        asr = None

        llm_model = _resolve_llm_model(config.llm)
        if llm_model:
            if devices.llm_note:
                logger.info(f"[PIPELINE] LLM device: {devices.llm} ({devices.llm_note})")
            else:
                logger.info(f"[PIPELINE] LLM device: {devices.llm}")
            try:
                _ensure_ollama_model_available(
                    config.ollama_url,
                    llm_model,
                    allow_online=False,
                )
                mapped_segments = _run_llm_segmentation(
                    results_by_chunk,
                    config,
                    llm_model,
                    llm_device=devices.llm,
                )
                if mapped_segments:
                    logger.info("[PIPELINE] Generating SRT from LLM segments")
                    srt_text = generate_srt(mapped_segments)
                else:
                    logger.warning(
                        "[PIPELINE] All LLM processing failed; "
                        "falling back to chunk-level ASR segments"
                    )
                    fallback_segments = segments_from_asr_results(
                        results_by_chunk,
                        source="global_llm_fallback",
                    )
                    srt_text = generate_srt(fallback_segments)
            except Exception as e:
                logger.warning(
                    f"[PIPELINE] LLM stage failed ({type(e).__name__}: {e}); "
                    "falling back to chunk-level ASR segments"
                )
                fallback_segments = segments_from_asr_results(
                    results_by_chunk,
                    source="global_llm_fallback",
                )
                srt_text = generate_srt(fallback_segments)
        else:
            logger.info("[PIPELINE] Generating SRT from chunk-level ASR output")
            fallback_segments = segments_from_asr_results(results_by_chunk, source="asr_chunk")
            srt_text = generate_srt(fallback_segments)

        write_srt(config.output_path, srt_text)
        logger.info(f"[PIPELINE] SRT write completed: {config.output_path}")
        total_time = time.time() - start_time
        return RunResult(
            output_path=config.output_path,
            input_duration=input_duration,
            total_time=total_time,
        )
    finally:
        if asr is not None:
            asr.release_memory()
        temp_manager.cleanup()
