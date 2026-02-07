"""
VAD (Voice Activity Detection) module using Silero VAD.

Chunk boundaries can be built in two modes:
1. speech_merge: detect speech and merge speech regions under a target duration
2. silence_search: detect speech and split near silence around target points

Reference (algorithm inspiration only, not copied code):
- Project: WhisperX
- Repo: https://github.com/m-bain/whisperX
- Snapshot used for review: 6ec4a020489d904c4f2cd1ed097674232d2692d4
- Referenced files:
  - whisperx/vads/vad.py (merge_chunks)
  - whisperx/vads/silero.py
- Accessed: 2026-02-06
"""

import gc
import math
import os
import logging

import torch

from .audio import get_duration

logger = logging.getLogger(__name__)

# Global VAD model cache
_vad_models = {}
DEFAULT_VAD_ONSET = 0.45
DEFAULT_SPEECH_PAD_MS = 150
LEGACY_SILENCE_SEARCH_VAD_ONSET = 0.5
LEGACY_SILENCE_SEARCH_SPEECH_PAD_MS = 30
DEFAULT_VAD_CHUNKING_MODE = "speech_merge"
DEFAULT_VAD_SEARCH_WINDOW = 10.0
VALID_VAD_CHUNKING_MODES = ("speech_merge", "silence_search")


def _find_cached_silero_repo():
    hub_dir = torch.hub.get_dir()
    candidates = [
        os.path.join(hub_dir, "snakers4_silero-vad_master"),
        os.path.join(hub_dir, "snakers4_silero-vad_main"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return None


def get_vad_model(device="cpu", allow_online=False):
    """Load and cache the Silero VAD model."""
    global _vad_models
    cache_key = (device, allow_online)
    if cache_key not in _vad_models:
        runtime_device = "cuda" if device == "gpu" else "cpu"
        # Keep Silero VAD in FP32 on all devices for TorchScript STFT stability.
        dtype = torch.float32
        logger.info("[VAD] Loading Silero model")
        if allow_online:
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False,
                trust_repo=True,
            )
        else:
            cached_repo = _find_cached_silero_repo()
            if not cached_repo:
                raise RuntimeError(
                    "Offline mode is enabled and Silero VAD cache is missing. "
                    "Run `lotares --setup` to prefetch model artifacts, or use --no-use-vad."
                )
            model, utils = torch.hub.load(
                repo_or_dir=cached_repo,
                model="silero_vad",
                force_reload=False,
                onnx=False,
                source="local",
            )
        model = model.to(runtime_device).eval().float()
        _vad_models[cache_key] = (model, utils, runtime_device, dtype)
    return _vad_models[cache_key]


def detect_speech_segments(
    audio_path,
    threshold=DEFAULT_VAD_ONSET,
    speech_pad_ms=DEFAULT_SPEECH_PAD_MS,
    device="cpu",
    allow_online=False,
):
    """
    Detect speech segments and return (start_sec, end_sec) tuples.
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must satisfy 0 < threshold < 1 (got: {threshold})")
    if speech_pad_ms < 0:
        raise ValueError(f"speech_pad_ms must be >= 0 (got: {speech_pad_ms})")

    model, utils, runtime_device, _ = get_vad_model(
        device=device,
        allow_online=allow_online,
    )
    get_speech_timestamps, _, read_audio, _, _ = utils

    # Read audio at 16kHz (required by Silero VAD)
    wav = read_audio(audio_path, sampling_rate=16000)
    wav = wav.to(runtime_device).float()

    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        threshold=threshold,
        speech_pad_ms=speech_pad_ms,
        sampling_rate=16000,
        return_seconds=True,
    )
    return [(seg["start"], seg["end"]) for seg in speech_timestamps]


def merge_speech_segments(speech_segments, chunk_size):
    """
    Merge speech segments using WhisperX-like max-duration chunking.

    Each chunk starts at the first segment start and grows until adding the
    current segment would exceed chunk_size (based on current segment end time).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if not speech_segments:
        return []

    ordered_segments = sorted(speech_segments, key=lambda seg: seg[0])
    curr_start = ordered_segments[0][0]
    curr_end = ordered_segments[0][1]
    merged_chunks = []

    for seg_start, seg_end in ordered_segments[1:]:
        if seg_end - curr_start > chunk_size and curr_end - curr_start > 0:
            merged_chunks.append((curr_start, curr_end - curr_start))
            curr_start = seg_start
        curr_end = max(curr_end, seg_end)

    merged_chunks.append((curr_start, curr_end - curr_start))
    return merged_chunks


def select_split_point_by_silence_search(
    speech_segments,
    target_time,
    search_window=DEFAULT_VAD_SEARCH_WINDOW,
    audio_duration=None,
    return_details=False,
):
    """
    Select a split point near target_time by searching nearby silence gaps.

    The best gap is chosen by:
    1) longest gap length
    2) shortest distance from target_time (tie-breaker)
    """
    if search_window <= 0:
        raise ValueError(f"search_window must be > 0 (got: {search_window})")
    if not speech_segments:
        details = {
            "candidate_count": 0,
            "selected_distance": 0.0,
            "selected_gap": None,
            "fallback_used": True,
        }
        if return_details:
            return target_time, details
        return target_time

    search_start = max(0.0, target_time - search_window)
    search_end = target_time + search_window
    if audio_duration is not None:
        search_end = min(search_end, float(audio_duration))

    candidate_gaps = []
    for idx in range(len(speech_segments) - 1):
        gap_start = speech_segments[idx][1]
        gap_end = speech_segments[idx + 1][0]
        if gap_end < search_start or gap_start > search_end:
            continue

        gap_length = gap_end - gap_start
        gap_mid = (gap_start + gap_end) / 2.0
        distance_to_target = abs(gap_mid - target_time)
        candidate_gaps.append((gap_length, distance_to_target, gap_mid, gap_start, gap_end))

    if not candidate_gaps:
        details = {
            "candidate_count": 0,
            "selected_distance": 0.0,
            "selected_gap": None,
            "fallback_used": True,
        }
        if return_details:
            return target_time, details
        return target_time

    candidate_gaps.sort(key=lambda item: (-item[0], item[1]))
    selected = candidate_gaps[0]
    split_point = selected[2]
    details = {
        "candidate_count": len(candidate_gaps),
        "selected_distance": float(selected[1]),
        "selected_gap": (float(selected[3]), float(selected[4])),
        "fallback_used": False,
    }
    if return_details:
        return split_point, details
    return split_point


def compute_force_split_max_duration(chunk_duration):
    """
    Compute hard split upper-bound from chunk_duration.

    Formula:
      min(300, max(chunk_duration * 1.25, chunk_duration + 10))
    """
    if chunk_duration <= 0:
        raise ValueError(f"chunk_duration must be > 0 (got: {chunk_duration})")
    return min(300.0, max(float(chunk_duration) * 1.25, float(chunk_duration) + 10.0))


def force_split_long_chunks(chunk_boundaries, max_duration):
    """
    Force-split chunks that exceed max_duration.

    Splits long chunks into evenly sized parts so each part is <= max_duration.
    """
    if max_duration <= 0:
        raise ValueError(f"max_duration must be > 0 (got: {max_duration})")

    forced, _, _ = _force_split_long_chunks_with_metadata(
        chunk_boundaries=chunk_boundaries,
        max_duration=max_duration,
    )
    return forced


def _force_split_long_chunks_with_metadata(chunk_boundaries, max_duration):
    forced = []
    forced_flags = []
    source_indices = []
    for source_idx, (start, dur) in enumerate(chunk_boundaries):
        chunk_start = float(start)
        chunk_dur = float(dur)
        if chunk_dur <= max_duration:
            forced.append((chunk_start, chunk_dur))
            forced_flags.append(False)
            source_indices.append(source_idx)
            continue

        parts = max(2, int(math.ceil(chunk_dur / max_duration)))
        part_dur = chunk_dur / parts
        for idx in range(parts):
            part_start = chunk_start + idx * part_dur
            part_end = chunk_start + chunk_dur if idx == parts - 1 else chunk_start + (idx + 1) * part_dur
            forced.append((part_start, part_end - part_start))
            forced_flags.append(True)
            source_indices.append(source_idx)

    return forced, forced_flags, source_indices


def _normalize_chunk_boundaries(chunk_boundaries, duration):
    normalized = []
    for start, dur in chunk_boundaries:
        chunk_start = max(0.0, float(start))
        chunk_end = min(float(duration), chunk_start + float(dur))
        if chunk_end > chunk_start:
            normalized.append((chunk_start, chunk_end - chunk_start))
    return normalized


def _apply_force_split_cap(chunk_boundaries, target_chunk_duration):
    if not chunk_boundaries:
        return [], []
    force_split_max_duration = compute_force_split_max_duration(target_chunk_duration)
    force_split_boundaries, force_split_flags, _ = _force_split_long_chunks_with_metadata(
        chunk_boundaries=chunk_boundaries,
        max_duration=force_split_max_duration,
    )
    return force_split_boundaries, force_split_flags


def _log_vad_chunking_mode(mode):
    logger.info(f"[VAD] Chunking mode: {mode}")


def _log_speech_merge_forced_splits(chunk_boundaries, force_split_flags):
    for idx, (start, dur) in enumerate(chunk_boundaries, start=1):
        if not force_split_flags[idx - 1]:
            continue
        end = float(start) + float(dur)
        logger.info(
            f"[VAD] speech_merge chunk {idx}: "
            f"start={float(start):.2f}s end={end:.2f}s forced_split=yes"
        )


def _log_silence_search_fallback_splits(chunk_boundaries, fallback_split_flags):
    for idx, (start, dur) in enumerate(chunk_boundaries, start=1):
        if not fallback_split_flags[idx - 1]:
            continue
        end = float(start) + float(dur)
        logger.info(
            f"[VAD] silence_search chunk {idx}: "
            f"start={float(start):.2f}s end={end:.2f}s fallback_forced_split=yes"
        )


def find_chunk_boundaries_by_speech_merge(
    audio_path,
    target_chunk_duration=60,
    min_chunk_duration=5.0,
    vad_onset=DEFAULT_VAD_ONSET,
    speech_pad_ms=DEFAULT_SPEECH_PAD_MS,
    device="cpu",
    allow_online=False,
):
    """
    Build chunk boundaries by merging VAD speech regions under target duration.

    Returns a list of (start_time, duration) tuples, or None to fall back.
    """
    duration = get_duration(audio_path)
    if duration is None:
        return None

    if duration <= target_chunk_duration + 1.0:
        return [(0.0, duration)]

    logger.info("[VAD] Detecting speech segments")
    speech_segments = detect_speech_segments(
        audio_path,
        threshold=vad_onset,
        speech_pad_ms=speech_pad_ms,
        device=device,
        allow_online=allow_online,
    )
    logger.info(f"[VAD] Speech segments detected: {len(speech_segments)}")

    if not speech_segments:
        logger.info("[VAD] No speech detected; using fixed chunking")
        return None

    chunk_boundaries = merge_speech_segments(
        speech_segments,
        chunk_size=target_chunk_duration,
    )

    # Merge a very short last chunk into previous to reduce tiny tail chunks.
    if len(chunk_boundaries) > 1:
        last_start, last_dur = chunk_boundaries[-1]
        if last_dur < min_chunk_duration:
            prev_start, _ = chunk_boundaries[-2]
            merged_dur = (last_start + last_dur) - prev_start
            chunk_boundaries[-2] = (prev_start, merged_dur)
            chunk_boundaries.pop()

    normalized = _normalize_chunk_boundaries(chunk_boundaries, duration)
    if not normalized:
        return None

    force_split_boundaries, force_split_flags = _apply_force_split_cap(
        normalized,
        target_chunk_duration=target_chunk_duration,
    )
    _log_speech_merge_forced_splits(force_split_boundaries, force_split_flags)
    return force_split_boundaries or None


def find_chunk_boundaries_by_silence_search(
    audio_path,
    target_chunk_duration=60,
    min_chunk_duration=5.0,
    vad_onset=LEGACY_SILENCE_SEARCH_VAD_ONSET,
    speech_pad_ms=LEGACY_SILENCE_SEARCH_SPEECH_PAD_MS,
    vad_search_window=DEFAULT_VAD_SEARCH_WINDOW,
    device="cpu",
    allow_online=False,
):
    """
    Build chunk boundaries by searching silence near target split points.

    Returns a list of (start_time, duration) tuples, or None to fall back.
    """
    if vad_search_window <= 0:
        raise ValueError(
            f"vad_search_window must be > 0 (got: {vad_search_window})"
        )
    if vad_search_window > target_chunk_duration:
        raise ValueError(
            f"vad_search_window must be <= target_chunk_duration "
            f"(got vad_search_window={vad_search_window}, "
            f"target_chunk_duration={target_chunk_duration})"
        )

    duration = get_duration(audio_path)
    if duration is None:
        return None

    if duration <= target_chunk_duration + 1.0:
        return [(0.0, duration)]

    logger.info("[VAD] Detecting speech segments")
    speech_segments = detect_speech_segments(
        audio_path,
        threshold=vad_onset,
        speech_pad_ms=speech_pad_ms,
        device=device,
        allow_online=allow_online,
    )
    logger.info(f"[VAD] Speech segments detected: {len(speech_segments)}")

    if not speech_segments:
        logger.info("[VAD] No speech detected; using fixed chunking")
        return None

    chunk_boundaries = []
    fallback_split_flags = []
    current_start = 0.0
    duration = float(duration)

    while current_start < duration:
        target_end = current_start + float(target_chunk_duration)
        if target_end >= duration:
            chunk_boundaries.append((current_start, duration - current_start))
            fallback_split_flags.append(False)
            break

        split_point, split_details = select_split_point_by_silence_search(
            speech_segments,
            target_end,
            search_window=vad_search_window,
            audio_duration=duration,
            return_details=True,
        )
        fallback_forced_split = bool(split_details["fallback_used"])
        if split_point - current_start < min_chunk_duration:
            split_point = current_start + float(min_chunk_duration)

        chunk_boundaries.append((current_start, split_point - current_start))
        fallback_split_flags.append(fallback_forced_split)
        current_start = split_point

    if len(chunk_boundaries) > 1:
        last_start, last_dur = chunk_boundaries[-1]
        if last_dur < min_chunk_duration:
            prev_start, prev_dur = chunk_boundaries[-2]
            chunk_boundaries[-2] = (prev_start, prev_dur + last_dur)
            fallback_split_flags[-2] = fallback_split_flags[-2] or fallback_split_flags[-1]
            chunk_boundaries.pop()
            fallback_split_flags.pop()

    if not chunk_boundaries:
        return None

    _log_silence_search_fallback_splits(chunk_boundaries, fallback_split_flags)
    return chunk_boundaries


def find_chunk_boundaries_with_vad(
    audio_path,
    target_chunk_duration=60,
    min_chunk_duration=5.0,
    vad_onset=DEFAULT_VAD_ONSET,
    speech_pad_ms=DEFAULT_SPEECH_PAD_MS,
    chunking_mode=DEFAULT_VAD_CHUNKING_MODE,
    vad_search_window=DEFAULT_VAD_SEARCH_WINDOW,
    device="cpu",
    allow_online=False,
):
    """
    Build chunk boundaries using the configured VAD chunking mode.
    """
    if chunking_mode not in VALID_VAD_CHUNKING_MODES:
        raise ValueError(
            f"chunking_mode must be one of {VALID_VAD_CHUNKING_MODES} "
            f"(got: {chunking_mode})"
        )
    _log_vad_chunking_mode(chunking_mode)

    if chunking_mode == "speech_merge":
        boundaries = find_chunk_boundaries_by_speech_merge(
            audio_path=audio_path,
            target_chunk_duration=target_chunk_duration,
            min_chunk_duration=min_chunk_duration,
            vad_onset=vad_onset,
            speech_pad_ms=speech_pad_ms,
            device=device,
            allow_online=allow_online,
        )
        if boundaries is not None:
            logger.info(f"[VAD] Chunk boundary count: {len(boundaries)}")
        return boundaries

    # Legacy-compat defaults for silence_search mode.
    if vad_onset == DEFAULT_VAD_ONSET:
        vad_onset = LEGACY_SILENCE_SEARCH_VAD_ONSET
    if speech_pad_ms == DEFAULT_SPEECH_PAD_MS:
        speech_pad_ms = LEGACY_SILENCE_SEARCH_SPEECH_PAD_MS

    boundaries = find_chunk_boundaries_by_silence_search(
        audio_path=audio_path,
        target_chunk_duration=target_chunk_duration,
        min_chunk_duration=min_chunk_duration,
        vad_onset=vad_onset,
        speech_pad_ms=speech_pad_ms,
        vad_search_window=vad_search_window,
        device=device,
        allow_online=allow_online,
    )
    if boundaries is not None:
        logger.info(f"[VAD] Chunk boundary count: {len(boundaries)}")
    return boundaries


def find_optimal_chunk_boundaries(
    audio_path,
    target_chunk_duration=60,
    min_chunk_duration=5.0,
    vad_onset=DEFAULT_VAD_ONSET,
    speech_pad_ms=DEFAULT_SPEECH_PAD_MS,
    device="cpu",
    allow_online=False,
):
    """
    Backward-compatible wrapper for speech_merge mode.
    """
    return find_chunk_boundaries_by_speech_merge(
        audio_path=audio_path,
        target_chunk_duration=target_chunk_duration,
        min_chunk_duration=min_chunk_duration,
        vad_onset=vad_onset,
        speech_pad_ms=speech_pad_ms,
        device=device,
        allow_online=allow_online,
    )


def release_vad_model(device=None):
    """Release cached VAD models from memory."""
    global _vad_models
    if device is None:
        _vad_models.clear()
    else:
        for key in list(_vad_models.keys()):
            if isinstance(key, tuple) and key[0] == device:
                _vad_models.pop(key, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("[VAD] Released model from memory")
