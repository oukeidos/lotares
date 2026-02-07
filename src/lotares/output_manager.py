import json
import os
import sys
import logging

from .path_preflight import validate_output_path

logger = logging.getLogger(__name__)


def _ask_yes_no(prompt):
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def _is_interactive_stdin():
    stdin = getattr(sys, "stdin", None)
    return bool(stdin and stdin.isatty())


def _require_confirmation(prompt, assume_yes=False):
    if assume_yes:
        return
    if not _is_interactive_stdin():
        raise ValueError(
            "Non-interactive mode detected and overwrite confirmation is required. "
            "Re-run with --yes to allow overwrite."
        )
    if not _ask_yes_no(prompt):
        raise ValueError("Aborted.")


def collect_output_targets(config):
    targets = [
        ("srt", config.output_path),
        ("asr_raw", config.save_asr_raw),
        ("align_raw", config.save_align_raw),
    ]
    if config.llm != "none":
        targets.extend(
            [
                ("llm_input", config.save_llm_input),
                ("llm_raw", config.save_llm_raw),
            ]
        )
    return targets


def validate_output_targets(output_targets, assume_yes=False):
    target_map = {}
    for label, path in output_targets:
        if not path:
            continue
        abs_path = os.path.abspath(path)
        target_map.setdefault(abs_path, []).append((label, path))

    duplicate_targets = {p: items for p, items in target_map.items() if len(items) > 1}
    if duplicate_targets:
        logger.warning("[OUTPUT] Duplicate output paths detected:")
        for abs_path, items in duplicate_targets.items():
            labels = ", ".join([label for label, _ in items])
            logger.warning(f"[OUTPUT] Duplicate path: {abs_path} (targets={labels})")
        _require_confirmation(
            "Duplicate outputs will overwrite each other. Continue? [y/N]: ",
            assume_yes=assume_yes,
        )

    existing_paths = [path for path in target_map if os.path.exists(path)]
    if existing_paths:
        logger.warning("[OUTPUT] Existing output files detected:")
        for path in existing_paths:
            logger.warning(f"[OUTPUT] Existing path: {path}")
        _require_confirmation(
            "Overwrite existing output files? [y/N]: ",
            assume_yes=assume_yes,
        )


def write_asr_raw(path, asr_results):
    if not path:
        return
    validate_output_path("asr_raw", path)
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join([t.text for t in asr_results]))
    logger.info(f"[OUTPUT] Saved raw ASR text: {path}")


def _serialize_align(obj, offset=0.0):
    if isinstance(obj, list):
        return [_serialize_align(i, offset) for i in obj]
    if hasattr(obj, "items"):
        return [_serialize_align(i, offset) for i in obj.items]
    if hasattr(obj, "text") and hasattr(obj, "start_time"):
        return {
            "text": obj.text,
            "start_time": obj.start_time + offset,
            "end_time": obj.end_time + offset,
        }
    if hasattr(obj, "text"):
        ts = getattr(obj, "time_stamps", None)
        return {
            "text": obj.text,
            "language": getattr(obj, "language", ""),
            "time_stamps": _serialize_align(ts, offset) if ts else None,
        }
    return str(obj)


def write_align_raw(path, results_by_chunk):
    if not path:
        return
    validate_output_path("align_raw", path)
    all_serialized = []
    for offset, chunk_results in results_by_chunk:
        all_serialized.extend(_serialize_align(chunk_results, offset))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(all_serialized, f, ensure_ascii=False, indent=2)
    logger.info(f"[OUTPUT] Saved raw alignment JSON: {path}")


def reset_llm_debug_files(save_llm_input=None, save_llm_raw=None):
    targets = [("llm_input", save_llm_input), ("llm_raw", save_llm_raw)]
    for label, fpath in targets:
        if fpath:
            validate_output_path(label, fpath)
        if fpath and os.path.exists(fpath):
            os.remove(fpath)


def write_srt(path, srt_text):
    validate_output_path("srt", path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(srt_text)
