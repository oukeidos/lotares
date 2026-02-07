import sys
import os
import shutil
import subprocess
import logging
from .cli_args import build_parser, build_setup_parser, parse_run_config, parse_setup_config
from .logging_config import configure_logging
from .output_manager import collect_output_targets, validate_output_targets
from .path_preflight import validate_output_targets_preflight
from .pipeline import run_pipeline
from .setup_models import run_setup

logger = logging.getLogger(__name__)


def _has_nonempty_output(path):
    try:
        if not os.path.exists(path):
            return False
        if os.path.getsize(path) == 0:
            return False
        with open(path, "r", encoding="utf-8") as f:
            return bool(f.read().strip())
    except OSError:
        # If we cannot inspect the file, avoid masking a completed run as empty.
        return True


def _ensure_ollama_cli_ready(config):
    if getattr(config, "llm", "none") == "none":
        return

    ollama_path = shutil.which("ollama")
    if not ollama_path:
        raise RuntimeError(
            "LLM mode requires Ollama, but `ollama` was not found in PATH. "
            "Install Ollama or run with --llm none."
        )

    try:
        result = subprocess.run(
            [ollama_path, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception as e:
        raise RuntimeError(
            f"LLM mode requires runnable Ollama, but version check failed: {e}. "
            "Check your Ollama installation/PATH, or run with --llm none."
        )

    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        extra = f" ({stderr})" if stderr else ""
        raise RuntimeError(
            "LLM mode requires runnable Ollama, but `ollama --version` failed"
            f"{extra}. Install/fix Ollama, or run with --llm none."
        )


def _ensure_runtime_binaries_ready(config):
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError("`ffmpeg` was not found in PATH. Install ffmpeg to run transcription.")
    try:
        ffmpeg_result = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception as e:
        raise RuntimeError(f"`ffmpeg -version` check failed: {e}") from e
    if ffmpeg_result.returncode != 0:
        stderr = (ffmpeg_result.stderr or "").strip()
        extra = f" ({stderr})" if stderr else ""
        raise RuntimeError(f"`ffmpeg -version` failed{extra}.")

    if not getattr(config, "separate_vocals", False):
        return

    demucs_path = shutil.which("demucs")
    if not demucs_path:
        raise RuntimeError(
            "--separate-vocals requires Demucs, but `demucs` was not found in PATH."
        )
    try:
        demucs_result = subprocess.run(
            [demucs_path, "-h"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception as e:
        raise RuntimeError(f"`demucs -h` check failed: {e}") from e
    if demucs_result.returncode != 0:
        stderr = (demucs_result.stderr or "").strip()
        extra = f" ({stderr})" if stderr else ""
        raise RuntimeError(f"`demucs -h` failed{extra}.")


def main(argv=None):
    configure_logging()
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv in (["-h"], ["--help"]):
            logger.info(build_parser().format_help().rstrip())
            logger.info("[CLI] Setup mode options:")
            logger.info(build_setup_parser().format_help().rstrip())
            return 0

        if "--setup" in argv:
            setup_config = parse_setup_config(argv)
            run_setup(setup_config)
            return 0

        config = parse_run_config(argv)
        _ensure_runtime_binaries_ready(config)
        _ensure_ollama_cli_ready(config)
        output_targets = collect_output_targets(config)
        validate_output_targets_preflight(output_targets)
        validate_output_targets(output_targets, assume_yes=config.assume_yes)

        result = run_pipeline(config)
        if _has_nonempty_output(result.output_path):
            logger.info(f"[CLI] Completed. SRT saved: {result.output_path}")
        else:
            logger.warning(f"[CLI] Completed with empty subtitle output. SRT saved: {result.output_path}")
        if result.input_duration is None:
            logger.info("[CLI] Input duration: unknown")
        else:
            logger.info(f"[CLI] Input duration: {result.input_duration:.2f}s")
        logger.info(f"[CLI] Total processing time: {result.total_time:.2f}s")
        if result.rtf is None:
            logger.info("[CLI] Real-time factor (RTF): N/A")
        else:
            logger.info(f"[CLI] Real-time factor (RTF): {result.rtf:.4f}")
        return 0
    except Exception as e:
        logger.error(f"[CLI] Run failed: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
