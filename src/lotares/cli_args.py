import argparse
import ipaddress
import os
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from urllib.parse import urlparse

from .asr import normalize_language
from .validators import (
    argparse_float_gt,
    argparse_int_ge,
    argparse_optional_int_ge,
    require_float_gt,
    require_int_ge,
    require_optional_int_ge,
)


@dataclass(frozen=True)
class RunConfig:
    input_path: str
    output_path: str
    model: str
    lang: str | None
    llm: str
    ollama_url: str
    prompt: str
    separate_vocals: bool
    vocal_model: str | None
    use_vad: bool
    chunk_duration: int
    hpf: int | None
    loudnorm: bool
    save_asr_raw: str | None
    save_align_raw: str | None
    save_llm_input: str | None
    save_llm_raw: str | None
    max_batch_size: int
    max_new_tokens: int
    device_default: str
    vad_device: str
    demucs_device: str
    asr_device: str
    aligner_device: str
    llm_device: str
    assume_yes: bool
    vad_threshold: float = 0.45
    speech_pad_ms: int = 150
    vad_chunking_mode: str = "silence_search"
    vad_search_window: float = 10.0


@dataclass(frozen=True)
class SetupConfig:
    asr_models: tuple[str, ...]
    llm_models: tuple[str, ...]
    ollama_url: str


def build_parser():
    try:
        package_version = version("lotares")
    except PackageNotFoundError:
        package_version = "unknown"

    parser = argparse.ArgumentParser(
        description="LoTaReS: Local Transcription and Re-Segmentation",
        epilog=(
            "Model setup (one-time):\n"
            "  lotares --setup\n"
            "    - default setup: ASR 1.7B + ForcedAligner + Gemma 12B + Silero VAD cache + Demucs weights\n"
            "  lotares --setup --setup-asr 0.6B,1.7B --setup-llm 4B\n"
            "    - choose per-family model set\n"
            "  lotares --setup --all-models\n"
            "    - install all supported ASR + LLM models (plus VAD/Demucs setup)\n"
            "\n"
            "Run mode is offline/cache-only by default. Use setup mode to download models."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"lotares {package_version}")
    parser.add_argument("input", help="Input video or audio file")
    parser.add_argument("output", nargs="?", help="Output SRT file (optional, default: input_base.srt)")
    parser.add_argument("--model", choices=["0.6B", "1.7B"], default="1.7B", help="Qwen3-ASR transcription model size (default: 1.7B)")
    parser.add_argument("--lang", default="auto", help="Language code or name (default: auto). Use auto for language detection. Supported explicit values: zh/Chinese, en/English, yue/Cantonese, fr/French, de/German, it/Italian, ja/Japanese, ko/Korean, pt/Portuguese, ru/Russian, es/Spanish.")
    parser.add_argument("--llm", choices=["none", "4B", "12B"], default="12B", help="Gemma 3 model size for semantic segmentation (default: 12B; none disables LLM)")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama API URL")
    parser.add_argument(
        "--allow-insecure-ollama-url",
        action="store_true",
        help="Allow non-loopback http:// Ollama URL (insecure). Disabled by default.",
    )
    parser.add_argument("--prompt", choices=["short", "medium", "long", "full"], default="medium", help="LLM segmentation prompt style (default: medium)")
    parser.add_argument("--separate-vocals", action="store_true", help="Preprocess audio to separate vocals. This is required to use the vocal separation feature.")
    parser.add_argument("--vocal-model", default=None, help="Vocal separation model name (default: htdemucs)")
    parser.add_argument("--no-use-vad", action="store_false", dest="use_vad", default=True, help="Disable Silero VAD for smart audio chunking (default: VAD enabled)")
    parser.add_argument("--chunk-duration", type=argparse_int_ge(5), default=60, help="Target chunk duration in seconds (must be >= 5, default: 60)")
    parser.add_argument("--vad-chunking-mode", choices=["speech_merge", "silence_search"], default="silence_search", help="VAD chunking algorithm: speech_merge (merge VAD speech regions) or silence_search (split near silence around target points) (default: silence_search)")
    parser.add_argument("--vad-threshold", type=argparse_float_gt(0.0), default=0.45, help="Silero VAD speech threshold (0 < value < 1, default: 0.45)")
    parser.add_argument("--speech-pad-ms", type=argparse_int_ge(0), default=150, help="Padding added before/after detected speech segments in milliseconds (must be >= 0, default: 150)")
    parser.add_argument("--vad-search-window", type=argparse_float_gt(0.0), default=10.0, help="Silence search window in seconds around target split points (used only when --vad-chunking-mode silence_search, default: 10.0)")
    parser.add_argument("--hpf", type=argparse_optional_int_ge(20), default=None, help="High-pass filter cutoff frequency in Hz (must be >= 20; e.g., 80). Applied before VAD.")
    parser.add_argument("--loudnorm", action="store_true", help="Apply high-quality 2-pass EBU R128 loudness normalization before VAD")
    parser.add_argument("--save-asr-raw", help="Path to save raw ASR transcription text")
    parser.add_argument("--save-align-raw", help="Path to save raw forced alignment results (JSON)")
    parser.add_argument("--save-llm-input", help="Path to save raw LLM input (prompt). Requires --llm 4B or 12B.")
    parser.add_argument("--save-llm-raw", help="Path to save raw LLM output (JSON). Requires --llm 4B or 12B.")
    parser.add_argument("--max-batch-size", type=argparse_int_ge(1), default=1, help="Max inference batch size for ASR (must be >= 1, default: 1)")
    parser.add_argument("--max-new-tokens", type=argparse_int_ge(1), default=1024, help="Max new tokens for ASR (must be >= 1, default: 1024)")
    parser.add_argument(
        "--device-default",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Default device for all compute stages (default: auto)",
    )
    parser.add_argument("--vad-device", choices=["auto", "cpu", "gpu"], help="Device for VAD stage (default: inherit --device-default)")
    parser.add_argument("--demucs-device", choices=["auto", "cpu", "gpu"], help="Device for Demucs vocal separation stage (default: inherit --device-default)")
    parser.add_argument("--asr-device", choices=["auto", "cpu", "gpu"], help="Device for Qwen3-ASR transcription stage (default: inherit --device-default)")
    parser.add_argument("--aligner-device", choices=["auto", "cpu", "gpu"], help="Device for forced aligner stage (default: inherit --device-default)")
    parser.add_argument("--llm-device", choices=["auto", "cpu", "gpu"], help="Device hint for Ollama LLM stage (default: inherit --device-default)")
    parser.add_argument("-y", "--yes", action="store_true", help="Overwrite existing output files without confirmation")
    return parser


def _split_csv_items(raw_value):
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def _flag_was_set(argv_tokens, flag_name):
    return any(
        token == flag_name or token.startswith(f"{flag_name}=")
        for token in argv_tokens
    )


def _normalize_asr_selection(raw_value):
    valid = {"0.6B", "1.7B"}
    items = _split_csv_items(raw_value.lower().replace(" ", ""))
    if not items:
        raise ValueError("--setup-asr must not be empty.")
    if "all" in items:
        return ("0.6B", "1.7B")

    normalized = []
    for item in items:
        value = item.upper().replace("B", "")
        if value == "06":
            value = "0.6"
        if value in {"0.6", "1.7"}:
            candidate = f"{value}B"
            normalized.append(candidate)
            continue
        raise ValueError("--setup-asr supports only: 0.6B, 1.7B, all")
    deduped = tuple(dict.fromkeys(normalized))
    for model_size in deduped:
        if model_size not in valid:
            raise ValueError("--setup-asr supports only: 0.6B, 1.7B, all")
    return deduped


def _normalize_llm_selection(raw_value):
    valid = {"4B", "12B"}
    items = _split_csv_items(raw_value.lower().replace(" ", ""))
    if not items:
        raise ValueError("--setup-llm must not be empty.")
    if "all" in items:
        return ("4B", "12B")
    if "none" in items:
        return ()

    normalized = []
    for item in items:
        value = item.upper().replace("B", "")
        if value in {"4", "12"}:
            normalized.append(f"{value}B")
            continue
        raise ValueError("--setup-llm supports only: 4B, 12B, none, all")
    deduped = tuple(dict.fromkeys(normalized))
    for llm_size in deduped:
        if llm_size not in valid:
            raise ValueError("--setup-llm supports only: 4B, 12B, none, all")
    return deduped


def build_setup_parser():
    parser = argparse.ArgumentParser(
        description="Prepare pinned ASR/aligner/Ollama models, Silero VAD cache, and Demucs weights for offline lotares runs."
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Run model setup mode (required when using this parser path).",
    )
    parser.add_argument(
        "--setup-asr",
        default="1.7B",
        help="ASR models to prefetch: 1.7B, 0.6B, comma-separated list, or all. Default: 1.7B",
    )
    parser.add_argument(
        "--setup-llm",
        default="12B",
        help="LLM models to prefetch: 12B, 4B, comma-separated list, none, or all. Default: 12B",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Prefetch all supported ASR and LLM models.",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama API URL")
    parser.add_argument(
        "--allow-insecure-ollama-url",
        action="store_true",
        help="Allow non-loopback http:// Ollama URL for setup operations (insecure). Disabled by default.",
    )
    parser.add_argument("extras", nargs="*", help=argparse.SUPPRESS)
    return parser


def parse_setup_config(argv=None):
    args = build_setup_parser().parse_args(argv)
    if not args.setup:
        raise ValueError("Setup mode requires --setup.")
    if args.extras:
        extra_text = ", ".join(args.extras)
        raise ValueError(f"--setup mode does not accept input/output paths: {extra_text}")
    _validate_ollama_url_policy(args.ollama_url, allow_insecure_http=args.allow_insecure_ollama_url)

    if args.all_models:
        asr_models = ("0.6B", "1.7B")
        llm_models = ("4B", "12B")
    else:
        asr_models = _normalize_asr_selection(args.setup_asr)
        llm_models = _normalize_llm_selection(args.setup_llm)

    return SetupConfig(
        asr_models=asr_models,
        llm_models=llm_models,
        ollama_url=args.ollama_url,
    )


def parse_run_config(argv=None):
    argv_tokens = list(argv) if argv is not None else sys.argv[1:]
    args = build_parser().parse_args(argv)
    _validate_ollama_url_policy(args.ollama_url, allow_insecure_http=args.allow_insecure_ollama_url)

    lang = normalize_language(args.lang)
    input_path = args.input
    if not os.path.exists(input_path):
        raise ValueError(f"Input file {input_path} not found.")
    if not os.path.isfile(input_path):
        raise ValueError(f"Input path must be a file: {input_path}")
    if not os.access(input_path, os.R_OK):
        raise ValueError(f"Input file is not readable: {input_path}")

    output_path = args.output or (os.path.splitext(input_path)[0] + ".srt")
    device_default = args.device_default
    vad_device = args.vad_device or device_default
    demucs_device = args.demucs_device or device_default
    asr_device = args.asr_device or device_default
    aligner_device = args.aligner_device or device_default
    llm_device = args.llm_device or device_default
    require_int_ge("--chunk-duration", args.chunk_duration, 5)
    require_float_gt("--vad-threshold", args.vad_threshold, 0.0)
    if args.vad_threshold >= 1.0:
        raise ValueError(
            f"--vad-threshold must be < 1.0 (got: {args.vad_threshold})"
        )
    require_int_ge("--speech-pad-ms", args.speech_pad_ms, 0)
    require_float_gt("--vad-search-window", args.vad_search_window, 0.0)
    if (
        args.vad_chunking_mode == "silence_search"
        and args.vad_search_window > args.chunk_duration
    ):
        raise ValueError(
            f"--vad-search-window must be <= --chunk-duration in silence_search mode "
            f"(got vad_search_window={args.vad_search_window}, chunk_duration={args.chunk_duration})"
        )
    require_optional_int_ge("--hpf", args.hpf, 20)
    require_int_ge("--max-batch-size", args.max_batch_size, 1)
    require_int_ge("--max-new-tokens", args.max_new_tokens, 1)
    if args.llm == "none" and (args.save_llm_input or args.save_llm_raw):
        raise ValueError(
            "--save-llm-input/--save-llm-raw require --llm 4B or 12B. "
            "They cannot be used with --llm none."
        )

    effective_vad_threshold = args.vad_threshold
    effective_speech_pad_ms = args.speech_pad_ms
    if args.vad_chunking_mode == "silence_search":
        if not _flag_was_set(argv_tokens, "--vad-threshold"):
            effective_vad_threshold = 0.5
        if not _flag_was_set(argv_tokens, "--speech-pad-ms"):
            effective_speech_pad_ms = 30

    return RunConfig(
        input_path=input_path,
        output_path=output_path,
        model=args.model,
        lang=lang,
        llm=args.llm,
        ollama_url=args.ollama_url,
        prompt=args.prompt,
        separate_vocals=args.separate_vocals,
        vocal_model=args.vocal_model,
        use_vad=args.use_vad,
        chunk_duration=args.chunk_duration,
        hpf=args.hpf,
        loudnorm=args.loudnorm,
        save_asr_raw=args.save_asr_raw,
        save_align_raw=args.save_align_raw,
        save_llm_input=args.save_llm_input,
        save_llm_raw=args.save_llm_raw,
        max_batch_size=args.max_batch_size,
        max_new_tokens=args.max_new_tokens,
        device_default=device_default,
        vad_device=vad_device,
        demucs_device=demucs_device,
        asr_device=asr_device,
        aligner_device=aligner_device,
        llm_device=llm_device,
        assume_yes=args.yes,
        vad_threshold=effective_vad_threshold,
        speech_pad_ms=effective_speech_pad_ms,
        vad_chunking_mode=args.vad_chunking_mode,
        vad_search_window=args.vad_search_window,
    )


def _is_loopback_ollama_url(ollama_url):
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


def _validate_ollama_url_policy(ollama_url, allow_insecure_http=False):
    parsed = urlparse(ollama_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValueError(
            f"--ollama-url must use http:// or https:// (got: {ollama_url})"
        )
    if not parsed.hostname:
        raise ValueError(f"--ollama-url is missing a hostname: {ollama_url}")

    if scheme == "http" and not _is_loopback_ollama_url(ollama_url) and not allow_insecure_http:
        raise ValueError(
            "Insecure remote Ollama URL is blocked by default. "
            "Use https:// for non-loopback hosts, or pass --allow-insecure-ollama-url to override."
        )
