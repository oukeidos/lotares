# LoTaReS: Local Transcription and Re-Segmentation

> [!IMPORTANT]
> **This project is archived and no longer maintained.**
>
> Development continues in [Segmentwright](https://github.com/oukeidos/segmentwright), the successor to LoTaReS.
> It supports 10 languages, local and cloud transcription, speaker diarization,
> syntax-aware subtitle segmentation, and CPU or GPU inference.

`lotares` is a local subtitle pipeline for:

- transcription with Qwen3-ASR
- forced alignment with Qwen3-ForcedAligner
- re-segmentation with Gemma 3 via Ollama (enabled by default)

It outputs `.srt` subtitles from audio/video files.

## What it does

Pipeline stages:

1. Extract audio with `ffmpeg`
2. Optional vocal separation (`demucs`)
3. Optional preprocessing (high-pass filter, loudness normalization)
4. Convert to ASR format (16kHz mono PCM)
5. Split audio into chunks (Silero VAD; default mode: `silence_search`, VAD on by default)
6. Run ASR + forced alignment (in `--lang auto`, if forced alignment fails, it falls back to ASR without timestamps)
7. LLM segmentation (enabled by default; disable with `--llm none`)
8. Write SRT

Run mode is cache/offline-only for model loading.
You prefetch models with `--setup`.

## Requirements

- `uv` (recommended)
- Python `>=3.10,<3.15`
- `ffmpeg` in `PATH`
- `ollama` in `PATH` if LLM mode is enabled (default is enabled)

## Install

```bash
uv sync
```

## First-time setup (model prefetch)

Default setup (recommended):

```bash
uv run lotares --setup
```

This prepares:

- ASR: `Qwen/Qwen3-ASR-1.7B`
- Aligner: `Qwen/Qwen3-ForcedAligner-0.6B`
- LLM: `gemma3:12b-it-qat` (via Ollama)
- Silero VAD cache
- Demucs model weights (`htdemucs`)

Other setup examples:

```bash
# Select per family
uv run lotares --setup --setup-asr 0.6B,1.7B --setup-llm 4B

# Prepare all supported models
uv run lotares --setup --all-models

# No LLM prefetch
uv run lotares --setup --setup-llm none
```

## Basic usage

```bash
uv run lotares <input> [output]
```

Recommended default: set `--lang` explicitly for your source audio language.
Using `--lang auto` can occasionally produce unexpected language/translation-like transcripts.

Examples:

```bash
# Output defaults to input base name (.srt)
uv run lotares input.mp4

# Explicit output
uv run lotares input.mp4 output.srt

# Recommended: set transcription language explicitly
uv run lotares input.mp4 --lang English

# Less aggressive splitting (longer subtitle segments)
# - short: shortest clause-level splits (most aggressive)
# - medium: balanced thought-group splits
# - long: fewer, longer comma-group splits
# - full: sentence-end-only splits (least aggressive)
uv run lotares input.mp4 --prompt long

# Use speech-merge VAD chunking mode
uv run lotares input.mp4 --vad-chunking-mode speech_merge
```

## Full option reference

Run mode (`uv run lotares <input> [output]`):

- `<input>`: input video/audio file path (required)
- `[output]`: output `.srt` path (optional, default: `input_base.srt`)
- `--version`: print version and exit
- `--model {0.6B,1.7B}`: ASR size (default: `1.7B`)
- `--llm {none,4B,12B}`: LLM segmentation model (default: `12B`)
- `--lang <code-or-name>`: transcription language (default: `auto`; recommended: set an explicit language for stable results and to reduce unexpected translation-like output; explicit values: `zh/Chinese`, `en/English`, `yue/Cantonese`, `fr/French`, `de/German`, `it/Italian`, `ja/Japanese`, `ko/Korean`, `pt/Portuguese`, `ru/Russian`, `es/Spanish`; in `auto`, forced alignment failure falls back to ASR without timestamps)
- `--prompt {short,medium,long,full}`: LLM split policy (default: `medium`; `short` aggressive, `medium` balanced, `long` less split, `full` sentence-end only)
- `--ollama-url <url>`: Ollama endpoint (default: `http://localhost:11434`)
- `--allow-insecure-ollama-url`: allow non-loopback `http://` Ollama endpoints
- `--separate-vocals`: enable Demucs preprocessing
- `--vocal-model <name>`: Demucs model name (default: `htdemucs`)
- `--no-use-vad`: disable VAD chunking
- `--chunk-duration <sec>`: target chunk duration in seconds (default: `60`, minimum `5`)
- `--vad-chunking-mode {speech_merge,silence_search}`: VAD chunking algorithm (default: `silence_search`; `speech_merge` merges consecutive detected speech regions up to target duration, `silence_search` chooses split points near silence around target points)
- `--vad-threshold <float>`: Silero VAD threshold (`0 < x < 1`, default: `0.45`; `silence_search` legacy-compatible default: `0.5`)
- `--speech-pad-ms <int>`: pre/post padding for speech segments in milliseconds (default: `150`; `silence_search` legacy-compatible default: `30`)
- `--vad-search-window <sec>`: silence-search range around target split points (used in `silence_search`, default: `10.0`)
- `--hpf <hz>`: high-pass filter cutoff frequency (minimum `20`)
- `--loudnorm`: enable 2-pass EBU R128 loudness normalization
- `--save-asr-raw <path>`: save raw ASR transcription text
- `--save-align-raw <path>`: save raw forced alignment JSON
- `--save-llm-input <path>`: save raw LLM prompt input (`--llm` must not be `none`)
- `--save-llm-raw <path>`: save raw LLM JSON output (`--llm` must not be `none`)
- `--max-batch-size <int>`: ASR inference batch size (default: `1`, minimum `1`)
- `--max-new-tokens <int>`: ASR max new tokens (default: `1024`, minimum `1`)
- `--device-default {auto,cpu,gpu}`: default device for local compute stages (default: `auto`)
- `--vad-device {auto,cpu,gpu}`: VAD device override (default: inherit `--device-default`)
- `--demucs-device {auto,cpu,gpu}`: Demucs device override (default: inherit `--device-default`)
- `--asr-device {auto,cpu,gpu}`: ASR device override (default: inherit `--device-default`)
- `--aligner-device {auto,cpu,gpu}`: forced aligner device override (default: inherit `--device-default`)
- `--llm-device {auto,cpu,gpu}`: LLM device hint override (default: inherit `--device-default`)
- `-y, --yes`: overwrite existing output files without confirmation

Setup mode (`uv run lotares --setup ...`):

- `--setup`: run model setup mode
- `--setup-asr <list>`: ASR models to prefetch (`1.7B`, `0.6B`, comma list, or `all`; default: `1.7B`)
- `--setup-llm <list>`: LLM models to prefetch (`12B`, `4B`, comma list, `none`, or `all`; default: `12B`)
- `--all-models`: prefetch all supported ASR + LLM models
- `--ollama-url <url>`: Ollama endpoint used during setup (default: `http://localhost:11434`)
- `--allow-insecure-ollama-url`: allow non-loopback `http://` Ollama endpoints during setup

Show full help:

```bash
uv run lotares --help
```

## Security and reliability defaults

- ASR/aligner revisions are pinned in code (`src/lotares/model_config.py`)
- Run path uses `trust_remote_code=False`
- Setup enforces owner allowlist for model repos
- Setup rejects unsafe weight formats and requires safetensors artifacts
- Non-loopback insecure Ollama HTTP URLs are blocked by default
- Non-interactive overwrite requires `--yes`

## Download integrity limitations

- End-to-end SHA256/digest verification is not enforced for every setup download path.
- Some runtime artifacts (for example, Ollama/Demucs/Silero fetch paths) are not currently pinned to immutable digest-level identifiers by this project.

## Disclaimer highlights

- No warranty: the software and outputs are provided "as is".
- Always review outputs: transcription/segmentation can be wrong or incomplete.
- Legal responsibility is yours: confirm rights for source media and subtitle distribution.
- Data may leave your machine when remote endpoints are used (`--ollama-url`), and debug files can store raw text locally.
- Third-party terms apply; pricing/quotas/rate limits mainly matter when you use remote/third-party endpoints.
- This project is not affiliated with third-party providers.

See `DISCLAIMER.md` for full risk and responsibility notes.

## Troubleshooting

- Missing ASR cache in run mode:
  - run `uv run lotares --setup` first
- VAD reports `torchaudio ... requires torchcodec`:
  - run `uv sync` and ensure `torchcodec` is installed in the same environment
- `ollama` errors:
  - ensure Ollama is installed/running and model is prepared in setup
- `ffmpeg` not found:
  - install `ffmpeg` and ensure it is in `PATH`
- Transcript appears in an unexpected language or looks translated:
  - rerun with explicit language (for example, `--lang English` / `--lang Korean`) instead of `--lang auto`
- `--separate-vocals` fails before run starts:
  - run `uv sync` to ensure the Demucs Python package is installed
- GPU stage instability:
  - VAD/Demucs stages automatically retry/fallback to CPU when GPU runtime canary fails

## Development

Run tests:

```bash
uv run python -m unittest discover -s tests
```

## Inspiration / Acknowledgements

- This project's VAD chunk-merge design was inspired by [WhisperX](https://github.com/m-bain/whisperX) (BSD-2-Clause).

## License

GPL-3.0-only. See `LICENSE`.
