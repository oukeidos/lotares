# Changelog

## [0.1.1] - 2026-02-17
- Pin audio/runtime dependency stack for stable `uv sync` behavior:
  - `torch>=2.9,<2.10`
  - `torchaudio>=2.9,<2.10`
  - `torchcodec>=0.9,<0.10`
- Add runtime preflight + stage-level fallback for VAD/Demucs:
  - validate TorchCodec-backed torchaudio audio I/O compatibility for VAD
  - run CUDA canary checks and fall back to CPU per stage when GPU runtime is unstable
- Switch vocal separation execution from external `demucs` CLI process to in-process Demucs execution for runtime consistency
- Suppress only known TorchCodec save-parameter compatibility warnings (`encoding`, `bits_per_sample`) during Demucs export
- Suppress `nagisa.tagger` `SyntaxWarning` on Python 3.12 by adding a targeted warnings filter before importing `qwen_asr`
- Documentation updates

## [0.1.0] - 2026-02-07
- Initial release
