# Changelog

## [0.1.1] - 2026-02-17
- Suppress `nagisa.tagger` `SyntaxWarning` on Python 3.12 by adding a targeted warnings filter before importing `qwen_asr`
- Pin audio/runtime dependency stack for stable `uv sync` behavior:
  - `torch>=2.9,<2.10`
  - `torchaudio>=2.9,<2.10`
  - `torchcodec>=0.9,<0.10`
- Regenerate `uv.lock` to align resolved versions (`torch 2.9.1`, `torchaudio 2.9.1`, `torchcodec 0.9.1`)
- Add runtime preflight + stage-level fallback for VAD/Demucs:
  - validate TorchCodec-backed torchaudio audio I/O compatibility for VAD
  - run CUDA canary checks and fall back to CPU per stage when GPU runtime is unstable
- Switch vocal separation execution from external `demucs` CLI process to in-process Demucs execution for runtime consistency
- Suppress only known TorchCodec save-parameter compatibility warnings (`encoding`, `bits_per_sample`) during Demucs export
- Documentation updates

## [0.1.0] - 2026-02-07
- Initial release
