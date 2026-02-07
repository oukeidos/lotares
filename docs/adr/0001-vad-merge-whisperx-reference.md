# ADR-0001: WhisperX-Inspired VAD Merge Logic

- Status: Accepted
- Date: 2026-02-06
- Decision Maker: oukeidos (lotares maintainer)

## Context

lotares splits audio into chunks before ASR. We wanted a chunking strategy that is simple, predictable, and robust on real speech data.

WhisperX uses a practical flow: `VAD detection -> merge by chunk_size`. This approach was a good fit to inform our own implementation design.

## Decision

We adopt the following design, inspired by WhisperX:

1. Detect speech segments with Silero VAD.
2. Merge consecutive segments using the rule `segment.end - chunk_start > chunk_size`.
3. If the last chunk is too short, merge it into the previous chunk.

The implementation policy is:

- Do not copy WhisperX source files directly.
- Keep lotares runtime behavior and interfaces aligned with lotares requirements.
- Record source attribution in both code comments and ADR documentation.

## Implementation Notes

- Main files: `src/lotares/vad.py`, `src/lotares/audio.py`, `src/lotares/cli_args.py`
- Validation tests: `tests/test_vad_offline_policy.py`

## Reference

- WhisperX repository: https://github.com/m-bain/whisperX
- Reviewed snapshot: `6ec4a020489d904c4f2cd1ed097674232d2692d4`
- Reviewed files:
  - `whisperx/vads/vad.py`
  - `whisperx/vads/silero.py`

## Consequences

Positive:

- Simpler and more predictable chunk merge behavior.
- Lower maintenance complexity for VAD chunk construction.

Trade-offs:

- This is an inspired reimplementation, not a line-by-line equivalent.
- Fine-grained behavior may differ from upstream WhisperX details.
