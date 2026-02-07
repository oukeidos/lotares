# DISCLAIMER

`lotares` is an AI-assisted subtitle generation/re-segmentation tool.
By using it, you acknowledge and agree to the following.

This document is a convenience notice only and does not replace `LICENSE` or third-party terms.

## 1) Intended Use

`lotares` is an automation tool that generates subtitle drafts from audio/video by combining:

- ASR + forced alignment
- LLM-based text re-segmentation (enabled by default)
- External binaries and third-party model artifacts

Output is intended for assisted editing, not guaranteed final publication quality.

## 2) No Warranty

The software is provided "as is", without warranties of correctness, fitness, availability, or non-infringement.
You are responsible for validating outputs and for any downstream use.

## 3) Limitation of Liability

To the maximum extent permitted by law, authors and contributors are not liable for direct, indirect,
incidental, special, consequential, or other damages arising from use of the software or its outputs.

## 4) Third-Party Services, Models, and Costs

`lotares` may depend on third-party software, model hubs, and services (for example Hugging Face model hosting,
Ollama runtime, and upstream model providers such as Qwen/Gemma).

- Third-party terms, licenses, policies, and usage restrictions apply.
- If you configure remote or third-party endpoints (instead of local-only runtime), their availability, pricing, quotas/rate limits, and data policies apply.
- With default local Ollama usage, `lotares` itself does not add third-party per-request API billing; you remain responsible for your own infrastructure/runtime costs.

## 5) Accuracy and Quality Limits

- Transcription, timing, and segmentation can be wrong or incomplete.
- Fallback paths may produce coarse segment boundaries when alignment/LLM stages degrade.
- Even when pipeline execution succeeds, subtitles may still require manual correction.

Do not use unreviewed output where errors can cause material harm (for example legal, medical, safety-critical, or compliance-sensitive contexts).

## 6) Security and Model Supply-Chain Boundaries

Current code includes hardening measures (pinned ASR revisions, `trust_remote_code=False` in run path, safetensors-oriented handling, owner allowlist checks during setup), but these reduce risk rather than eliminate it.

You still assume risk for:

- Upstream model/source compromise
- Malicious or unexpected artifacts in caches or dependencies
- Local environment compromise (PATH hijack, poisoned binaries, etc.)

Treat model/dependency updates as security-sensitive changes.

## 7) Data and Privacy

- Setup mode downloads model artifacts and may pull Ollama models over network.
- If `--llm` is enabled, transcript text is sent to the configured Ollama endpoint.
- Remote plain HTTP Ollama URLs are blocked by default and require explicit insecure override.
- Local files may include raw transcript/prompt/model output (`--save-*` options), generated subtitle files, and temporary processing files.

For sensitive content, use local endpoints, encrypted transport, and controlled storage locations.

## 8) Content Rights and Compliance

- You must have rights to process source media and distribute generated subtitles.
- You must comply with applicable law (copyright, privacy, biometric/voice rules, platform terms).
- Project code license and model/service licenses are separate obligations.
  See `LICENSE`, `THIRD_PARTY_NOTICES.md`, and upstream model/service terms.

## 9) Operational Dependencies and Failure Modes

`lotares` depends on external tools/services (for example `ffmpeg`, optional `demucs`, optional `ollama`).
Failures in those components, missing models, incompatible hardware, or environment drift can cause run failure.

Run initial setup and a small sample job before production/batch usage.

## 10) Trademark Notice

Names such as Qwen, Gemma, Ollama, and Hugging Face may be trademarks or registered trademarks of
their respective owners. They are used for descriptive/reference purposes only.

## 11) No Affiliation

`lotares` is not affiliated with, endorsed by, or sponsored by any third-party model/service provider referenced
in this project.

## 12) User Responsibility

By using this project, you acknowledge these risks and accept responsibility for configuration, validation, legal compliance, and safe deployment in your environment.
