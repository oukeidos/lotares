from dataclasses import dataclass


@dataclass(frozen=True)
class AsrModelBundle:
    asr_model_id: str
    asr_revision: str
    forced_aligner_model_id: str
    forced_aligner_revision: str


ASR_MODEL_BUNDLES = {
    "0.6B": AsrModelBundle(
        asr_model_id="Qwen/Qwen3-ASR-0.6B",
        asr_revision="5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
        forced_aligner_model_id="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_revision="c7cbfc2048c462b0d63a45797104fc9db3ad62b7",
    ),
    "1.7B": AsrModelBundle(
        asr_model_id="Qwen/Qwen3-ASR-1.7B",
        asr_revision="7278e1e70fe206f11671096ffdd38061171dd6e5",
        forced_aligner_model_id="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_revision="c7cbfc2048c462b0d63a45797104fc9db3ad62b7",
    ),
}

LLM_MODEL_TAGS = {
    "4B": "gemma3:4b-it-qat",
    "12B": "gemma3:12b-it-qat",
}

DEFAULT_ASR_MODEL_BUNDLE = ASR_MODEL_BUNDLES["0.6B"]
DEFAULT_TRUST_REMOTE_CODE = False
REMOTE_CODE_OWNER_ALLOWLIST = ("Qwen",)


def get_asr_model_bundle(model_size: str) -> AsrModelBundle:
    try:
        return ASR_MODEL_BUNDLES[model_size]
    except KeyError as exc:
        supported = ", ".join(sorted(ASR_MODEL_BUNDLES))
        raise ValueError(f"Unsupported ASR model size: {model_size}. Supported: {supported}") from exc
