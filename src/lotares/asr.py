import torch
import logging
import warnings

# nagisa (transitive dependency of qwen_asr) emits a known Python 3.12 invalid
# escape SyntaxWarning at import time; suppress only that specific warning.
warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    module=r"nagisa\.tagger",
)

from qwen_asr import Qwen3ASRModel
from transformers import logging as transformers_logging
from .model_config import (
    DEFAULT_ASR_MODEL_BUNDLE,
    DEFAULT_TRUST_REMOTE_CODE,
    REMOTE_CODE_OWNER_ALLOWLIST,
)
from .validators import require_int_ge

# Suppress warnings like "The following generation flags are not valid and may be ignored: ['temperature']"
transformers_logging.set_verbosity_error()
logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "es": "Spanish",
}


def normalize_language(language):
    """Normalizes language code/name into canonical name expected by qwen-asr."""
    if language is None:
        return None
    if not isinstance(language, str) or not language.strip():
        raise ValueError("Language must be a non-empty string.")

    lang_key = language.strip().lower()
    if lang_key == "auto":
        return None

    # Full-name input support (case-insensitive)
    for canonical in SUPPORTED_LANGUAGES.values():
        if lang_key == canonical.lower():
            return canonical

    # Code input support
    if lang_key in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[lang_key]

    supported_pairs = ", ".join([f"{code}/{name}" for code, name in SUPPORTED_LANGUAGES.items()])
    raise ValueError(
        f"Unsupported language: {language}. "
        f"Supported: auto, {supported_pairs}"
    )

class Qwen3ASR:
    def __init__(
        self,
        model_id=DEFAULT_ASR_MODEL_BUNDLE.asr_model_id,
        model_revision=DEFAULT_ASR_MODEL_BUNDLE.asr_revision,
        forced_aligner_model_id=DEFAULT_ASR_MODEL_BUNDLE.forced_aligner_model_id,
        forced_aligner_revision=DEFAULT_ASR_MODEL_BUNDLE.forced_aligner_revision,
        max_inference_batch_size=32,
        max_new_tokens=512,
        asr_device="cpu",
        aligner_device="cpu",
        allow_online=False,
        trust_remote_code=DEFAULT_TRUST_REMOTE_CODE,
        remote_code_owner_allowlist=REMOTE_CODE_OWNER_ALLOWLIST,
    ):
        require_int_ge("max_inference_batch_size", max_inference_batch_size, 1)
        require_int_ge("max_new_tokens", max_new_tokens, 1)
        if trust_remote_code:
            self._enforce_remote_code_allowlist(
                model_id,
                forced_aligner_model_id,
                remote_code_owner_allowlist,
            )

        self.device = "cuda" if asr_device == "gpu" else "cpu"
        self.aligner_device = "cuda" if aligner_device == "gpu" else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.aligner_dtype = torch.float16 if self.aligner_device == "cuda" else torch.float32
        logger.info(
            f"[ASR] Loading model={model_id} device={self.device} dtype={self.dtype}; "
            f"aligner_device={self.aligner_device} aligner_dtype={self.aligner_dtype}"
        )
        base_kwargs = {
            "device_map": self.device,
            "dtype": self.dtype,
            "revision": model_revision,
            "trust_remote_code": trust_remote_code,
            "use_safetensors": True,
            "forced_aligner": forced_aligner_model_id,
            "forced_aligner_kwargs": {
                "device_map": self.aligner_device,
                "dtype": self.aligner_dtype,
                "revision": forced_aligner_revision,
                "trust_remote_code": trust_remote_code,
                "use_safetensors": True,
            },
            "max_inference_batch_size": max_inference_batch_size,
            "max_new_tokens": max_new_tokens,
        }

        # Cache-first loading to support reliable local/offline execution.
        try:
            self.model = Qwen3ASRModel.from_pretrained(
                model_id,
                local_files_only=True,
                **base_kwargs,
            )
            logger.info("[ASR] Models loaded from local cache")
        except Exception as cache_error:
            if not allow_online:
                raise RuntimeError(
                    "Offline mode is enabled and required model files are not fully cached. "
                    "Run `lotares --setup` to download pinned model artifacts. "
                    f"Cache load failed: {cache_error}"
                )
            logger.info(
                f"[ASR] Local cache load failed ({cache_error}); trying online fetch"
            )
            try:
                self.model = Qwen3ASRModel.from_pretrained(
                    model_id,
                    local_files_only=False,
                    **base_kwargs,
                )
                logger.info("[ASR] Models loaded via online fetch")
            except Exception as online_error:
                raise RuntimeError(
                    "Failed to load ASR models from cache and online source. "
                    f"Cache error: {cache_error}; Online error: {online_error}"
                )

    @staticmethod
    def _enforce_remote_code_allowlist(model_id, forced_aligner_model_id, owner_allowlist):
        allowed = set(owner_allowlist or ())
        for repo_id in (model_id, forced_aligner_model_id):
            owner = repo_id.split("/", 1)[0]
            if owner not in allowed:
                allowed_text = ", ".join(sorted(allowed)) if allowed else "(empty)"
                raise ValueError(
                    "Remote code is only allowed for configured owners. "
                    f"Blocked repo '{repo_id}'. Allowed owners: {allowed_text}"
                )

    def transcribe(self, audio_path, language=None):
        """Transcribes the audio file and returns text and alignment info."""
        language = normalize_language(language)

        try:
            # The transcribe method returns a list of ASRTranscription objects.
            return self.model.transcribe(
                audio_path,
                language=language,
                return_time_stamps=True,
            )
        except Exception as align_err:
            if language is not None:
                raise
            logger.warning(
                "[ASR] Auto language + forced alignment failed "
                f"({align_err}); retrying without timestamps"
            )
            try:
                return self.model.transcribe(
                    audio_path,
                    language=None,
                    return_time_stamps=False,
                )
            except Exception as fallback_err:
                raise RuntimeError(
                    "ASR failed in auto language mode with and without forced alignment. "
                    f"Alignment error: {align_err}; Fallback error: {fallback_err}"
                ) from fallback_err

    def release_memory(self):
        """Releases the model and clears memory/cache."""
        logger.info("[ASR] Releasing model memory")
        import gc
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
