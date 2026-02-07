import ipaddress
import shutil
import subprocess
import logging
from pathlib import Path
from urllib.parse import urlparse

import requests

from .cli_args import SetupConfig
from .model_config import ASR_MODEL_BUNDLES, LLM_MODEL_TAGS, REMOTE_CODE_OWNER_ALLOWLIST

UNSAFE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")
UNSAFE_PATTERNS = ["*.bin", "*.pt", "*.pth", "*.ckpt", "*.pkl", "*.pickle"]
logger = logging.getLogger(__name__)


def _validate_repo_owner(repo_id):
    owner = repo_id.split("/", 1)[0]
    if owner not in REMOTE_CODE_OWNER_ALLOWLIST:
        allowed_text = ", ".join(sorted(REMOTE_CODE_OWNER_ALLOWLIST))
        raise RuntimeError(
            f"Blocked model repo '{repo_id}'. Allowed owners: {allowed_text}"
        )


def _snapshot_download(repo_id, revision):
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise RuntimeError(
            "huggingface_hub is required for setup mode. Install/repair transformers dependencies."
        ) from exc

    return Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_files_only=False,
            ignore_patterns=UNSAFE_PATTERNS,
        )
    )


def _verify_snapshot_safety(snapshot_dir):
    has_safetensors = False
    for path in snapshot_dir.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in UNSAFE_SUFFIXES:
            raise RuntimeError(f"Unsafe weight file is not allowed: {path}")
        if path.name.endswith(".safetensors") or path.name.endswith(".safetensors.index.json"):
            has_safetensors = True
    if not has_safetensors:
        raise RuntimeError(f"No safetensors artifacts found in snapshot: {snapshot_dir}")


def _prefetch_hf_repo(repo_id, revision):
    _validate_repo_owner(repo_id)
    logger.info(f"[SETUP] Prefetching repo {repo_id}@{revision}")
    snapshot_dir = _snapshot_download(repo_id=repo_id, revision=revision)
    _verify_snapshot_safety(snapshot_dir)
    logger.info(f"[SETUP] Cached at: {snapshot_dir}")


def _is_local_ollama_url(ollama_url):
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


def _fetch_ollama_models(ollama_url):
    response = requests.get(f"{ollama_url}/api/tags", timeout=10)
    response.raise_for_status()
    data = response.json() or {}
    return {item.get("name") for item in data.get("models", []) if item.get("name")}


def _ensure_ollama_cli_ready():
    ollama_path = shutil.which("ollama")
    if not ollama_path:
        raise RuntimeError("`ollama` command not found in PATH.")
    try:
        result = subprocess.run(
            [ollama_path, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to run `ollama --version`: {exc}") from exc
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        extra = f" ({stderr})" if stderr else ""
        raise RuntimeError(f"`ollama --version` failed{extra}.")


def _ensure_ollama_model(ollama_url, model_tag):
    existing = _fetch_ollama_models(ollama_url)
    if model_tag in existing:
        logger.info(f"[SETUP] Ollama model already present: {model_tag}")
        return

    if not _is_local_ollama_url(ollama_url):
        raise RuntimeError(
            f"Ollama model '{model_tag}' is missing on remote server {ollama_url}. "
            "Automatic pull is only supported for local loopback URLs."
        )

    logger.info(f"[SETUP] Pulling Ollama model: {model_tag}")
    subprocess.run(["ollama", "pull", model_tag], check=True)
    existing = _fetch_ollama_models(ollama_url)
    if model_tag not in existing:
        raise RuntimeError(f"`ollama pull {model_tag}` completed, but model is still unavailable.")


def _prefetch_vad_cache():
    logger.info("[SETUP] Prefetching Silero VAD cache")
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("torch is required to prefetch Silero VAD cache.") from exc

    torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=False,
        trust_repo=True,
    )
    logger.info("[SETUP] Silero VAD cache ready")


def _prefetch_demucs_weights(model_name="htdemucs"):
    logger.info(f"[SETUP] Prefetching Demucs weights (model={model_name})")
    try:
        # Download/load model weights directly via Demucs Python API.
        from demucs.pretrained import get_model

        get_model(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to prefetch Demucs weights for model '{model_name}': {exc}"
        ) from exc

    logger.info("[SETUP] Demucs weights ready")


def run_setup(config: SetupConfig):
    repos = {}
    for size in config.asr_models:
        bundle = ASR_MODEL_BUNDLES[size]
        repos[(bundle.asr_model_id, bundle.asr_revision)] = None
        repos[(bundle.forced_aligner_model_id, bundle.forced_aligner_revision)] = None

    for repo_id, revision in repos:
        _prefetch_hf_repo(repo_id=repo_id, revision=revision)

    _prefetch_vad_cache()
    _prefetch_demucs_weights()

    if config.llm_models:
        _ensure_ollama_cli_ready()
        for llm_size in config.llm_models:
            model_tag = LLM_MODEL_TAGS[llm_size]
            _ensure_ollama_model(config.ollama_url, model_tag)

    logger.info(
        "[SETUP] Completed. Requested models, VAD cache, and Demucs weights are ready"
    )
