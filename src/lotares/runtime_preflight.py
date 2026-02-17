import importlib
import re

import torch


def _error_summary(error):
    text = str(error or "").strip()
    if not text:
        return type(error).__name__
    return text.splitlines()[0]


def _parse_major_minor(version_text):
    match = re.match(r"^\s*(\d+)\.(\d+)", str(version_text or ""))
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def check_torchaudio_audio_io_stack():
    """
    Validate torchaudio runtime requirements for audio I/O used by Silero VAD.

    torchaudio >= 2.9 delegates load() to TorchCodec; treat missing torchcodec as
    a hard incompatibility for VAD and return a clear remediation message.
    """
    try:
        torchaudio = importlib.import_module("torchaudio")
    except Exception as e:
        return False, f"failed to import torchaudio ({type(e).__name__}: {e})"

    version_text = getattr(torchaudio, "__version__", "")
    parsed = _parse_major_minor(version_text)
    if parsed is None or parsed < (2, 9):
        return True, None

    try:
        importlib.import_module("torchcodec")
    except Exception as e:
        return (
            False,
            "torchaudio "
            f"{version_text} requires torchcodec for audio I/O "
            f"({type(e).__name__}: {_error_summary(e)})",
        )
    return True, None


def run_cuda_canary():
    """
    Run a minimal CUDA probe that catches lazy-init/runtime failures.
    """
    try:
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() returned False"
        probe = torch.tensor([1.0], device="cuda")
        _ = float((probe * probe).sum().item())
        torch.cuda.synchronize()
        return True, None
    except Exception as e:
        return False, f"{type(e).__name__}: {_error_summary(e)}"
