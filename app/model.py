"""CPU model lifecycle: load-on-demand from disk cache, offload after job.

Heavy imports (torch, nemo) happen lazily inside load_model() so that the API
process — which only enqueues jobs — never pays the import / memory cost.

Disk cache (model weights) lives in settings.hf_home and is downloaded once;
RAM is only occupied while a job runs (see app/tasks.py).
"""

import gc
import os
import threading
import time
from pathlib import Path
from typing import Optional

from .config import settings
from .logging_conf import get_logger

logger = get_logger(__name__)

# Point HuggingFace caches at the persistent volume *before* any HF/torch import.
os.environ.setdefault("HF_HOME", settings.hf_home)
os.environ.setdefault("HF_HUB_CACHE", str(Path(settings.hf_home) / "hub"))

_lock = threading.RLock()
_model = None  # held reference while warm
_last_used: float = 0.0


def _hf_login_if_needed() -> None:
    if not settings.hf_token:
        return
    from huggingface_hub import login

    login(token=settings.hf_token)
    logger.info("Logged into Hugging Face with provided token.")


def load_model():
    """Load the model into RAM from the on-disk cache (no re-download).

    Returns a held reference. Safe to call repeatedly; reuses a warm instance.
    """
    global _model, _last_used
    with _lock:
        if _model is not None:
            _last_used = time.time()
            return _model

        import torch  # local import keeps the API process light
        import nemo.collections.asr as nemo_asr

        torch.set_num_threads(settings.torch_num_threads)
        _hf_login_if_needed()

        logger.info(
            "Loading model '%s' on CPU (cache=%s)...",
            settings.model_name,
            settings.hf_home,
        )
        model = nemo_asr.models.ASRModel.from_pretrained(
            model_name=settings.model_name,
            map_location="cpu",
        )
        model.eval()
        _model = model
        _last_used = time.time()
        logger.info("Model loaded into memory.")
        return _model


def unload_model() -> None:
    """Release the model from RAM. Disk cache is untouched."""
    global _model
    with _lock:
        if _model is None:
            return
        logger.info("Offloading model from memory.")
        _model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():  # no-op on CPU hosts
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - defensive
            pass


def maybe_offload() -> None:
    """Offload according to configured policy.

    - offload_after_job + idle_timeout==0  -> always offload now.
    - idle_timeout > 0 -> keep warm; caller relies on a separate idle reaper.
    """
    if not settings.offload_after_job:
        return
    if settings.model_idle_timeout > 0:
        return  # warm-keep mode; reaper handles offload
    unload_model()


def offload_if_idle() -> bool:
    """Offload when the model has been idle past model_idle_timeout.

    Returns True if it offloaded. Used by an optional idle reaper thread.
    """
    if settings.model_idle_timeout <= 0:
        return False
    with _lock:
        if _model is None:
            return False
        if time.time() - _last_used >= settings.model_idle_timeout:
            unload_model()
            return True
    return False


def transcribe(wav_path: Path) -> str:
    """Run inference, mirroring the notebook's call shape."""
    model = load_model()
    out = model.transcribe([str(wav_path)])
    text = out[0] if isinstance(out, list) and out else out
    if text is None or (isinstance(text, str) and not text.strip()):
        raise RuntimeError("Empty transcript (audio may be silent or corrupt).")
    return str(text)


def is_loaded() -> bool:
    return _model is not None
