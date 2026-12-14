"""Device and precision utilities (GPU first, CPU safe).

Course topic: NLP with Deep Learning — training neural networks on GPU
(PyTorch mixed precision; supporting code, no NLP technique). Spec §18.2.

Every PyTorch / Hugging Face component asks this module for its device and
autocast dtype, so the whole project switches between the GPU profile and the
CPU fallback in one place (golden rule R4): when CUDA is missing,
:func:`get_device` logs a WARNING and sets ``config["hardware"]["profile"]``
to ``"cpu"`` instead of crashing.
"""

from __future__ import annotations

import contextlib
import gc
import logging
from typing import Any, ContextManager

import torch

logger = logging.getLogger(__name__)

_GB = 1024**3
_VALID_DEVICES = {"auto", "cuda", "cpu"}
_VALID_PRECISIONS = {"bf16", "fp16", "fp32"}


def _hardware_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Return the ``hardware`` block whether given the full config or the block itself."""
    if cfg is None:
        from chatbot.config import load_config

        cfg = load_config()
    if "hardware" in cfg:
        return cfg["hardware"]
    return cfg


def cuda_available() -> bool:
    """``torch.cuda.is_available()`` that never raises (broken drivers return False)."""
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - driver-level failure
        logger.exception("torch.cuda.is_available() failed; treating CUDA as unavailable")
        return False


def get_device(cfg: dict[str, Any] | None = None) -> torch.device:
    """Pick the training / inference device from ``hardware.device``.

    ``"auto"`` and ``"cuda"`` use CUDA when it is available. Otherwise the
    function logs a WARNING, switches ``hardware.profile`` to ``"cpu"`` in the
    (shared, cached) config dict and returns the CPU device. ``"cpu"`` always
    returns the CPU device.
    """
    hw = _hardware_cfg(cfg)
    requested = str(hw.get("device", "auto")).lower()
    if requested not in _VALID_DEVICES:
        logger.warning("Unknown hardware.device %r; using 'auto'", requested)
        requested = "auto"
    if requested == "cpu":
        return torch.device("cpu")
    if cuda_available():
        return torch.device("cuda")
    if hw.get("profile") != "cpu":
        logger.warning(
            "CUDA is not available (hardware.device=%r): falling back to the CPU profile. "
            "If this machine has an NVIDIA GPU, reinstall the CUDA build of torch (README -> Setup).",
            requested,
        )
        hw["profile"] = "cpu"
    return torch.device("cpu")


def get_amp_dtype(cfg: dict[str, Any] | None = None, device: torch.device | None = None) -> torch.dtype | None:
    """Autocast dtype for ``hardware.precision`` on ``device``; None means "no autocast".

    - ``"bf16"`` on a GPU that supports it -> ``torch.bfloat16``
      (on an older GPU without bf16 it falls back to fp16 with a WARNING);
    - ``"fp16"`` -> ``torch.float16`` (needs a GradScaler, see :func:`needs_grad_scaler`);
    - ``"fp32"`` or a CPU device -> None.
    """
    hw = _hardware_cfg(cfg)
    device = device if device is not None else get_device(cfg)
    precision = str(hw.get("precision", "bf16")).lower()
    if precision not in _VALID_PRECISIONS:
        logger.warning("Unknown hardware.precision %r; using fp32", precision)
        return None
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        logger.warning("GPU does not support bf16; using fp16 with a GradScaler instead")
        return torch.float16
    return torch.float16


def needs_grad_scaler(amp_dtype: torch.dtype | None) -> bool:
    """fp16 needs loss scaling to avoid gradient underflow; bf16 and fp32 do not."""
    return amp_dtype == torch.float16


def autocast_ctx(device: torch.device, amp_dtype: torch.dtype | None) -> ContextManager[Any]:
    """``torch.autocast`` for CUDA + a dtype, otherwise a no-op context."""
    if amp_dtype is None or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def setup_backends(cfg: dict[str, Any] | None = None) -> None:
    """Enable TF32 matmuls (per ``hardware.allow_tf32``) and ``cudnn.benchmark``.

    ``cudnn.benchmark`` makes runs slightly non-deterministic, which is why
    GPU results are reported as mean ± std over 3 seeds.
    """
    hw = _hardware_cfg(cfg)
    allow_tf32 = bool(hw.get("allow_tf32", True))
    if hasattr(torch.backends, "fp32_precision"):
        # torch >= 2.9: new API. Mixing it with the legacy allow_tf32 flags
        # raises, and transformers also uses the new API on these versions.
        mode = "tf32" if allow_tf32 else "ieee"
        torch.backends.fp32_precision = mode
        torch.backends.cuda.matmul.fp32_precision = mode
        torch.backends.cudnn.conv.fp32_precision = mode
    else:  # pragma: no cover - older torch
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = True
    logger.debug("Backends set: tf32=%s, cudnn.benchmark=True", allow_tf32)


def vram_report(tag: str = "", device: torch.device | None = None) -> dict[str, Any]:
    """Allocated / reserved / peak VRAM in GB (zeros on CPU), logged at INFO."""
    report: dict[str, Any] = {"tag": tag, "device": "cpu", "allocated_gb": 0.0,
                              "reserved_gb": 0.0, "max_allocated_gb": 0.0, "total_gb": 0.0}
    use_cuda = cuda_available() and (device is None or device.type == "cuda")
    if use_cuda:
        idx = torch.cuda.current_device() if device is None or device.index is None else device.index
        report.update(
            device=torch.cuda.get_device_name(idx),
            allocated_gb=round(torch.cuda.memory_allocated(idx) / _GB, 3),
            reserved_gb=round(torch.cuda.memory_reserved(idx) / _GB, 3),
            max_allocated_gb=round(torch.cuda.max_memory_allocated(idx) / _GB, 3),
            total_gb=round(torch.cuda.get_device_properties(idx).total_memory / _GB, 3),
        )
    logger.info(
        "VRAM[%s] allocated=%.3f GB reserved=%.3f GB peak=%.3f GB",
        tag, report["allocated_gb"], report["reserved_gb"], report["max_allocated_gb"],
    )
    return report


def peak_vram_gb() -> float:
    """Peak allocated VRAM (GB) since the last reset; 0.0 without CUDA."""
    if not cuda_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / _GB, 3)


def free_gpu(*objs: Any) -> None:
    """Release GPU memory between training steps.

    Drops this function's references to ``objs``, runs the garbage collector,
    empties the CUDA cache and resets the peak-memory counter. The caller must
    also drop its own references (``del model``) for the memory to be freed.
    """
    for obj in objs:
        del obj
    gc.collect()
    if cuda_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def is_oom_error(exc: BaseException) -> bool:
    """True for CUDA out-of-memory errors (typed or the older RuntimeError message)."""
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def enable_gradient_checkpointing(model: Any) -> bool:
    """Turn on gradient checkpointing on ``model`` or its ``encoder``; False if unsupported."""
    for candidate in (model, getattr(model, "encoder", None)):
        fn = getattr(candidate, "gradient_checkpointing_enable", None)
        if callable(fn):
            fn()
            logger.info("Gradient checkpointing enabled on %s", type(candidate).__name__)
            return True
    logger.info("%s does not support gradient checkpointing", type(model).__name__)
    return False
