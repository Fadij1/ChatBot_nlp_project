"""Device and precision utilities (GPU first, CPU safe).

Course topic: NLP with Deep Learning — training neural networks on GPU
(PyTorch mixed precision; supporting code, no NLP technique). Spec §18.2.

Every PyTorch / Hugging Face component asks this module for its device and
autocast dtype, so the whole project switches between the GPU profile and the
CPU fallback in one place (golden rule R4): when CUDA is missing,
:func:`get_device` logs a WARNING and sets ``config["hardware"]["profile"]``
to ``"cpu"`` instead of crashing.

Run-time CPU fallback (P-G5, spec §18.10): components that hold models
register with :func:`register_for_cpu_fallback`. When a CUDA failure
happens at chat time, :func:`recover_from_cuda_failure` switches CUDA off
for the process (:func:`disable_cuda`) and moves every registered model to
the CPU (:func:`move_to_cpu`); :func:`with_cpu_fallback` wraps a call with
that recovery and one retry.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import threading
import weakref
from typing import Any, Callable, ContextManager, TypeVar

import torch

logger = logging.getLogger(__name__)

_GB = 1024**3
_VALID_DEVICES = {"auto", "cuda", "cpu"}
_VALID_PRECISIONS = {"bf16", "fp16", "fp32"}

# Run-time CUDA fallback (spec §18.10, P-G5): the reason CUDA was switched off, and the objects
# (NLU components, response engine, KB QA) whose models move to the CPU when that happens.
_CUDA_DISABLED: str | None = None
_FALLBACK_TARGETS: "weakref.WeakSet[Any]" = weakref.WeakSet()
_FALLBACK_STRONG: list[Any] = []                 # objects that cannot be weakly referenced
_FALLBACK_LOCK = threading.RLock()
_CUDA_ERROR_MARKERS = ("cuda", "cublas", "cudnn", "nccl", "device-side assert", "out of memory")


def _hardware_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Return the ``hardware`` block whether given the full config or the block itself."""
    if cfg is None:
        from chatbot.config import load_config

        cfg = load_config()
    if "hardware" in cfg:
        return cfg["hardware"]
    return cfg


def cuda_available() -> bool:
    """``torch.cuda.is_available()`` that never raises (broken drivers return False).

    False after :func:`disable_cuda` (a CUDA failure at run time), so every
    later :func:`get_device` call, lazy loads included, picks the CPU.
    """
    if _CUDA_DISABLED is not None:
        return False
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
        if _CUDA_DISABLED is not None:
            logger.warning("CUDA disabled after a failure (%s): using the CPU", _CUDA_DISABLED)
        else:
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


def is_cuda_failure(exc: BaseException) -> bool:
    """True for errors raised by CUDA itself: out of memory, a lost device, cuBLAS / cuDNN failures."""
    if is_oom_error(exc):
        return True
    accel = getattr(torch, "AcceleratorError", None)
    if accel is not None and isinstance(exc, accel):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    return any(marker in msg for marker in _CUDA_ERROR_MARKERS)


def disable_cuda(reason: str) -> bool:
    """Switch CUDA off for the rest of the process; False when it already was."""
    global _CUDA_DISABLED
    with _FALLBACK_LOCK:
        if _CUDA_DISABLED is not None:
            return False
        _CUDA_DISABLED = str(reason)[:300] or "unknown CUDA failure"
    logger.warning("CUDA failed at run time (%s): every model moves to the CPU", _CUDA_DISABLED)
    return True


def cuda_disabled() -> str | None:
    """The reason CUDA was switched off by :func:`disable_cuda`, or None."""
    return _CUDA_DISABLED


def _reset_cuda_fallback() -> None:
    """Undo :func:`disable_cuda` and forget the registered objects (tests only)."""
    global _CUDA_DISABLED
    with _FALLBACK_LOCK:
        _CUDA_DISABLED = None
        _FALLBACK_TARGETS.clear()
        _FALLBACK_STRONG.clear()


def _is_cuda_device(value: Any) -> bool:
    if isinstance(value, torch.device):
        return value.type == "cuda"
    return isinstance(value, str) and value.startswith("cuda")


def _cpu_like(value: Any) -> Any:
    return torch.device("cpu") if isinstance(value, torch.device) else "cpu"


def move_to_cpu(*objs: Any, max_depth: int = 6) -> int:
    """Move every model and tensor reachable from ``objs`` to the CPU, in fp32; returns the modules moved.

    Walks the attributes of project objects (``chatbot.*`` classes), lists,
    tuples and dicts: ``torch.nn.Module`` values (Hugging Face models,
    SentenceTransformer / CrossEncoder, the PyTorch networks) go to the CPU
    in float32 (half / bfloat16 weights are slow or unsupported there),
    CUDA tensors are copied to the CPU, and cached device attributes
    (``_device`` / ``device`` holding ``"cuda"``) become ``"cpu"`` so the
    next call (which moves its inputs to ``self.device``) runs on the CPU.
    Third-party objects other than modules are not entered.
    """
    seen: set[int] = set()
    moved = 0

    def visit(obj: Any, depth: int) -> Any:
        nonlocal moved
        if isinstance(obj, torch.Tensor):
            return obj.cpu() if obj.is_cuda else obj
        if id(obj) in seen or depth > max_depth or obj is None or isinstance(obj, (str, bytes, int, float, bool)):
            return obj
        seen.add(id(obj))
        if isinstance(obj, torch.nn.Module):
            obj.to("cpu")
            if any(p.is_floating_point() and p.dtype != torch.float32 for p in obj.parameters()):
                obj.float()
            moved += 1
            return obj
        if isinstance(obj, dict):
            for key in list(obj):
                obj[key] = visit(obj[key], depth + 1)
            return obj
        if isinstance(obj, list):
            obj[:] = [visit(v, depth + 1) for v in obj]
            return obj
        if isinstance(obj, tuple):
            for v in obj:
                visit(v, depth + 1)
            return obj
        if not type(obj).__module__.startswith("chatbot") or not hasattr(obj, "__dict__"):
            return obj
        for name, value in list(vars(obj).items()):
            if name in ("_device", "device") and _is_cuda_device(value):
                setattr(obj, name, _cpu_like(value))
                continue
            new = visit(value, depth + 1)
            if new is not value:
                setattr(obj, name, new)
        return obj

    for obj in objs:
        visit(obj, 0)
    return moved


def register_for_cpu_fallback(*objs: Any) -> None:
    """Objects whose models :func:`recover_from_cuda_failure` moves to the CPU (weakly referenced)."""
    with _FALLBACK_LOCK:
        for obj in objs:
            if obj is None:
                continue
            try:
                _FALLBACK_TARGETS.add(obj)
            except TypeError:
                if not any(o is obj for o in _FALLBACK_STRONG):
                    _FALLBACK_STRONG.append(obj)


def recover_from_cuda_failure(exc: BaseException) -> bool:
    """The run-time CPU fallback of spec §18.10 (rule R4).

    When ``exc`` is a CUDA failure and CUDA is still on: switch CUDA off for
    the process, move every registered object's models to the CPU, release
    the CUDA cache and return True (the caller retries once). Otherwise
    (not a CUDA error, or already on the CPU) return False.
    """
    if not is_cuda_failure(exc):
        return False
    with _FALLBACK_LOCK:
        if not disable_cuda(f"{type(exc).__name__}: {exc}"):
            return False
        targets = list(_FALLBACK_TARGETS) + list(_FALLBACK_STRONG)
        moved = move_to_cpu(*targets)
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - the device may be gone
        pass
    logger.warning("CPU fallback: %d model(s) of %d component(s) moved to the CPU", moved, len(targets))
    return True


_T = TypeVar("_T")


def with_cpu_fallback(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """``fn(*args, **kwargs)``; on a CUDA failure, :func:`recover_from_cuda_failure` and one retry."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - only CUDA failures are retried; the rest re-raise
        if recover_from_cuda_failure(exc):
            return fn(*args, **kwargs)
        raise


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
