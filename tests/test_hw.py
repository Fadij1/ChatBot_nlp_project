"""Tests for chatbot.hw (device / precision utilities).

Course topic: NLP with Deep Learning — GPU training setup.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from chatbot import hw

ROOT = Path(__file__).resolve().parent.parent


def _hw(**kw) -> dict:
    base = {"profile": "gpu", "device": "auto", "precision": "bf16", "allow_tf32": True}
    base.update(kw)
    return {"hardware": base}


def test_cpu_device_requested() -> None:
    assert hw.get_device(_hw(device="cpu")).type == "cpu"


def test_missing_cuda_falls_back_to_cpu_profile(monkeypatch, caplog) -> None:
    monkeypatch.setattr(hw, "cuda_available", lambda: False)
    cfg = _hw()
    assert hw.get_device(cfg).type == "cpu"
    assert cfg["hardware"]["profile"] == "cpu"
    assert any("CPU profile" in r.message for r in caplog.records)


def test_accepts_hardware_block_directly(monkeypatch) -> None:
    monkeypatch.setattr(hw, "cuda_available", lambda: False)
    block = {"device": "cuda", "profile": "gpu"}
    assert hw.get_device(block).type == "cpu"
    assert block["profile"] == "cpu"


def test_amp_dtype_none_on_cpu() -> None:
    assert hw.get_amp_dtype(_hw(), torch.device("cpu")) is None


def test_amp_dtype_fp32_is_none() -> None:
    assert hw.get_amp_dtype(_hw(precision="fp32"), torch.device("cuda")) is None


def test_amp_dtype_fp16_needs_scaler() -> None:
    dtype = hw.get_amp_dtype(_hw(precision="fp16"), torch.device("cuda"))
    assert dtype == torch.float16
    assert hw.needs_grad_scaler(dtype)
    assert not hw.needs_grad_scaler(torch.bfloat16)
    assert not hw.needs_grad_scaler(None)


def test_autocast_ctx_noop_on_cpu() -> None:
    with hw.autocast_ctx(torch.device("cpu"), torch.bfloat16):
        x = torch.ones(2, 2) @ torch.ones(2, 2)
    assert x.dtype == torch.float32


def test_setup_backends_sets_flags() -> None:
    try:
        hw.setup_backends(_hw(allow_tf32=False))
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
        assert torch.backends.cudnn.benchmark is True
        hw.setup_backends(_hw(allow_tf32=True))
        assert torch.backends.cuda.matmul.fp32_precision == "tf32"
    finally:
        hw.setup_backends(_hw(allow_tf32=True))


def test_vram_report_keys_and_cpu_zeros(monkeypatch) -> None:
    monkeypatch.setattr(hw, "cuda_available", lambda: False)
    rep = hw.vram_report("t")
    assert rep["device"] == "cpu"
    assert {"allocated_gb", "reserved_gb", "max_allocated_gb"} <= set(rep)
    assert rep["max_allocated_gb"] == 0.0


def test_free_gpu_runs_without_error() -> None:
    hw.free_gpu(torch.zeros(3), object())


def test_is_oom_error() -> None:
    assert hw.is_oom_error(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    assert hw.is_oom_error(RuntimeError("CUDA error: out of memory"))
    assert not hw.is_oom_error(RuntimeError("shape mismatch"))
    assert not hw.is_oom_error(ValueError("out of memory"))


def test_enable_gradient_checkpointing() -> None:
    class Enc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.on = False

        def gradient_checkpointing_enable(self) -> None:
            self.on = True

    class Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = Enc()

    w = Wrapper()
    assert hw.enable_gradient_checkpointing(w) is True and w.encoder.on
    assert hw.enable_gradient_checkpointing(nn.Linear(2, 2)) is False


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_bf16_available() -> None:
    assert hw.get_device(_hw()).type == "cuda"
    assert hw.get_amp_dtype(_hw(), torch.device("cuda")) == torch.bfloat16


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_check_gpu_script() -> None:
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_gpu.py"), "--size", "1024", "--repeats", "2"],
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert "bf16 supported       : True" in out.stdout
    assert out.stdout.strip().endswith("CUDA OK")
