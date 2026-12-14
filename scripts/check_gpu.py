"""Check the CUDA / bf16 environment before GPU training (spec §18.1 step 4).

Course topic: NLP with Deep Learning — GPU setup for PyTorch (supporting
script, no NLP technique).

Prints the torch and CUDA versions, the device, total VRAM and bf16 support,
times a 4096x4096 bf16 matmul and prints "CUDA OK". Exits with code 1 (and a
hint) when CUDA is unavailable, for example after a CPU-only torch was
installed by accident (§18.12).

Usage:
    python scripts/check_gpu.py [--size 4096] [--repeats 10]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from chatbot.hw import setup_backends, vram_report  # noqa: E402

_GB = 1024**3


def time_matmul(size: int, repeats: int, dtype: torch.dtype) -> tuple[float, float]:
    """Return (mean ms per matmul, TFLOP/s) of a ``size``x``size`` matmul on CUDA."""
    a = torch.randn(size, size, device="cuda", dtype=dtype)
    b = torch.randn(size, size, device="cuda", dtype=dtype)
    for _ in range(3):  # warm-up (cuBLAS heuristics, clocks)
        a @ b
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        c = a @ b
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / repeats
    if not torch.isfinite(c).all():
        raise RuntimeError("matmul produced non-finite values")
    tflops = 2 * size**3 / elapsed / 1e12
    return elapsed * 1000, tflops


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=4096, help="matrix size (default 4096)")
    parser.add_argument("--repeats", type=int, default=10, help="timed matmuls (default 10)")
    args = parser.parse_args(argv)

    print(f"torch version        : {torch.__version__}")
    print(f"torch.version.cuda   : {torch.version.cuda}")
    available = torch.cuda.is_available()
    print(f"cuda available       : {available}")
    if not available:
        if torch.version.cuda is None:
            print("This is a CPU-only torch build. Reinstall the CUDA build inside the venv:\n"
                  "  pip install torch --index-url https://download.pytorch.org/whl/cu128")
        else:
            print("torch has CUDA support but no GPU is visible: check the NVIDIA driver (nvidia-smi).")
        print("CUDA NOT AVAILABLE — the project will run with the CPU profile.")
        return 1

    props = torch.cuda.get_device_properties(0)
    bf16 = torch.cuda.is_bf16_supported()
    print(f"device               : {torch.cuda.get_device_name(0)}")
    print(f"compute capability   : {props.major}.{props.minor}")
    print(f"total VRAM           : {props.total_memory / _GB:.2f} GB")
    print(f"bf16 supported       : {bf16}")
    print(f"cuDNN version        : {torch.backends.cudnn.version()}")

    setup_backends()
    dtype = torch.bfloat16 if bf16 else torch.float16
    ms, tflops = time_matmul(args.size, args.repeats, dtype)
    print(f"{args.size}x{args.size} {str(dtype).replace('torch.', '')} matmul : {ms:.2f} ms  ({tflops:.1f} TFLOP/s)")
    report = vram_report("check_gpu")
    print(f"peak VRAM (test)     : {report['max_allocated_gb']:.2f} GB")
    if not bf16:
        print("WARNING: bf16 is not supported; training will use fp16 + GradScaler.")
    print("CUDA OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
