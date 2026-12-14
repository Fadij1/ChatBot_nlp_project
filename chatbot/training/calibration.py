"""Temperature scaling and expected calibration error.

Course topic: Evaluation of NLP systems — probability calibration of neural
classifiers (softmax with temperature). Spec §18.3.

OOS detection and the soft-voting ensemble both threshold or average
probabilities, so each neural classifier is calibrated on the VALIDATION split:
a single temperature ``T`` is fitted by minimising the negative log-likelihood
of ``softmax(logits / T)`` with LBFGS. ``T`` is stored in
``models/<name>/calibration.json``.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from chatbot.utils.io import read_json, write_json

logger = logging.getLogger(__name__)

CALIBRATION_FILE = "calibration.json"
_T_MIN, _T_MAX = 0.05, 20.0


def _as_tensor(x: Any, dtype: torch.dtype) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.detach().to("cpu", dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def fit_temperature(val_logits: Any, val_labels: Any, max_iter: int = 100) -> float:
    """Temperature ``T`` minimising the validation NLL (LBFGS on ``log T``).

    ``T > 1`` softens over-confident models, ``T < 1`` sharpens them. The
    result is clamped to [0.05, 20].
    """
    logits = _as_tensor(val_logits, torch.float64)
    labels = _as_tensor(val_labels, torch.long)
    if logits.ndim != 2 or logits.size(0) != labels.size(0) or logits.size(0) == 0:
        raise ValueError(f"expected logits [N, C] and labels [N], got {tuple(logits.shape)} / {tuple(labels.shape)}")
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    before = float(F.cross_entropy(logits, labels))
    optimizer.step(closure)
    temperature = float(np.clip(math.exp(float(log_t.detach())), _T_MIN, _T_MAX))
    after = float(F.cross_entropy(logits / temperature, labels))
    logger.info("Temperature scaling: T=%.3f, val NLL %.4f -> %.4f", temperature, before, after)
    return temperature


def apply_temperature(logits: Any, temperature: float) -> np.ndarray:
    """Calibrated probabilities ``softmax(logits / T)`` as a NumPy array."""
    t = _as_tensor(logits, torch.float64)
    return torch.softmax(t / temperature, dim=-1).numpy()


def expected_calibration_error(probs: Any, labels: Any, n_bins: int = 15) -> float:
    """ECE: confidence-vs-accuracy gap, weighted over ``n_bins`` equal-width bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] != y.shape[0]:
        raise ValueError(f"expected probs [N, C] and labels [N], got {p.shape} / {y.shape}")
    if p.shape[0] == 0:
        return 0.0
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin i holds confidences in (edges[i], edges[i+1]]; 0.0 goes to the first bin
    idx = np.clip(np.searchsorted(edges, confidence, side="left") - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def save_calibration(model_dir: str | Path, temperature: float, **extra: Any) -> Path:
    """Write ``{"temperature": T, ...}`` to ``<model_dir>/calibration.json``."""
    return write_json(Path(model_dir) / CALIBRATION_FILE, {"temperature": float(temperature), **extra})


def load_temperature(model_dir: str | Path) -> float:
    """Stored temperature, or 1.0 (no calibration) if the file is missing."""
    path = Path(model_dir) / CALIBRATION_FILE
    if not path.exists():
        logger.warning("No %s in %s; using T=1.0", CALIBRATION_FILE, model_dir)
        return 1.0
    return float(read_json(path).get("temperature", 1.0))
