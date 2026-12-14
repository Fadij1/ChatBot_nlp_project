"""Global seeding for reproducible experiments (seed = 42 everywhere).

Course topic: Practical tools — reproducible ML experiments (supporting code,
no NLP technique). Seeds Python ``random``, NumPy and PyTorch (CPU + CUDA) when
installed. scikit-learn and gensim take ``random_state`` / ``seed`` arguments
that callers read from ``config["seed"]``.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED, deterministic_torch: bool = False) -> None:
    """Seed random, numpy and torch (if importable).

    ``deterministic_torch`` is off by default: cudnn.benchmark is enabled for
    GPU speed (spec §18.2), which is why GPU results are reported over 3 seeds.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        logger.debug("torch not installed; seeded random and numpy only")
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic_torch, warn_only=True)
    logger.debug("Global seed set to %d", seed)


def make_rng(seed: int = DEFAULT_SEED) -> random.Random:
    """Return an independent ``random.Random`` stream.

    Used where a component needs its own random stream (e.g. train-time
    augmentation vs. the noisy test-set generator) so the streams never
    share state.
    """
    return random.Random(seed)


def make_np_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Return an independent NumPy ``Generator``."""
    return np.random.default_rng(seed)
