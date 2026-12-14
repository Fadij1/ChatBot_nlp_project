"""Configuration loading, project paths and global seeding.

Course topic: Practical tools — reproducible experiment setup (supporting code,
no NLP technique). Every hyper-parameter lives in ``config/config.json``
(golden rule R5); code reads it through :func:`load_config` and never
hard-codes values.

Relative paths (in the config and passed to these functions) are resolved
against the project root, not the current working directory, so scripts work
from any folder.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from chatbot.utils.io import read_json
from chatbot.utils.seed import seed_everything

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = PROJECT_ROOT / "config"
DEFAULT_CONFIG_PATH = "config/config.json"


def resolve_path(path: str | Path) -> Path:
    """Return ``path`` as an absolute Path, relative paths taken from PROJECT_ROOT."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


@lru_cache(maxsize=8)
def _load_cached(resolved: str) -> dict[str, Any]:
    path = Path(resolved)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = read_json(path)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config root must be a JSON object: {path}")
    logger.debug("Loaded config from %s", path)
    return cfg


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load ``config.json`` (cached per resolved path).

    The same dict object is returned on every call, so a runtime change (for
    example ``hw.get_device`` switching the profile to "cpu" when CUDA is
    missing) is seen by every module.
    """
    return _load_cached(str(resolve_path(path).resolve()))


def clear_config_cache() -> None:
    """Forget cached configs (used by tests)."""
    _load_cached.cache_clear()


def get_path(key: str, cfg: dict[str, Any] | None = None) -> Path:
    """Absolute path for ``config["paths"][key]`` (e.g. "data", "kb", "models").

    Raises:
        KeyError: if the key is not in the ``paths`` block.
    """
    cfg = cfg if cfg is not None else load_config()
    paths: dict[str, str] = cfg.get("paths", {})
    if key not in paths:
        raise KeyError(f"Unknown path key {key!r}; known keys: {sorted(paths)}")
    return resolve_path(paths[key])


def load_company_info() -> dict[str, Any]:
    """Load ``config/company_info.json``."""
    return read_json(CONFIG_DIR / "company_info.json")


def load_intents_schema() -> dict[str, Any]:
    """Load ``config/intents_schema.json`` (keys: ``version``, ``slots``, ``intents``)."""
    return read_json(CONFIG_DIR / "intents_schema.json")


def set_global_seed(seed: int | None = None) -> None:
    """Seed random, numpy and torch; defaults to ``config["seed"]`` (42)."""
    if seed is None:
        seed = int(load_config().get("seed", 42))
    seed_everything(seed)
