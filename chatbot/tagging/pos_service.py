"""POS tagging service used by the pre-processor and later modules.

Course topic: POS Tagging — using a trained tagger (backoff / Brill / HMM),
universal tagset; mapping to WordNet POS for lemmatization
(``normalizer.to_wordnet_pos``).

``pos.tagger`` in the config chooses the tagger: "auto" picks the most
accurate one in ``reports/pos.json``; "hmm" / "backoff" (or any backoff-family
name, which loads ``models/pos_backoff.pkl``) force one; "nltk" uses
``nltk.pos_tag(tagset="universal")``. If the chosen model cannot be loaded the
service logs a WARNING and falls back to ``nltk.pos_tag``, then to tagging
everything NOUN (golden rule R6). Placeholder tokens (``__EMAIL__`` ...) are
always tagged NOUN.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol, Sequence

from chatbot.preprocessing.regex_cleaner import is_placeholder
from chatbot.tagging.backoff_tagger import BACKOFF_FAMILY, MODEL_FILES, load_tagger_file

logger = logging.getLogger(__name__)

PLACEHOLDER_TAG = "NOUN"


class Tagger(Protocol):
    def tag(self, tokens: Sequence[str]) -> list[tuple[str, str]]: ...


class _NLTKPerceptron:
    """``nltk.pos_tag`` with the universal tagset."""

    def tag(self, tokens: Sequence[str]) -> list[tuple[str, str]]:
        from nltk import pos_tag

        return pos_tag(list(tokens), tagset="universal")


def choose_tagger_name(cfg: dict[str, Any], reports_dir: Path | None = None) -> str:
    """Resolve ``pos.tagger`` ("auto" -> best accuracy in reports/pos.json)."""
    from chatbot.config import get_path
    from chatbot.utils.io import read_json

    name = cfg.get("pos", {}).get("tagger", "auto")
    if name != "auto":
        return name
    report_path = (reports_dir or get_path("reports", cfg)) / "pos.json"
    if not report_path.exists():
        logger.warning("%s not found (run scripts/train_all.py --only pos); using nltk.pos_tag", report_path)
        return "nltk"
    acc: dict[str, float] = read_json(report_path).get("accuracy", {})
    candidates = {n: a for n, a in acc.items() if n == "hmm" or n in BACKOFF_FAMILY}
    if not candidates:
        return "nltk"
    best = max(candidates, key=lambda n: candidates[n])
    # Only the best backoff-family tagger is saved, so any family member maps to it.
    return "hmm" if best == "hmm" else "backoff"


def load_tagger(name: str, models_dir: Path) -> Tagger:
    """Load a saved tagger ("hmm", "backoff" or a backoff-family name) or the NLTK one."""
    if name == "nltk":
        return _NLTKPerceptron()
    key = "hmm" if name == "hmm" else "backoff"
    if name not in ("hmm", "backoff", *BACKOFF_FAMILY):
        raise ValueError(f"Unknown POS tagger {name!r}")
    return load_tagger_file(models_dir / MODEL_FILES[key])


class POSService:
    """Tags token lists with universal tags; loads the tagger lazily on first use."""

    def __init__(self, cfg: dict[str, Any] | None = None, tagger: Tagger | None = None,
                 models_dir: Path | None = None, reports_dir: Path | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self.models_dir = models_dir
        self.reports_dir = reports_dir
        self._tagger: Tagger | None = tagger
        self.name: str = "custom" if tagger is not None else ""

    def _load(self) -> Tagger:
        from chatbot.config import get_path

        name = choose_tagger_name(self.cfg, self.reports_dir)
        models_dir = self.models_dir or get_path("models", self.cfg)
        try:
            tagger = load_tagger(name, models_dir)
        except Exception as exc:  # noqa: BLE001 - any load failure -> fallback (R6)
            logger.warning("POS tagger %r could not be loaded (%s); falling back to nltk.pos_tag", name, exc)
            name, tagger = "nltk", _NLTKPerceptron()
        self.name = name
        logger.info("POS tagger: %s", name)
        return tagger

    @property
    def tagger(self) -> Tagger:
        if self._tagger is None:
            self._tagger = self._load()
        return self._tagger

    def tag(self, tokens: Sequence[str]) -> list[tuple[str, str]]:
        """``[(token, UNIVERSAL_TAG)]``; placeholders are NOUN; never raises."""
        tokens = list(tokens)
        if not tokens:
            return []
        try:
            tags = [t for _, t in self.tagger.tag(tokens)]
        except Exception as exc:  # noqa: BLE001 - R6: tagging must not break a turn
            logger.warning("POS tagging failed (%s); trying nltk.pos_tag", exc)
            try:
                tags = [t for _, t in _NLTKPerceptron().tag(tokens)]
            except Exception as exc2:  # noqa: BLE001
                logger.warning("nltk.pos_tag failed too (%s); tagging everything NOUN", exc2)
                tags = [PLACEHOLDER_TAG] * len(tokens)
        return [(tok, PLACEHOLDER_TAG if is_placeholder(tok) else (tag or PLACEHOLDER_TAG))
                for tok, tag in zip(tokens, tags)]
