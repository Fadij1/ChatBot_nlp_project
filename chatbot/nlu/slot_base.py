"""Shared pieces of the BIO slot taggers: data loading, token normalization, BIO repair, spans.

Course topic: Sequence labelling — BIO encoding of slots (the RNN lecture's
slot-filling example), legal tag transitions, token -> character-span mapping.
Spec §7.6 (``slot_hmm.py`` / ``slot_rnn.py`` post-processing).

* :func:`load_slot_split` — ``data/processed/slots_<split>.jsonl``.
* :func:`normalize_slot_token` — observation / word normalization shared by
  the HMM and the BiLSTM: lower case; e-mails -> ``<EMAIL>``; tokens with
  digits -> ``<NUM:ord>`` / ``<NUM:inv>`` / ``<NUM:sn>`` (alphabetic prefix kept),
  ``<NUM6>`` (bare 6 digits) or ``<NUM>``; placeholders kept.
* :func:`bio_repair` — an ``I-x`` that does not continue an ``x`` span becomes ``B-x``.
* :class:`SlotTagger` — interface (``fit``, ``predict``, ``tag_text`` -> :class:`Entity`
  list with character offsets, ``save`` / ``load``); :func:`load_slot_tagger`.
"""

from __future__ import annotations

import importlib
import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np

from chatbot.nlu.regex_entities import Entity
from chatbot.utils.io import ensure_dir, read_json, read_jsonl, write_json

logger = logging.getLogger(__name__)

META_FILE = "meta.json"
TAGGER_CLASSES: dict[str, str] = {
    "hmm": "chatbot.nlu.slot_hmm:HMMSlotTagger",
    "bilstm": "chatbot.nlu.slot_rnn:BiLSTMSlotTagger",
    "bilstm_gpu": "chatbot.nlu.slot_rnn:BiLSTMSlotTagger",
}
_PLACEHOLDER_RE = re.compile(r"^(__[A-Z]+__|\{\{.*\}\}|\[[A-Z]+\])$")
_PREFIX_RE = re.compile(r"^#?([a-z]+)")
_EMAIL_LIKE_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.IGNORECASE)
NUM_PREFIXES = ("ord", "inv", "sn")


def load_slot_split(split: str, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """``data/processed/slots_<split>.jsonl`` rows (``tokens``, ``tags``, ``intent``, ``text``, ``spans``)."""
    from chatbot.config import get_path

    path = get_path("processed", cfg) / f"slots_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python scripts/prepare_data.py")
    return read_jsonl(path)


def normalize_slot_token(tok: str) -> str:
    """Lower-cased token with e-mail / number shape classes (see module docstring)."""
    if _PLACEHOLDER_RE.match(tok):
        return tok
    if _EMAIL_LIKE_RE.match(tok):
        return "<EMAIL>"
    if any(ch.isdigit() for ch in tok):
        low = tok.lower()
        m = _PREFIX_RE.match(low)
        if m and m.group(1) in NUM_PREFIXES:
            return f"<NUM:{m.group(1)}>"
        if low.lstrip("#").isdigit() and len(low.lstrip("#")) == 6:
            return "<NUM6>"
        return "<NUM>"
    return tok.lower()


def bio_repair(tags: Sequence[str]) -> list[str]:
    """Make a tag sequence legal: ``I-x`` after ``O`` or after another type becomes ``B-x``."""
    out: list[str] = []
    for tag in tags:
        if tag.startswith("I-"):
            prev = out[-1] if out else "O"
            if prev == "O" or prev[2:] != tag[2:]:
                tag = "B-" + tag[2:]
        out.append(tag)
    return out


def tags_to_entities(text: str, token_spans: Sequence[tuple[int, int]], tags: Sequence[str],
                     probs: Sequence[float] | None, source: str) -> list[Entity]:
    """BIO spans -> :class:`Entity` with character offsets (the original whitespace is kept).

    ``confidence`` = mean probability of the span's tokens (1.0 if ``probs`` is None).
    """
    from chatbot.nlu.slot_data import bio_spans

    out: list[Entity] = []
    for slot, i, j in bio_spans(list(range(len(tags))), list(tags)):   # type: ignore[arg-type]
        start, end = token_spans[i][0], token_spans[j - 1][1]
        conf = float(np.mean(probs[i:j])) if probs is not None else 1.0
        value = text[start:end]
        out.append(Entity(slot, value, value, start, end, source, round(conf, 4)))
    return out


class SlotTagger(ABC):
    """A BIO tagger over the slot tokenizer's tokens."""

    name: str = "tagger"
    family: ClassVar[str] = "base"

    def __init__(self, name: str | None = None, cfg: dict[str, Any] | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        if name is not None:
            self.name = name
        self.tags: list[str] = []
        self.train_info: dict[str, Any] = {}

    @abstractmethod
    def fit(self, train: Sequence[dict[str, Any]], val: Sequence[dict[str, Any]]) -> "SlotTagger":
        """Train on BIO rows; ``val`` only for model selection / early stopping."""

    @abstractmethod
    def predict(self, token_lists: Sequence[Sequence[str]]) -> list[tuple[list[str], list[float]]]:
        """Per sentence: (BIO tags after repair, probability of each chosen tag)."""

    def predict_tags(self, token_lists: Sequence[Sequence[str]]) -> list[list[str]]:
        return [tags for tags, _ in self.predict(token_lists)]

    def tag_text(self, text: str) -> list[Entity]:
        """Entities in ``text`` (character offsets into ``text``)."""
        from chatbot.nlu.slot_data import tokenize_with_spans

        toks = tokenize_with_spans(text)
        if not toks:
            return []
        tags, probs = self.predict([[t for t, _, _ in toks]])[0]
        return tags_to_entities(text, [(s, e) for _, s, e in toks], tags, probs, f"tagger:{self.name}")

    # --- persistence -----------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        directory = ensure_dir(directory)
        self._save(directory)
        write_json(directory / META_FILE, {"name": self.name, "family": self.family,
                                           "class": TAGGER_CLASSES.get(self.name, ""), "tags": self.tags,
                                           "train_info": self.train_info})
        return directory

    @classmethod
    def load(cls, directory: str | Path, cfg: dict[str, Any] | None = None) -> "SlotTagger":
        directory = Path(directory)
        meta = read_json(directory / META_FILE)
        tagger = cls(name=meta["name"], cfg=cfg)
        tagger.tags = list(meta["tags"])
        tagger.train_info = dict(meta.get("train_info", {}))
        tagger._load(directory)
        return tagger

    @abstractmethod
    def _save(self, directory: Path) -> None: ...

    @abstractmethod
    def _load(self, directory: Path) -> None: ...


def slot_models_dir(cfg: dict[str, Any] | None = None) -> Path:
    from chatbot.config import get_path

    return get_path("models", cfg) / "slots"


def create_slot_tagger(name: str, cfg: dict[str, Any] | None = None) -> SlotTagger:
    module, cls_name = TAGGER_CLASSES[name].split(":")
    return getattr(importlib.import_module(module), cls_name)(name=name, cfg=cfg)


def load_slot_tagger(name_or_dir: str | Path, cfg: dict[str, Any] | None = None) -> SlotTagger:
    """Load ``models/slots/<name>/`` (or an explicit directory)."""
    path = Path(name_or_dir)
    if not (path / META_FILE).exists():
        path = slot_models_dir(cfg) / str(name_or_dir)
    if not (path / META_FILE).exists():
        raise FileNotFoundError(f"Slot tagger {name_or_dir!r} not found in {path}: run python scripts/train_all.py --only slots")
    meta = read_json(path / META_FILE)
    module, cls_name = (meta.get("class") or TAGGER_CLASSES[meta["name"]]).split(":")
    return getattr(importlib.import_module(module), cls_name).load(path, cfg=cfg)
