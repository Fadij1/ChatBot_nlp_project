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
* Sub-word helpers shared by the BERT tagger and the joint model's slot head
  (spec §18.6): :func:`align_word_labels` (training labels on the first
  sub-word of each word, -100 elsewhere), :func:`first_subword_predictions`
  (inference: the first sub-word's prediction is the word's tag) and
  :func:`subword_char_spans` (word character offsets from the tokenizer's
  ``offset_mapping``).
* :func:`production_tagger_name` — the tagger the entity extractor uses:
  ``slots.production_tagger`` on the CPU profile; on the GPU profile
  ``slots.gpu_production_tagger`` (``auto`` = the trained BERT tagger or joint
  slot head with the better val entity-F1), falling back to the CPU tagger
  without CUDA or without a trained GPU tagger (rules R4 / R6).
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
    "bert": "chatbot.nlu.slot_transformer:BertSlotTagger",
    "joint": "chatbot.nlu.slot_transformer:JointSlotTagger",
}
TAGGER_ALIASES: dict[str, str] = {"transformer": "bert"}   # spec §7.6: production_tagger "transformer"
GPU_SLOT_TAGGERS: tuple[str, ...] = ("bert", "joint")
COMPARISON_TAGGERS: tuple[str, ...] = ("hmm", "bilstm", "bilstm_gpu", "bert", "joint")
IGNORE_INDEX = -100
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


# --- sub-word (WordPiece) helpers for the transformer taggers ----------------------------

def align_word_labels(word_ids: Sequence[int | None], word_labels: Sequence[int] | None) -> list[int]:
    """First sub-word of each word gets the word's label; other sub-words and special tokens get -100.

    ``word_ids`` is ``BatchEncoding.word_ids()`` of a tokenizer call with
    ``is_split_into_words=True``; words cut by truncation simply have no label.
    """
    out: list[int] = []
    prev: int | None = None
    for wid in word_ids:
        if wid is None or word_labels is None or wid == prev:
            out.append(IGNORE_INDEX)
        else:
            out.append(int(word_labels[wid]))
        prev = wid
    return out


def first_subword_predictions(word_ids: Sequence[int | None], probs: np.ndarray, n_words: int,
                              tags: Sequence[str]) -> tuple[list[str], list[float], list[int | None]]:
    """Word tags from sub-word probabilities ``[T, n_tags]`` (the first sub-word decides).

    Returns ``(tags after BIO repair, probability of each word's tag, position of
    each word's first sub-word)``. Words cut by truncation get ``O`` with
    probability 0.0 and position None.
    """
    out_tags = ["O"] * n_words
    out_probs = [0.0] * n_words
    first: list[int | None] = [None] * n_words
    prev: int | None = None
    for pos, wid in enumerate(word_ids):
        if wid is not None and wid != prev and wid < n_words:
            k = int(np.argmax(probs[pos]))
            out_tags[wid], out_probs[wid], first[wid] = tags[k], float(probs[pos][k]), pos
        prev = wid
    return bio_repair(out_tags), out_probs, first


def subword_char_spans(word_ids: Sequence[int | None], offsets: Sequence[Sequence[int]],
                       word_spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Character span of each word in the message, from the tokenizer's ``offset_mapping``.

    With ``is_split_into_words=True`` the offsets are relative to each word, so a
    word covers ``word_start + first_offset .. word_start + last_offset``. Words
    without sub-words (truncated) keep their ``word_spans`` entry.
    """
    spans = [list(s) for s in word_spans]
    seen: set[int] = set()
    for wid, (a, b) in zip(word_ids, offsets):
        if wid is None or wid >= len(spans):
            continue
        base = word_spans[wid][0]
        if wid not in seen:
            spans[wid] = [base + int(a), base + int(b)]
            seen.add(wid)
        else:
            spans[wid][1] = base + int(b)
    return [(int(s), int(e)) for s, e in spans]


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
    """Load ``models/slots/<name>/`` (or an explicit directory).

    ``transformer`` is an alias of ``bert``; ``joint`` is the slot head of the
    joint intent + slot model in ``models/intent/joint/``.
    """
    name_or_dir = TAGGER_ALIASES.get(str(name_or_dir), name_or_dir)
    path = Path(name_or_dir)
    if str(name_or_dir) == "joint" and not (path / META_FILE).exists() \
            and not (slot_models_dir(cfg) / "joint" / META_FILE).exists():
        from chatbot.nlu.slot_transformer import JointSlotTagger

        return JointSlotTagger.from_intent_model(cfg)
    if not (path / META_FILE).exists():
        path = slot_models_dir(cfg) / str(name_or_dir)
    if not (path / META_FILE).exists():
        raise FileNotFoundError(f"Slot tagger {name_or_dir!r} not found in {path}: run python scripts/train_all.py --only slots")
    meta = read_json(path / META_FILE)
    module, cls_name = (meta.get("class") or TAGGER_CLASSES[meta["name"]]).split(":")
    return getattr(importlib.import_module(module), cls_name).load(path, cfg=cfg)


# --- production tagger (CPU vs GPU profile) -----------------------------------------------

def trained_tagger_val_f1(cfg: dict[str, Any] | None, name: str) -> float | None:
    """Val entity-F1 recorded when ``name`` was trained, or None if it is not trained.

    ``joint`` reads ``models/intent/joint/meta.json`` (its ``val_slot_entity_f1``).
    """
    from chatbot.config import get_path

    name = TAGGER_ALIASES.get(name, name)
    if name == "joint":
        path, key = get_path("models", cfg) / "intent" / "joint" / META_FILE, "val_slot_entity_f1"
    else:
        path, key = slot_models_dir(cfg) / name / META_FILE, "val_entity_f1"
    if not path.exists():
        return None
    value = read_json(path).get("train_info", {}).get(key)
    return float(value) if value is not None else float("nan")


def choose_gpu_tagger(cfg: dict[str, Any] | None) -> str | None:
    """``bert`` or ``joint``: whichever trained GPU tagger has the better VAL entity-F1 (ties -> ``bert``)."""
    scores = {n: f for n in GPU_SLOT_TAGGERS if (f := trained_tagger_val_f1(cfg, n)) is not None and not np.isnan(f)}
    return max(scores, key=lambda n: (scores[n], -GPU_SLOT_TAGGERS.index(n))) if scores else None


def production_tagger_name(cfg: dict[str, Any] | None = None, profile: str | None = None) -> str:
    """The slot tagger the entity extractor should load (see module docstring)."""
    if cfg is None:
        from chatbot.config import load_config

        cfg = load_config()
    sc = cfg.get("slots", {})
    cpu_name = TAGGER_ALIASES.get(sc.get("production_tagger", "bilstm"), sc.get("production_tagger", "bilstm"))
    profile = profile or cfg.get("hardware", {}).get("profile", "cpu")
    if profile != "gpu":
        return cpu_name
    from chatbot import hw

    if not hw.cuda_available():
        logger.warning("GPU profile requested but CUDA is unavailable: using the %s slot tagger", cpu_name)
        return cpu_name
    wanted = sc.get("gpu_production_tagger", "auto")
    wanted = TAGGER_ALIASES.get(wanted, wanted)
    if wanted == "auto":
        name = choose_gpu_tagger(cfg)
    else:
        name = wanted if trained_tagger_val_f1(cfg, wanted) is not None else None
    if name is None:
        logger.warning("GPU slot tagger %s not trained (python scripts/train_all.py --profile gpu --only slots_bert): "
                       "using the %s slot tagger", wanted, cpu_name)
        return cpu_name
    return name
