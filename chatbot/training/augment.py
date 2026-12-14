"""On-the-fly training augmentation: typo noise, casing noise, slot re-filling.

Course topic: Text Pre-Processing — noisy text and spelling variation (also:
NLP with Deep Learning — data augmentation against over-fitting). Spec §18.3.

Rules:
- TRAIN split only. The dataset wrappers refuse any other split, so val/test
  never change (no leakage).
- Augmentation uses its own random stream (seed offset ``AUGMENT_STREAM_OFFSET``
  plus the epoch), separate from the noisy test-set generator, and draws a
  fresh sample every epoch (``set_epoch``).
- Special tokens (``[ORDER]``, ``__EMAIL__``, ``{{Order Number}}``), words
  containing digits and words shorter than 4 letters are never changed.
- Slot data: only ``O`` tokens get typo noise. Entity values are re-sampled
  from ``slot_values.json`` every epoch (dynamic re-filling), so the tagger
  learns slot contexts rather than memorising values.
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from torch.utils.data import Dataset

from chatbot.utils.io import read_json

logger = logging.getLogger(__name__)

AUGMENT_STREAM_OFFSET = 7_919  # keeps the train-time stream apart from the noisy-test stream
MIN_NOISY_WORD_LEN = 4

_KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")


def _build_keyboard_neighbours() -> dict[str, str]:
    """Horizontal and vertical QWERTY neighbours of each lower-case letter."""
    pos = {ch: (r, c) for r, row in enumerate(_KEYBOARD_ROWS) for c, ch in enumerate(row)}
    neighbours: dict[str, str] = {}
    for ch, (r, c) in pos.items():
        near = [
            other for other, (r2, c2) in pos.items()
            if other != ch and abs(r2 - r) <= 1 and abs(c2 - c) <= 1
        ]
        neighbours[ch] = "".join(sorted(near))
    return neighbours


KEYBOARD_NEIGHBOURS: dict[str, str] = _build_keyboard_neighbours()

# Tokens that must never be changed: model special tokens, masks, placeholders.
PROTECTED_RE = re.compile(r"^(\[[A-Z_]+\]|__[A-Z_]+__|\{\{.*\}\}|<[^>]+>)$")
_EDGE_PUNCT_RE = re.compile(r"^([\"'(.,!?;:]*)(.*?)([\"').,!?;:]*)$")
_TOKEN_SPLIT_RE = re.compile(r"(\s+)")


# --- character-level noise ---------------------------------------------------------

def swap_adjacent(word: str, rng: random.Random) -> str:
    i = rng.randrange(len(word) - 1)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def delete_char(word: str, rng: random.Random) -> str:
    i = rng.randrange(len(word))
    return word[:i] + word[i + 1:]


def duplicate_char(word: str, rng: random.Random) -> str:
    i = rng.randrange(len(word))
    return word[:i + 1] + word[i] + word[i + 1:]


def keyboard_replace(word: str, rng: random.Random) -> str:
    candidates = [i for i, ch in enumerate(word) if ch.lower() in KEYBOARD_NEIGHBOURS]
    if not candidates:
        return word
    i = rng.choice(candidates)
    repl = rng.choice(KEYBOARD_NEIGHBOURS[word[i].lower()])
    if word[i].isupper():
        repl = repl.upper()
    return word[:i] + repl + word[i + 1:]


NOISE_OPS: tuple[Callable[[str, random.Random], str], ...] = (
    swap_adjacent, delete_char, duplicate_char, keyboard_replace,
)


def noise_word(word: str, rng: random.Random) -> str:
    """Apply one random character edit (swap / delete / duplicate / neighbour key)."""
    return rng.choice(NOISE_OPS)(word, rng)


def is_noisable(token: str) -> bool:
    """True for a plain alphabetic word of >= 4 letters (after edge punctuation)."""
    if PROTECTED_RE.match(token):
        return False
    core = _EDGE_PUNCT_RE.match(token).group(2)  # type: ignore[union-attr]
    return len(core) >= MIN_NOISY_WORD_LEN and core.isalpha()


def _noise_token(token: str, rng: random.Random) -> str:
    lead, core, trail = _EDGE_PUNCT_RE.match(token).groups()  # type: ignore[union-attr]
    return lead + noise_word(core, rng) + trail


def noise_token(token: str, rng: random.Random) -> str:
    """One character edit on the word part of ``token`` (edge punctuation kept)."""
    return _noise_token(token, rng)


def typo_noise(text: str, p_word: float = 0.1, rng: random.Random | None = None) -> str:
    """Give each eligible word (alphabetic, >= 4 letters) a typo with probability ``p_word``."""
    rng = rng or random.Random()
    parts = _TOKEN_SPLIT_RE.split(text)
    for i, part in enumerate(parts):
        if part and not part.isspace() and is_noisable(part) and rng.random() < p_word:
            parts[i] = _noise_token(part, rng)
    return "".join(parts)


def _map_unprotected(text: str, fn: Callable[[str], str]) -> str:
    parts = _TOKEN_SPLIT_RE.split(text)
    return "".join(p if (not p or p.isspace() or PROTECTED_RE.match(p)) else fn(p) for p in parts)


def casing_noise(
    text: str, rng: random.Random | None = None, p_lower: float = 0.3, p_title: float = 0.05
) -> str:
    """All lower-case (``p_lower``) or Title Case (``p_title``); special tokens untouched."""
    rng = rng or random.Random()
    r = rng.random()
    if r < p_lower:
        return _map_unprotected(text, str.lower)
    if r < p_lower + p_title:
        return _map_unprotected(text, lambda t: t[:1].upper() + t[1:].lower())
    return text


def force_one_typo(text: str, rng: random.Random) -> str:
    """Give exactly one randomly chosen eligible word a typo (no-op if none is eligible)."""
    parts = _TOKEN_SPLIT_RE.split(text)
    eligible = [i for i, p in enumerate(parts) if p and not p.isspace() and is_noisable(p)]
    if eligible:
        i = rng.choice(eligible)
        parts[i] = _noise_token(parts[i], rng)
    return "".join(parts)


def augment_text(text: str, rng: random.Random, p_word: float = 0.1) -> str:
    """Typo noise (at least one typo when a word is eligible), then casing noise."""
    noisy = typo_noise(text, p_word, rng)
    if noisy == text:
        noisy = force_one_typo(text, rng)
    return casing_noise(noisy, rng)


# --- split guard and epoch streams ---------------------------------------------------

def assert_train_split(split: str) -> None:
    """Augmentation is only allowed on the training split (spec §18.3, §18.12)."""
    if split != "train":
        raise ValueError(f"Augmentation is only allowed on the train split, got {split!r}")


def epoch_rng(seed: int, epoch: int) -> random.Random:
    """Independent random stream for one epoch of augmentation."""
    return random.Random(seed * 1_000_003 + AUGMENT_STREAM_OFFSET + epoch)


class AugmentedTextDataset(Dataset):
    """Text-classification examples where ~``augment_prob`` of them get noise each epoch.

    ``encode(text, label)`` turns a (possibly augmented) example into model
    inputs, e.g. a tokenizer call. Call :meth:`set_epoch` before each epoch
    (``train_amp`` does this) to draw a new sample.
    """

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[Any],
        encode: Callable[[str, Any], Any],
        split: str,
        augment_prob: float = 0.3,
        p_word: float = 0.1,
        seed: int = 42,
    ) -> None:
        assert_train_split(split)
        if len(texts) != len(labels):
            raise ValueError("texts and labels differ in length")
        self.texts, self.labels = list(texts), list(labels)
        self.encode = encode
        self.augment_prob, self.p_word, self.seed = augment_prob, p_word, seed
        self._current: list[str] = list(self.texts)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = epoch_rng(self.seed, epoch)
        self._current = [
            augment_text(t, rng, self.p_word) if rng.random() < self.augment_prob else t
            for t in self.texts
        ]

    def text(self, idx: int) -> str:
        return self._current[idx]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Any:
        return self.encode(self._current[idx], self.labels[idx])


# --- slot data: dynamic re-filling ---------------------------------------------------

@dataclass
class SlotExample:
    """A BIO-tagged utterance."""

    tokens: list[str]
    tags: list[str]


def default_value_tokenizer(value: str) -> list[str]:
    """Tokenize an inserted slot value exactly like the BIO data (``nlu.slot_data``)."""
    from chatbot.nlu.slot_data import slot_tokens

    return slot_tokens(value)


def load_slot_values(path: str | Path | None = None) -> dict[str, list[str]]:
    """Read ``data/synthetic/slot_values.json`` (slot -> list of values)."""
    if path is None:
        from chatbot.config import get_path

        path = get_path("synthetic") / "slot_values.json"
    data = read_json(path)
    return {k: [str(v) for v in vals] for k, vals in data.items() if isinstance(vals, list) and vals}


def refill_slots(
    tokens: Sequence[str],
    tags: Sequence[str],
    slot_values: Mapping[str, Sequence[str]],
    rng: random.Random,
    p_word: float = 0.1,
    tokenize: Callable[[str], list[str]] = default_value_tokenizer,
) -> SlotExample:
    """Replace each entity span with a new value; give ``O`` tokens typo noise.

    Spans whose slot has no value pool keep their original tokens. Tags of the
    new value are ``B-slot`` then ``I-slot`` for every further token.
    """
    if len(tokens) != len(tags):
        raise ValueError("tokens and tags differ in length")
    out_tokens: list[str] = []
    out_tags: list[str] = []
    i = 0
    while i < len(tokens):
        tag = tags[i]
        if tag == "O" or "-" not in tag:
            tok = tokens[i]
            if p_word > 0 and is_noisable(tok) and rng.random() < p_word:
                tok = _noise_token(tok, rng)
            out_tokens.append(tok)
            out_tags.append("O")
            i += 1
            continue
        slot = tag.split("-", 1)[1]
        j = i + 1
        while j < len(tokens) and tags[j] == f"I-{slot}":
            j += 1
        pool = slot_values.get(slot)
        value_tokens = tokenize(rng.choice(list(pool))) if pool else []
        if not value_tokens:
            value_tokens = list(tokens[i:j])
        out_tokens.extend(value_tokens)
        out_tags.extend([f"B-{slot}"] + [f"I-{slot}"] * (len(value_tokens) - 1))
        i = j
    return SlotExample(out_tokens, out_tags)


class SlotRefillDataset(Dataset):
    """BIO examples re-filled with fresh slot values (and O-token typos) every epoch.

    ``encode(tokens, tags)`` turns an example into model inputs (e.g. a
    tokenizer call with ``is_split_into_words=True`` + label alignment).
    """

    def __init__(
        self,
        examples: Sequence[SlotExample | Mapping[str, Any]],
        slot_values: Mapping[str, Sequence[str]],
        encode: Callable[[list[str], list[str]], Any],
        split: str,
        p_word: float = 0.1,
        seed: int = 42,
        tokenize: Callable[[str], list[str]] = default_value_tokenizer,
    ) -> None:
        assert_train_split(split)
        self.examples = [
            ex if isinstance(ex, SlotExample) else SlotExample(list(ex["tokens"]), list(ex["tags"]))
            for ex in examples
        ]
        self.slot_values = slot_values
        self.encode = encode
        self.p_word, self.seed, self.tokenize = p_word, seed, tokenize
        self._current: list[SlotExample] = list(self.examples)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = epoch_rng(self.seed, epoch)
        self._current = [
            refill_slots(ex.tokens, ex.tags, self.slot_values, rng, self.p_word, self.tokenize)
            for ex in self.examples
        ]

    def example(self, idx: int) -> SlotExample:
        return self._current[idx]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Any:
        ex = self._current[idx]
        return self.encode(ex.tokens, ex.tags)
