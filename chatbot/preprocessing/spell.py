"""Edit-distance spelling correction.

Course topic: Text Similarity — character-based similarity / edit distance
(``nltk.edit_distance``); the essay-scoring "number of spelling errors"
feature (``n_corrections``).

A token is corrected only when it is out of vocabulary, at least
``min_word_len`` letters long, purely alphabetic (no digits, no placeholders)
and not a proper noun. Candidates are vocabulary words with the same first
letter and a length within ``max_edit_distance``; the best one has the
smallest ``nltk.edit_distance`` (with transpositions, so "teh" -> "the" costs
1) and ties are broken by corpus frequency.

Speed (DECISIONS D-028): a vectorized letter-count lower bound (the bag
distance, which never exceeds the edit distance) discards most candidates
before ``nltk.edit_distance`` runs, and results are cached per word.

Vocabulary = training instructions + KB text + Brown words, lowercased
(:func:`default_corpus`).
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
from nltk import edit_distance

from chatbot.preprocessing.regex_cleaner import is_placeholder
from chatbot.utils.io import read_json, write_json

logger = logging.getLogger(__name__)

_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_LETTER_INDEX = {ch: i for i, ch in enumerate(_ALPHABET)}
_N_COLS = len(_ALPHABET) + 1  # last column: any other letter


def _letter_counts(word: str) -> np.ndarray:
    vec = np.zeros(_N_COLS, dtype=np.int16)
    for ch in word:
        vec[_LETTER_INDEX.get(ch, _N_COLS - 1)] += 1
    return vec


@dataclass
class _Bucket:
    """Vocabulary words that start with one letter."""

    words: list[str]
    lengths: np.ndarray   # [n]
    freqs: np.ndarray     # [n]
    counts: np.ndarray    # [n, 27] letter counts


def _match_case(src: str, word: str) -> str:
    if len(src) > 1 and src.isupper():
        return word.upper()
    if src[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


class SpellCorrector:
    """Vocabulary-based spelling corrector (fit / correct_token / correct)."""

    def __init__(self, max_edit_distance: int = 2, min_word_len: int = 4) -> None:
        self.max_edit_distance = int(max_edit_distance)
        self.min_word_len = int(min_word_len)
        self.vocab: Counter[str] = Counter()
        self._buckets: dict[str, _Bucket] = {}
        self._cache: dict[str, str] = {}

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "SpellCorrector":
        pre = cfg.get("preprocessing", {})
        return cls(pre.get("spell_max_edit_distance", 2), pre.get("spell_min_word_len", 4))

    # --- training ------------------------------------------------------------

    def fit(self, corpus_tokens: Iterable[Sequence[str]]) -> "SpellCorrector":
        """Count lowercase alphabetic tokens of the corpus (one token list per text)."""
        counts: Counter[str] = Counter()
        for tokens in corpus_tokens:
            counts.update(t.lower() for t in tokens if t.isalpha())
        self.vocab = counts
        self._build_index()
        logger.info("SpellCorrector vocabulary: %d words", len(self.vocab))
        return self

    def _build_index(self) -> None:
        by_letter: dict[str, list[str]] = {}
        for word in self.vocab:
            by_letter.setdefault(word[0], []).append(word)
        self._buckets = {}
        for letter, words in by_letter.items():
            words.sort()
            self._buckets[letter] = _Bucket(
                words=words,
                lengths=np.array([len(w) for w in words], dtype=np.int16),
                freqs=np.array([self.vocab[w] for w in words], dtype=np.int64),
                counts=np.stack([_letter_counts(w) for w in words]),
            )
        self._cache.clear()

    # --- correction ----------------------------------------------------------

    def __contains__(self, word: str) -> bool:
        return word.lower() in self.vocab

    def should_skip(self, tok: str, pos_tag: str | None = None, is_proper: bool = False) -> bool:
        """True when ``tok`` must not be corrected (see module docstring)."""
        return (
            not self.vocab
            or is_placeholder(tok)
            or len(tok) < self.min_word_len
            or not tok.isalpha()          # digits, hyphens, apostrophes, punctuation
            or tok.lower() in self.vocab
            or is_proper
            or pos_tag == "PROPN"
        )

    def candidates(self, word: str) -> list[tuple[str, int, int]]:
        """``(candidate, edit_distance, frequency)`` within the max distance, best first."""
        word = word.lower()
        bucket = self._buckets.get(word[0])
        if bucket is None:
            return []
        d = self.max_edit_distance
        length_ok = np.abs(bucket.lengths - len(word)) <= d
        diff = bucket.counts - _letter_counts(word)
        bag = np.maximum(np.clip(diff, 0, None).sum(axis=1), np.clip(-diff, 0, None).sum(axis=1))
        idx = np.nonzero(length_ok & (bag <= d))[0]
        found: list[tuple[str, int, int]] = []
        for i in idx:
            cand = bucket.words[i]
            dist = edit_distance(word, cand, transpositions=True)
            if dist <= d:
                found.append((cand, dist, int(bucket.freqs[i])))
        found.sort(key=lambda c: (c[1], -c[2], c[0]))
        return found

    def correct_token(self, tok: str, pos_tag: str | None = None, is_proper: bool = False) -> str:
        """The corrected token (case pattern kept), or ``tok`` unchanged."""
        if self.should_skip(tok, pos_tag, is_proper):
            return tok
        low = tok.lower()
        if low not in self._cache:
            cands = self.candidates(low)
            self._cache[low] = cands[0][0] if cands else low
        best = self._cache[low]
        return tok if best == low else _match_case(tok, best)

    def correct(
        self,
        tokens: Sequence[str],
        pos_tags: Sequence[str | None] | None = None,
        proper_mask: Sequence[bool] | None = None,
    ) -> tuple[list[str], int]:
        """Correct every token. Returns ``(tokens, n_corrections)``."""
        tags = list(pos_tags) if pos_tags is not None else [None] * len(tokens)
        proper = list(proper_mask) if proper_mask is not None else [False] * len(tokens)
        out: list[str] = []
        n = 0
        for tok, tag, prop in zip(tokens, tags, proper):
            fixed = self.correct_token(tok, tag, prop)
            n += fixed != tok
            out.append(fixed)
        return out, n

    # --- persistence ---------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write the vocabulary counts and settings as JSON."""
        return write_json(path, {
            "max_edit_distance": self.max_edit_distance,
            "min_word_len": self.min_word_len,
            "counts": dict(self.vocab.most_common()),
        }, indent=None)

    @classmethod
    def load(cls, path: str | Path) -> "SpellCorrector":
        data = read_json(path)
        sc = cls(data.get("max_edit_distance", 2), data.get("min_word_len", 4))
        sc.vocab = Counter({w: int(c) for w, c in data["counts"].items()})
        sc._build_index()
        return sc


def default_corpus(cfg: dict[str, Any]) -> Iterator[list[str]]:
    """Token lists for the vocabulary: train instructions, KB paragraphs, Brown.

    Uses ``data/processed/intent_train.csv`` (train split only, so val/test
    typos are not learned as words) and the regexp tokenizer. Brown
    contributes only its lowercase tokens (no proper names).
    """
    import pandas as pd
    from nltk.corpus import brown

    from chatbot.config import get_path
    from chatbot.preprocessing.tokenizer import regexp_tokens
    from chatbot.qa.kb_docs import load_kb

    train_csv = get_path("processed", cfg) / "intent_train.csv"
    if train_csv.exists():
        for text in pd.read_csv(train_csv, usecols=["text"])["text"].astype(str):
            yield regexp_tokens(text)
    else:
        logger.warning("%s missing: spell vocabulary built without training instructions", train_csv)
    for doc in load_kb(get_path("kb", cfg)).values():
        yield regexp_tokens(doc.title)
        for para in doc.paragraphs:
            yield regexp_tokens(para.text)
    # Only words written in lowercase: capitalized Brown tokens are mostly
    # names ("Burton"), which would otherwise "correct" typos like "buton".
    yield [w for w in brown.words() if w.islower()]
