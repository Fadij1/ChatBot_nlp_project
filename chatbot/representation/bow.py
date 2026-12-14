"""Bag-of-words representations: one-hot, counts, TF-IDF (word and character n-grams).

Course topic: Text Representations — one-hot encoding, bag of words
(occurrence / count vectors), TF-IDF, n-gram representation and the
character-based representation (character n-grams).

TF-IDF as defined in the course::

    TF(t, d)  = (number of times t appears in d) / (total number of terms in d)
    IDF(t)    = log10(N / df(t))      N = number of documents,
                                      df(t) = number of documents containing t
    TF-IDF    = TF(t, d) * IDF(t)

Course example: a 100-word document contains "cat" 5 times, so TF = 5/100 =
0.05; there are 10 million documents and "cat" appears in 1,000 of them, so
IDF = log10(10^7 / 10^3) = 4 and TF-IDF = 0.05 * 4 = 0.20
(:func:`tf_idf_manual`).

scikit-learn's ``TfidfVectorizer`` uses a smoothed natural-log variant,
``idf = ln((1 + N) / (1 + df)) + 1`` and, with ``sublinear_tf``, ``tf = 1 +
ln(count)``; every row is then L2-normalized. The ranking idea is the same:
frequent-in-the-document, rare-in-the-collection terms weigh most.

Character n-grams (``analyzer="char_wb"``, n = 2..5, inside word boundaries)
make the representation robust to typos: "refnud" still shares "re", "ref",
"nd" ... with "refund". :func:`build_tfidf_union` concatenates the word and
character TF-IDF spaces with a ``FeatureUnion``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# Tokens are \w-runs of length >= 1, so "i", "my" (kept stop words) and the
# placeholders "__ORDER__" ... survive. sklearn's default needs 2+ characters.
TOKEN_PATTERN = r"(?u)\b\w+\b"


@dataclass
class OneHot:
    """One-hot encoding of a label list (LabelEncoder -> OneHotEncoder)."""

    matrix: np.ndarray            # [n, n_classes], one 1.0 per row
    classes: list[str]
    label_encoder: LabelEncoder
    encoder: OneHotEncoder

    def encode(self, labels: Sequence[str]) -> np.ndarray:
        ids = self.label_encoder.transform(list(labels)).reshape(-1, 1)
        return self.encoder.transform(ids)

    def decode(self, rows: np.ndarray) -> list[str]:
        """Labels of one-hot (or probability) rows, by arg-max."""
        return [self.classes[i] for i in np.asarray(rows).argmax(axis=1)]


def one_hot_encode(labels: Sequence[str]) -> OneHot:
    """One-hot vectors for ``labels``: each class gets its own dimension.

    ``LabelEncoder`` maps labels to ids 0..K-1 (sorted), ``OneHotEncoder``
    turns id k into the k-th unit vector. Used for RNN targets and as the
    didactic baseline representation (every word / label is orthogonal to
    every other one, so one-hot vectors carry no similarity).
    """
    le = LabelEncoder().fit(list(labels))
    ohe = OneHotEncoder(sparse_output=False, dtype=np.float32, handle_unknown="ignore")
    ids = le.transform(list(labels)).reshape(-1, 1)
    matrix = ohe.fit_transform(ids)
    return OneHot(matrix=matrix, classes=[str(c) for c in le.classes_], label_encoder=le, encoder=ohe)


def tf_idf_manual(term_count: int, doc_length: int, n_docs: int, docs_with_term: int) -> tuple[float, float, float]:
    """TF, IDF and TF-IDF with the course formulas (log base 10, no smoothing).

    >>> tf_idf_manual(5, 100, 10_000_000, 1_000)
    (0.05, 4.0, 0.2)
    """
    if doc_length <= 0:
        raise ValueError("doc_length must be > 0")
    if not 0 < docs_with_term <= n_docs:
        raise ValueError("need 0 < docs_with_term <= n_docs")
    tf = term_count / doc_length
    idf = math.log10(n_docs / docs_with_term)
    return tf, idf, round(tf * idf, 12)


def _tfidf_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if cfg is None:
        from chatbot.config import load_config

        cfg = load_config()
    return cfg.get("intent", {}).get("tfidf", {})


def build_count_vectorizer(ngram_range: tuple[int, int] = (1, 1), binary: bool = False, **kwargs: Any) -> CountVectorizer:
    """Bag-of-words counts (``binary=True`` gives the occurrence / one-hot-per-document vector)."""
    kwargs.setdefault("token_pattern", TOKEN_PATTERN)
    return CountVectorizer(ngram_range=tuple(ngram_range), binary=binary, **kwargs)


def build_tfidf_word(ngram_range: tuple[int, int] | None = None, cfg: dict[str, Any] | None = None, **kwargs: Any) -> TfidfVectorizer:
    """Word n-gram TF-IDF (default: ``intent.tfidf.word_ngram_range``, (1, 2))."""
    tc = _tfidf_cfg(cfg)
    kwargs.setdefault("min_df", tc.get("min_df", 1))
    kwargs.setdefault("sublinear_tf", tc.get("sublinear_tf", True))
    kwargs.setdefault("token_pattern", TOKEN_PATTERN)
    rng = ngram_range if ngram_range is not None else tuple(tc.get("word_ngram_range", (1, 2)))
    return TfidfVectorizer(analyzer="word", ngram_range=tuple(rng), **kwargs)


def build_tfidf_char(ngram_range: tuple[int, int] | None = None, analyzer: str = "char_wb",
                     cfg: dict[str, Any] | None = None, **kwargs: Any) -> TfidfVectorizer:
    """Character n-gram TF-IDF (default: ``intent.tfidf.char_ngram_range``, (2, 5), ``char_wb``)."""
    tc = _tfidf_cfg(cfg)
    kwargs.setdefault("min_df", tc.get("min_df", 1))
    kwargs.setdefault("sublinear_tf", tc.get("sublinear_tf", True))
    rng = ngram_range if ngram_range is not None else tuple(tc.get("char_ngram_range", (2, 5)))
    return TfidfVectorizer(analyzer=analyzer, ngram_range=tuple(rng), **kwargs)


def build_tfidf_union(cfg: dict[str, Any] | None = None, **kwargs: Any) -> FeatureUnion:
    """Word (1-2 gram) + character (2-5 gram) TF-IDF side by side (``FeatureUnion``)."""
    return FeatureUnion([
        ("word", build_tfidf_word(cfg=cfg, **kwargs)),
        ("char", build_tfidf_char(cfg=cfg, **kwargs)),
    ])


def top_terms(vectorizer: TfidfVectorizer | CountVectorizer, row: Any, k: int = 10) -> list[tuple[str, float]]:
    """The ``k`` highest-weighted features of one transformed row (for reports and debugging)."""
    dense = np.asarray(row.todense()).ravel() if hasattr(row, "todense") else np.asarray(row).ravel()
    names = vectorizer.get_feature_names_out()
    order = np.argsort(-dense)[:k]
    return [(str(names[i]), float(dense[i])) for i in order if dense[i] > 0]
