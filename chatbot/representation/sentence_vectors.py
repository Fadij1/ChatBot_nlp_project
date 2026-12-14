"""Sentence vectors: averaged word vectors, TF-IDF-weighted average, SBERT.

Course topic: Sentence Embedding — composing word embeddings into a sentence
vector (averaging, like the CBOW input layer), TF-IDF weighting, and
transformer sentence embeddings (SBERT: "embeddings based on transformer
models like BERT").

* :func:`mean_vector` — the average of the word vectors of the in-vocabulary
  tokens. A strong, cheap baseline (it replaces Sent2Vec, DECISIONS D-004).
* :func:`tfidf_weighted_vector` — the same average with each token weighted by
  its IDF (repeated tokens count again, so the weight is tf x idf): rare,
  informative words ("refund", "invoice") dominate frequent ones ("i", "the").
* :class:`SBERTEncoder` — ``sentence-transformers/all-MiniLM-L6-v2`` (384-d),
  loaded lazily, on CUDA when available (rule R4), L2-normalized output. If the
  model cannot be loaded, ``available`` is False and callers fall back to the
  word2vec vectors (rule R6).

Course limitation: averaging ignores word order, so "man bites dog" and "dog
bites man" get the same vector. That is why the project also uses the BiGRU
(reads the sequence) and SBERT (self-attention with positional encodings).

Out-of-vocabulary tokens are skipped; a sentence with no known token gets the
zero vector.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def _kv(model: Any) -> Any:
    """Accept a gensim Word2Vec, KeyedVectors or DenseEmbeddings."""
    return getattr(model, "wv", model)


def mean_vector(tokens: Sequence[str], kv: Any) -> np.ndarray:
    """Average word vector of the in-vocabulary tokens (zero vector if none)."""
    kv = _kv(kv)
    vecs = [kv[t] for t in tokens if t in kv]
    if not vecs:
        return np.zeros(kv.vector_size, dtype=np.float32)
    return np.mean(np.asarray(vecs, dtype=np.float32), axis=0)


def fit_idf(token_lists: Iterable[Sequence[str]]) -> dict[str, float]:
    """Smoothed IDF per token, ``ln((1 + N) / (1 + df)) + 1`` (the TfidfVectorizer formula)."""
    df: Counter[str] = Counter()
    n = 0
    for toks in token_lists:
        n += 1
        df.update(set(toks))
    return {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}


def idf_from_vectorizer(vectorizer: Any) -> dict[str, float]:
    """IDF dictionary of a fitted sklearn ``TfidfVectorizer`` (word analyzer)."""
    return dict(zip(vectorizer.get_feature_names_out().tolist(), vectorizer.idf_.astype(float).tolist()))


def tfidf_weighted_vector(tokens: Sequence[str], kv: Any, idf: Mapping[str, float],
                          default_idf: float | None = None) -> np.ndarray:
    """IDF-weighted average of the word vectors (each occurrence adds its IDF, so weight = tf x idf).

    Tokens missing from ``idf`` get ``default_idf`` (default: the largest IDF,
    i.e. they are treated as rare). OOV tokens are skipped; all OOV -> zeros.
    """
    kv = _kv(kv)
    if default_idf is None:
        default_idf = max(idf.values()) if idf else 1.0
    total = np.zeros(kv.vector_size, dtype=np.float32)
    weight = 0.0
    for t in tokens:
        if t in kv:
            w = float(idf.get(t, default_idf))
            total += w * np.asarray(kv[t], dtype=np.float32)
            weight += w
    return total / weight if weight > 0 else total


def sentence_matrix(token_lists: Sequence[Sequence[str]], kv: Any, idf: Mapping[str, float] | None = None) -> np.ndarray:
    """Stack sentence vectors (TF-IDF-weighted if ``idf`` is given, else plain mean)."""
    kv = _kv(kv)
    if not token_lists:
        return np.zeros((0, kv.vector_size), dtype=np.float32)
    default_idf = max(idf.values()) if idf else None
    rows = [tfidf_weighted_vector(t, kv, idf, default_idf) if idf is not None else mean_vector(t, kv) for t in token_lists]
    return np.vstack(rows).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity; 0.0 when either vector is zero."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class SBERTEncoder:
    """Lazy Sentence-BERT encoder with a CPU/GPU-safe fallback flag.

    The model is loaded on the first :meth:`encode` call (or :meth:`load`).
    ``available`` is None before loading, then True/False. ``encode`` raises
    RuntimeError when the model is unavailable, so callers check
    ``encoder.available`` (after ``encoder.load()``) and fall back.
    """

    def __init__(self, model_name: str | None = None, cfg: dict[str, Any] | None = None,
                 device: str | None = None, batch_size: int | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self.model_name = model_name or cfg.get("resources", {}).get("sbert_model", "sentence-transformers/all-MiniLM-L6-v2")
        self.batch_size = int(batch_size or cfg.get("representation", {}).get("sbert_batch_size", 64))
        self._device = device
        self._model: Any = None
        self.available: bool | None = None
        self.error: str | None = None

    @property
    def device(self) -> str:
        if self._device is None:
            from chatbot.hw import get_device

            self._device = str(get_device(self.cfg))
        return self._device

    def load(self) -> bool:
        """Load the model once; returns ``available``."""
        if self.available is not None:
            return self.available
        try:
            from sentence_transformers import SentenceTransformer

            try:   # offline first: the model was pre-downloaded by download_resources.py
                model = SentenceTransformer(self.model_name, device=self.device, local_files_only=True)
            except Exception:  # noqa: BLE001 - not cached: try the Hub
                model = SentenceTransformer(self.model_name, device=self.device)
            if self.device.startswith("cuda") and self.cfg.get("hardware", {}).get("inference_half_precision", False):
                model = model.half()
            model.eval()
            self._model = model
            self.available = True
            logger.info("SBERT %s loaded on %s", self.model_name, self.device)
        except Exception as exc:  # noqa: BLE001 - any failure -> fallback (R6)
            self.available = False
            self.error = f"{type(exc).__name__}: {exc}"
            logger.warning("SBERT %s unavailable (%s); callers fall back to word2vec vectors", self.model_name, self.error)
        return self.available

    @property
    def dim(self) -> int | None:
        if not self.load():
            return None
        getter = getattr(self._model, "get_sentence_embedding_dimension", None)
        return int(getter()) if getter else None

    def encode(self, texts: Sequence[str] | str, batch_size: int | None = None) -> np.ndarray:
        """L2-normalized float32 embeddings, shape [n, dim] (a single string -> [1, dim])."""
        if isinstance(texts, str):
            texts = [texts]
        if not self.load():
            raise RuntimeError(f"SBERT model {self.model_name} is not available: {self.error}")
        if len(texts) == 0:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        emb = self._model.encode(list(texts), batch_size=batch_size or self.batch_size, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False)
        emb = np.asarray(emb, dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)   # re-normalize after fp16 rounding
        return emb / np.maximum(norms, 1e-12)

    def encode_cached(self, texts: Sequence[str], cache_path: str | Path) -> np.ndarray:
        """``encode`` with an ``.npy`` cache, invalidated when the texts or the model change."""
        cache_path = Path(cache_path)
        meta_path = cache_path.with_suffix(".json")
        digest = hashlib.sha256(json.dumps([self.model_name, list(texts)]).encode("utf-8")).hexdigest()
        if cache_path.exists() and meta_path.exists():
            try:
                if json.loads(meta_path.read_text(encoding="utf-8")).get("sha256") == digest:
                    return np.load(cache_path)
            except (OSError, ValueError):
                logger.warning("Unreadable SBERT cache %s; re-encoding", cache_path)
        emb = self.encode(texts)
        from chatbot.utils.io import ensure_dir, write_json

        ensure_dir(cache_path.parent)
        np.save(cache_path, emb)
        write_json(meta_path, {"model": self.model_name, "n": len(texts), "dim": int(emb.shape[1]), "sha256": digest})
        return emb

    def unload(self) -> None:
        """Release the model (and its VRAM)."""
        if self._model is not None:
            from chatbot.hw import free_gpu

            self._model = None
            free_gpu()
        self.available = None
