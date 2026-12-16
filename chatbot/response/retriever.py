"""Retrieval-based response selection from the Bitext TRAIN responses.

Course topic: Text Similarity / Chatbots — retrieval-based response
generation: among the training (instruction, response) pairs of the predicted
intent, return the response whose INSTRUCTION is most similar to the user's
message (vector-space model: TF-IDF cosine). Spec §7.13 ``retriever.py``.

* :meth:`ResponseRetriever.fit` — TRAIN rows only (``data/processed/intent_train.csv``
  joined with the Bitext responses by their original instruction); duplicates
  and responses with unbalanced ``{{ }}`` dropped; one TF-IDF (word 1-2 grams, sublinear TF) over all instructions,
  plus the row indices of every intent (the per-intent cache).
* :meth:`ResponseRetriever.best_response` — cosine within the intent; ties ->
  the shortest response. Intents without Bitext responses (the synthetic and
  meta intents) return None: the dialogue manager answers them with templates.
* GPU profile: :meth:`attach_encoder` switches the similarity to the
  fine-tuned bi-encoder (embeddings of all TRAIN instructions pre-computed).

Saved to ``models/response_retriever.pkl`` by ``train_all.py --only response``.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

RETRIEVER_FILE = "response_retriever.pkl"
BIENCODER_CACHE = "response_biencoder.npy"


def load_bitext_pairs(cfg: dict[str, Any] | None = None, split: str = "train") -> Any:
    """(instruction, intent, category, template, response) rows of one split (``intent_<split>.csv``).

    Bitext rows only, joined with their responses by the original instruction
    (``template``); responses with unbalanced ``{{ }}`` dropped; duplicates
    (same text and response) dropped. ``split`` is "train", "val" or "test".
    """
    import pandas as pd

    from chatbot.config import get_path, load_config, resolve_path

    cfg = cfg if cfg is not None else load_config()
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split {split!r}")
    data = pd.read_csv(get_path("processed", cfg) / f"intent_{split}.csv")
    raw = resolve_path(cfg.get("dataset", {}).get("local_csv_fallback", "data/raw/bitext.csv"))
    if not raw.exists():
        raise FileNotFoundError(f"{raw} missing: run python scripts/prepare_data.py")
    bitext = pd.read_csv(raw).drop_duplicates("instruction")
    resp = bitext.set_index("instruction")["response"]
    rows = data[(data["source"] == "bitext") & data["template"].isin(resp.index)].copy()
    rows["response"] = [str(resp[t]) for t in rows["template"]]
    balanced = rows["response"].map(lambda r: r.count("{{") == r.count("}}"))
    if (~balanced).any():   # e.g. one Bitext response has an unclosed "{{": it could never be filled
        logger.info("Dropped %d %s responses with unbalanced placeholder braces", int((~balanced).sum()), split)
    rows = rows[balanced]
    return (rows[["text", "intent", "category", "template", "response"]]
            .drop_duplicates(["text", "response"]).reset_index(drop=True))


def load_training_pairs(cfg: dict[str, Any] | None = None) -> Any:
    """TRAIN (instruction, intent, response) rows: ``intent_train.csv`` Bitext rows joined with their responses."""
    return load_bitext_pairs(cfg, "train")[["text", "intent", "response"]]


class ResponseRetriever:
    """Per-intent nearest-instruction response lookup."""

    def __init__(self) -> None:
        self.instructions: list[str] = []
        self.responses: list[str] = []
        self.intents: list[str] = []
        self.by_intent: dict[str, np.ndarray] = {}
        self.vectorizer: Any = None
        self.matrix: Any = None
        self.encoder: Any = None
        self.embeddings: np.ndarray | None = None

    def fit(self, train_df: Any) -> "ResponseRetriever":
        """``train_df`` with ``text`` (instruction), ``intent`` and ``response`` columns (TRAIN rows only)."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.instructions = [str(t) for t in train_df["text"]]
        self.responses = [str(r) for r in train_df["response"]]
        self.intents = [str(i) for i in train_df["intent"]]
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.matrix = self.vectorizer.fit_transform(self.instructions)
        intents = np.asarray(self.intents)
        self.by_intent = {i: np.flatnonzero(intents == i) for i in sorted(set(self.intents))}
        logger.info("Response retriever: %d pairs, %d intents", len(self.instructions), len(self.by_intent))
        return self

    def attach_encoder(self, encoder: Any, cache_path: str | Path | None = None) -> "ResponseRetriever":
        """Use bi-encoder cosine instead of TF-IDF (GPU profile); instruction embeddings cached in ``cache_path``."""
        self.encoder = encoder
        if cache_path is not None and hasattr(encoder, "encode_cached"):
            self.embeddings = encoder.encode_cached(self.instructions, cache_path)
        else:
            self.embeddings = encoder.encode(self.instructions)
        return self

    def has_intent(self, intent: str) -> bool:
        return intent in self.by_intent

    def similarities(self, intent: str, user_text: str) -> tuple[np.ndarray, np.ndarray]:
        """(row indices of ``intent``, their similarity to ``user_text``)."""
        rows = self.by_intent.get(intent, np.zeros(0, dtype=int))
        if rows.size == 0:
            return rows, np.zeros(0)
        if self.encoder is not None and self.embeddings is not None:
            sims = self.embeddings[rows] @ self.encoder.encode([user_text])[0]
        else:
            q = self.vectorizer.transform([user_text])
            sims = np.asarray((self.matrix[rows] @ q.T).todense()).ravel()
        return rows, sims

    def best_response(self, intent: str, user_text: str) -> str | None:
        """The response of the most similar TRAIN instruction of ``intent`` (ties -> shortest); None if none."""
        rows, sims = self.similarities(intent, user_text)
        if rows.size == 0:
            return None
        top = sims.max()
        best = [int(r) for r, s in zip(rows, sims) if s >= top - 1e-9]
        return min((self.responses[r] for r in best), key=lambda t: (len(t), t))

    # --- persistence ----------------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: getattr(self, k) for k in ("instructions", "responses", "intents", "by_intent", "vectorizer", "matrix")}
        with path.open("wb") as fh:
            pickle.dump(state, fh)
        return path

    @classmethod
    def load(cls, path: str | Path | None = None, cfg: dict[str, Any] | None = None) -> "ResponseRetriever":
        if path is None:
            from chatbot.config import get_path

            path = get_path("models", cfg) / RETRIEVER_FILE
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run python scripts/train_all.py --only response")
        with path.open("rb") as fh:
            state = pickle.load(fh)
        r = cls()
        for k, v in state.items():
            setattr(r, k, v)
        return r

    def intents_covered(self) -> Sequence[str]:
        return sorted(self.by_intent)
