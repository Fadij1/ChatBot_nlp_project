"""Intent classifier on averaged word embeddings: TF-IDF-weighted mean of skip-gram vectors + LR.

Course topic: Word Embeddings / Sentence Embedding (composing word2vec vectors
into a sentence vector, TF-IDF weighting) + NLP with Machine Learning
(Logistic Regression).

Model ``w2v_lr`` (spec §7.5 M2): each utterance -> the TF-IDF-weighted mean of
the domain skip-gram vectors (``models/w2v_sg.model``, trained in P3) of its
tokens (``PreprocessedText.corrected``, punctuation dropped). OOV tokens are
skipped; an all-OOV utterance gets the zero vector. The vectors are
standardized and fed to a balanced Logistic Regression whose ``C`` is tuned on
the VAL split (macro-F1).

Averaging loses word order ("man bites dog" = "dog bites man"), which is the
course's motivation for the RNN and transformer models.
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chatbot.nlu.intent_base import IntentData, IntentModel
from chatbot.nlu.intent_classical import best_c, lr_c_grid, predefined_split_search
from chatbot.representation.sentence_vectors import fit_idf, sentence_matrix
from chatbot.representation.word2vec import load_domain_vectors, tokenize_for_w2v, tokens_from_preprocessed

logger = logging.getLogger(__name__)

MODEL_FILE = "model.pkl"


def w2v_tokens(pre: Any) -> list[str]:
    """Embedding tokens of a PreprocessedText (or a raw string, tokenized like the w2v corpus)."""
    return tokenize_for_w2v(pre) if isinstance(pre, str) else tokens_from_preprocessed(pre)


class W2VIntentModel(IntentModel):
    """``w2v_lr``: TF-IDF-weighted skip-gram sentence vectors + Logistic Regression."""

    family: ClassVar[str] = "word2vec"

    def __init__(self, name: str | None = "w2v_lr", cfg: dict[str, Any] | None = None, kv: Any = None) -> None:
        super().__init__(name, cfg)
        self.kv = kv
        self.kv_kind: str = self.cfg.get("intent", {}).get("w2v", {}).get("vectors", "sg")
        self.idf: dict[str, float] = {}
        self.pipeline: Any = None

    def _vectors(self) -> Any:
        if self.kv is None:
            self.kv = load_domain_vectors(self.cfg, self.kv_kind)
            if self.kv is None:
                raise FileNotFoundError("word2vec vectors missing: run python scripts/train_all.py --only w2v")
        return self.kv

    def features(self, pre: Sequence[Any]) -> np.ndarray:
        return sentence_matrix([w2v_tokens(p) for p in pre], self._vectors(), self.idf)

    def fit(self, train: IntentData, val: IntentData) -> "W2VIntentModel":
        t0 = time.perf_counter()
        self.idf = fit_idf(w2v_tokens(p) for p in train.pre)
        x_train, x_val = self.features(train.pre), self.features(val.pre)
        ccfg = self.cfg.get("intent", {}).get("classical", {})
        lr = LogisticRegression(max_iter=int(ccfg.get("max_iter", 3000)), class_weight=ccfg.get("class_weight", "balanced"),
                                random_state=int(self.cfg.get("seed", 42)))
        pipe = make_pipeline(StandardScaler(), lr)
        grid = lr_c_grid(ccfg.get("C_grid", [0.1, 0.5, 1, 2, 5]), prefix="logisticregression__")
        best, best_f1, results = predefined_split_search(pipe, grid, x_train, train.labels, x_val, val.labels,
                                                         n_jobs=int(ccfg.get("n_jobs", -1)))
        pipe.set_params(**best)
        pipe.fit(x_train, train.labels)
        self.pipeline = pipe
        self.labels = [str(c) for c in pipe.classes_]
        oov = float(np.mean(~x_train.any(axis=1)))
        self.train_info = {"best_params": best, "best_C": best_c(best), "val_macro_f1": round(best_f1, 5), "grid": results,
                           "vector_size": int(x_train.shape[1]), "all_oov_rate_train": round(oov, 5),
                           "fit_seconds": round(time.perf_counter() - t0, 2)}
        logger.info("[w2v_lr] best %s val macro-F1 %.4f", best, best_f1)
        return self

    def predict_proba(self, pre: Sequence[Any]) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("w2v_lr is not fitted")
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)))
        return np.asarray(self.pipeline.predict_proba(self.features(pre)), dtype=np.float64)

    def _save(self, directory: Path) -> None:
        with open(directory / MODEL_FILE, "wb") as fh:
            pickle.dump({"idf": self.idf, "pipeline": self.pipeline, "kv_kind": self.kv_kind}, fh)

    def _load(self, directory: Path) -> None:
        with open(directory / MODEL_FILE, "rb") as fh:
            obj = pickle.load(fh)
        self.idf, self.pipeline, self.kv_kind = obj["idf"], obj["pipeline"], obj.get("kv_kind", "sg")
