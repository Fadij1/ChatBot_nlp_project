"""Soft-voting intent ensemble with out-of-scope (OOS) detection and threshold tuning.

Course topic: NLP with Machine Learning — ensembles (soft voting over the
probability outputs of different classifiers), confidence thresholds, model
selection on a validation split; Text Similarity (cosine between sentence
vectors) for out-of-scope detection.

Spec §7.5 M5:

* ``P = sum_m w_m * P_m`` over the members named in ``intent.ensemble_members``
  (members that fail to load are skipped with a WARNING, rule R6). Weights are
  uniform, or tuned on VAL on a simplex grid (``intent.ensemble.tune_weights``).
* Out-of-scope rule::

      is_oos = (max(P) < oos_confidence_threshold
                AND max cosine(input, in-scope TRAIN utterance) < oos_similarity_threshold)
               OR argmax(P) == "out_of_scope"

  The similarity uses SBERT embeddings (``models/sbert_train_emb.npy``) and
  falls back to word TF-IDF vectors when SBERT is unavailable. TRAIN utterances
  labelled ``out_of_scope`` are left out of the index: an OOS input that looks
  like a training OOS example must not count as "in scope" (DECISIONS D-035).
* Both thresholds are tuned on VAL (which contains the synthetic out_of_scope
  examples) to maximize macro-F1 with OOS as its own class; the chosen values
  go to ``reports/thresholds.json`` (config values are the defaults).
* Output: :class:`IntentPrediction` (intent, confidence, top-3, is_oos,
  per-member scores).

GPU profile (spec §18.5, "ensemble_gpu"): the same class named
``ensemble_gpu``, with the members and start weights of
``intent.gpu_ensemble_members`` (RoBERTa/DeBERTa + tfidf_svm + bigru_gpu,
0.6 / 0.2 / 0.2). The members are temperature-calibrated, the weights are
grid-searched on VAL (step 0.1; ties go to the weights closest to the start
weights) and the OOS thresholds are re-tuned on the new probabilities
(``reports/thresholds_gpu.json``).

:func:`load_intent_classifier` returns the production classifier:
``intent.gpu_production_model`` on the GPU profile when CUDA is present and
the model is trained, otherwise ``intent.production_model`` (CPU fallback).
A single model is wrapped as a one-member ensemble so callers always get
:class:`IntentPrediction` objects.

GPU ensemble: with ``intent.gpu_oos_similarity: biencoder`` the out-of-scope similarity test
uses the fine-tuned MPNet bi-encoder of P-G3 (spec §18.5) instead of MiniLM SBERT; the
thresholds are tuned with it (``train_all.py --only ensemble_gpu``).
"""

from __future__ import annotations

import itertools
import logging
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

from chatbot import hw
from chatbot.nlu.intent_base import IntentData, IntentModel, align_proba, load_intent_model
from chatbot.nlu.intent_classical import classical_text
from chatbot.utils.io import read_json, write_json

logger = logging.getLogger(__name__)

OOS_LABEL = "out_of_scope"
ENSEMBLE_FILE = "ensemble.json"
SIM_FILE = "similarity.pkl"
THRESHOLDS_REPORT = "thresholds.json"
THRESHOLDS_REPORT_GPU = "thresholds_gpu.json"
GPU_ENSEMBLE = "ensemble_gpu"
TOP_K = 3


@dataclass
class IntentPrediction:
    """The intent decision for one utterance."""

    intent: str
    confidence: float
    top_k: list[tuple[str, float]]
    is_oos: bool
    model_scores: dict[str, tuple[str, float]] = field(default_factory=dict)
    max_similarity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OOSThresholds:
    confidence: float = 0.45
    similarity: float = 0.35


def oos_decision(proba: np.ndarray, labels: Sequence[str], max_sim: np.ndarray | None,
                 thr: OOSThresholds) -> np.ndarray:
    """Boolean OOS flag per row (see the module docstring)."""
    conf = proba.max(axis=1)
    pred = np.asarray(labels)[proba.argmax(axis=1)]
    low_sim = np.ones(len(conf), dtype=bool) if max_sim is None else (max_sim < thr.similarity)
    return ((conf < thr.confidence) & low_sim) | (pred == OOS_LABEL)


def final_labels(proba: np.ndarray, labels: Sequence[str], max_sim: np.ndarray | None, thr: OOSThresholds) -> list[str]:
    """Argmax labels with OOS rows replaced by ``out_of_scope``."""
    pred = np.asarray(labels, dtype=object)[proba.argmax(axis=1)]
    pred[oos_decision(proba, labels, max_sim, thr)] = OOS_LABEL
    return [str(p) for p in pred]


def tune_thresholds(proba: np.ndarray, labels: Sequence[str], max_sim: np.ndarray | None, gold: Sequence[str],
                    conf_grid: Sequence[float], sim_grid: Sequence[float], default: OOSThresholds) -> tuple[OOSThresholds, dict[str, Any]]:
    """Grid search of both thresholds on VAL: max macro-F1, then OOS recall, then closeness to the defaults."""
    gold_arr = np.asarray(gold)
    is_oos_gold = gold_arr == OOS_LABEL
    best_key: tuple[float, float, float] | None = None
    best = default
    sims = sim_grid if max_sim is not None else [default.similarity]
    for c, s in itertools.product(conf_grid, sims):
        thr = OOSThresholds(float(c), float(s))
        pred = np.asarray(final_labels(proba, labels, max_sim, thr))
        f1 = float(f1_score(gold_arr, pred, average="macro"))
        rec = float((pred[is_oos_gold] == OOS_LABEL).mean()) if is_oos_gold.any() else 0.0
        key = (round(f1, 6), round(rec, 6), -abs(c - default.confidence) - abs(s - default.similarity))
        if best_key is None or key > best_key:
            best_key, best = key, thr
    assert best_key is not None
    return best, {"val_macro_f1": best_key[0], "val_oos_recall": best_key[1]}


class SimilarityIndex:
    """Max cosine between inputs and the in-scope TRAIN utterances (SBERT, TF-IDF fallback)."""

    def __init__(self) -> None:
        self.tfidf: TfidfVectorizer | None = None
        self.tfidf_train: Any = None
        self.sbert_train: np.ndarray | None = None      # sentence embeddings of the in-scope TRAIN utterances
        self.encoder: str = "sbert"                     # which model made them: "sbert" (MiniLM) or "biencoder"
        self.in_scope_idx: np.ndarray | None = None

    def fit(self, train: IntentData, sbert_train: np.ndarray | None) -> "SimilarityIndex":
        keep = np.array([y != OOS_LABEL for y in train.labels])
        self.in_scope_idx = np.flatnonzero(keep)
        texts = [classical_text(p) for p in train.pre]
        self.tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), sublinear_tf=True)
        self.tfidf_train = self.tfidf.fit_transform([t for t, k in zip(texts, keep) if k])
        if sbert_train is not None and len(sbert_train) == len(train):
            self.sbert_train = np.asarray(sbert_train, dtype=np.float32)[keep]
        return self

    @property
    def kind(self) -> str:
        return self.encoder if self.sbert_train is not None else "tfidf"

    def max_sim_sbert(self, emb: np.ndarray, chunk: int = 1024) -> np.ndarray:
        assert self.sbert_train is not None
        out = np.empty(len(emb), dtype=np.float32)
        for s in range(0, len(emb), chunk):
            out[s:s + chunk] = (emb[s:s + chunk] @ self.sbert_train.T).max(axis=1)
        return out

    def max_sim_tfidf(self, pre: Sequence[Any], chunk: int = 1024) -> np.ndarray:
        assert self.tfidf is not None
        x = self.tfidf.transform([classical_text(p) for p in pre])
        out = np.empty(x.shape[0], dtype=np.float32)
        for s in range(0, x.shape[0], chunk):
            out[s:s + chunk] = (x[s:s + chunk] @ self.tfidf_train.T).max(axis=1).toarray().ravel()
        return out

    def state(self) -> dict[str, Any]:
        return {"tfidf": self.tfidf, "tfidf_train": self.tfidf_train, "in_scope_idx": self.in_scope_idx}


class EnsembleIntentModel(IntentModel):
    """Soft-voting ensemble of saved intent models + OOS detection."""

    family: ClassVar[str] = "ensemble"

    def __init__(self, name: str | None = "ensemble", cfg: dict[str, Any] | None = None,
                 members: dict[str, IntentModel] | None = None, member_names: Sequence[str] | None = None,
                 weights: dict[str, float] | None = None) -> None:
        super().__init__(name, cfg)
        ic = self.cfg.get("intent", {})
        default_members: Any = ic.get("gpu_ensemble_members", {}) if self.name == GPU_ENSEMBLE else ic.get("ensemble_members", [])
        self.member_names: list[str] = list(member_names or (members.keys() if members else default_members))
        self.members: dict[str, IntentModel] = dict(members or {})
        if weights is None and isinstance(default_members, dict) and not member_names and not members:
            weights = {n: float(w) for n, w in default_members.items()}
        self.initial_weights: dict[str, float] = dict(weights or {})   # start point of the weight search
        self.weights: dict[str, float] = dict(weights or {})
        self.thresholds = OOSThresholds(float(ic.get("oos_confidence_threshold", 0.45)),
                                        float(ic.get("oos_similarity_threshold", 0.35)))
        self.tfidf_thresholds = OOSThresholds(self.thresholds.confidence, self.thresholds.similarity)
        self.sim = SimilarityIndex()
        self.sim_kind_tuned = "tfidf"
        self.missing: list[str] = []

    # --- members -----------------------------------------------------------------
    def load_members(self, models_dir: Path | None = None) -> "EnsembleIntentModel":
        """Load every configured member that is not loaded yet; skip (and record) the failures."""
        for name in self.member_names:
            if name in self.members:
                continue
            try:
                self.members[name] = load_intent_model(models_dir / name if models_dir else name, cfg=self.cfg)
            except Exception as exc:  # noqa: BLE001 - a missing member must not break the bot (R6)
                logger.warning("Ensemble member %s unavailable (%s); skipped", name, exc)
                if name not in self.missing:
                    self.missing.append(name)
        if not self.members:
            raise RuntimeError(f"No ensemble member could be loaded from {self.member_names}: "
                               "run python scripts/train_all.py --only intent")
        self.labels = sorted(set().union(*(m.labels for m in self.members.values())))
        return self

    def _weight(self, name: str) -> float:
        return float(self.weights.get(name, 1.0))

    def _sbert_member(self) -> Any:
        from chatbot.nlu.intent_transformer import SBERTIntentModel

        for m in self.members.values():
            if isinstance(m, SBERTIntentModel):
                return m
        return None

    def _wants_biencoder(self) -> bool:
        """The GPU ensemble's OOS similarity uses the fine-tuned bi-encoder (spec §18.5) when configured."""
        return self.name == GPU_ENSEMBLE and self.cfg.get("intent", {}).get("gpu_oos_similarity", "sbert") == "biencoder"

    def _biencoder(self) -> Any:
        """The fine-tuned bi-encoder (loaded once) or None (MiniLM / TF-IDF similarity instead)."""
        if not hasattr(self, "_bi"):
            from chatbot.qa.biencoder import gpu_biencoder

            self._bi = gpu_biencoder(self.cfg, "intent.gpu_oos_similarity") if self._wants_biencoder() else None
        return self._bi

    def _embeddings(self, pre: Sequence[Any]) -> np.ndarray | None:
        """SBERT embeddings (shared by the sbert_lr member and the similarity test), or None."""
        member = self._sbert_member()
        need = member is not None or (self.sim.sbert_train is not None and self.sim.encoder == "sbert")
        if not need:
            return None
        try:
            if member is not None:
                return hw.with_cpu_fallback(member.embed, pre)
            from chatbot.representation.sentence_vectors import SBERTEncoder

            if not hasattr(self, "_encoder"):
                self._encoder = SBERTEncoder(cfg=self.cfg)
            return hw.with_cpu_fallback(self._encoder.encode,
                                        [p if isinstance(p, str) else p.text_for_neural for p in pre])
        except Exception as exc:  # noqa: BLE001
            logger.warning("SBERT embeddings unavailable (%s); TF-IDF similarity / other members only", exc)
            return None

    def member_probas(self, pre: Sequence[Any], emb: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Each loaded member's probabilities, columns aligned to ``self.labels``."""
        from chatbot.nlu.intent_transformer import SBERTIntentModel

        out: dict[str, np.ndarray] = {}
        for name, m in self.members.items():
            try:
                if isinstance(m, SBERTIntentModel):
                    if emb is None:
                        continue
                    p = m.proba_from_embeddings(emb)
                else:
                    p = hw.with_cpu_fallback(m.predict_proba, pre)
                out[name] = align_proba(p, m.labels, self.labels)
            except Exception as exc:  # noqa: BLE001 - skip a failing member at inference (R6)
                logger.warning("Ensemble member %s failed (%s); skipped for this input", name, exc)
        if not out:
            raise RuntimeError("every ensemble member failed")
        return out

    def combine(self, probas: dict[str, np.ndarray], weights: dict[str, float] | None = None) -> np.ndarray:
        weights = weights if weights is not None else {n: self._weight(n) for n in probas}
        total = sum(weights.get(n, 0.0) for n in probas)
        if total <= 0:
            weights, total = {n: 1.0 for n in probas}, float(len(probas))
        mixed = sum(weights.get(n, 0.0) * p for n, p in probas.items()) / total
        return np.asarray(mixed, dtype=np.float64)

    def max_similarity(self, pre: Sequence[Any], emb: np.ndarray | None) -> tuple[np.ndarray | None, str]:
        if self.sim.sbert_train is not None and self.sim.encoder == "biencoder":
            bi = self._biencoder()
            if bi is not None:
                from chatbot.nlu.intent_transformer import neural_text

                try:
                    emb_q = hw.with_cpu_fallback(bi.encode, [neural_text(p) for p in pre])
                    return self.sim.max_sim_sbert(emb_q), "biencoder"
                except Exception as exc:  # noqa: BLE001 - R6: TF-IDF similarity instead
                    logger.warning("Bi-encoder similarity failed (%s); TF-IDF similarity", exc)
        elif self.sim.sbert_train is not None and emb is not None:
            return self.sim.max_sim_sbert(emb), "sbert"
        if self.sim.tfidf is not None:
            return self.sim.max_sim_tfidf(pre), "tfidf"
        return None, "none"

    def _thresholds_for(self, kind: str) -> OOSThresholds:
        return self.thresholds if kind == self.sim_kind_tuned else self.tfidf_thresholds

    # --- training ----------------------------------------------------------------
    def fit(self, train: IntentData, val: IntentData) -> "EnsembleIntentModel":
        """Members must already be trained (``models/intent/<name>/``); this tunes weights and thresholds."""
        ic = self.cfg.get("intent", {})
        ecfg = ic.get("ensemble", {})
        self.load_members()
        sbert_train = None
        if self._sbert_member() is not None or ecfg.get("similarity", "sbert") == "sbert":
            sbert_train = self._train_embeddings(train)
        bi_train = self._biencoder_train_embeddings(train)
        if bi_train is not None:
            self.sim.fit(train, bi_train)
            self.sim.encoder = "biencoder"
        else:
            self.sim.fit(train, sbert_train)

        emb = self._embeddings(val.pre)
        probas = self.member_probas(val.pre, emb)
        member_f1 = {n: round(float(f1_score(val.labels, np.asarray(self.labels)[p.argmax(1)], average="macro")), 5)
                     for n, p in probas.items()}
        if ecfg.get("tune_weights", True) and len(probas) > 1:
            self.weights, weight_f1 = self._tune_weights(probas, val.labels, float(ecfg.get("weight_step", 0.1)))
        else:
            self.weights = {n: float(self.initial_weights.get(n, 1.0)) for n in probas}
            weight_f1 = float(f1_score(val.labels, np.asarray(self.labels)[self.combine(probas).argmax(1)], average="macro"))
        proba = self.combine(probas)

        conf_grid = np.round(np.arange(*ecfg.get("confidence_grid", [0.0, 0.951, 0.05])), 3)
        sim_grid = np.round(np.arange(*ecfg.get("similarity_grid", [0.0, 0.951, 0.05])), 3)
        default = OOSThresholds(float(ic.get("oos_confidence_threshold", 0.45)), float(ic.get("oos_similarity_threshold", 0.35)))
        sims, kind = self.max_similarity(val.pre, emb)
        self.thresholds, tuned = tune_thresholds(proba, self.labels, sims, val.labels, conf_grid, sim_grid, default)
        self.sim_kind_tuned = kind
        tf_sims = self.sim.max_sim_tfidf(val.pre)
        self.tfidf_thresholds, tuned_tfidf = tune_thresholds(proba, self.labels, tf_sims, val.labels, conf_grid, sim_grid, default)
        self.train_info = {"members": list(probas), "missing_members": self.missing, "weights": self.weights,
                           "initial_weights": self.initial_weights,
                           "member_val_macro_f1": member_f1, "val_macro_f1_argmax": round(weight_f1, 5),
                           "similarity_kind": kind, "thresholds": asdict(self.thresholds), **tuned,
                           "tfidf_fallback": {"thresholds": asdict(self.tfidf_thresholds), **tuned_tfidf}}
        logger.info("[ensemble] weights %s, thresholds %s (%s similarity), val macro-F1 %.4f",
                    self.weights, self.thresholds, kind, tuned["val_macro_f1"])
        return self

    def _biencoder_train_embeddings(self, train: IntentData) -> np.ndarray | None:
        """Fine-tuned bi-encoder embeddings of the TRAIN utterances (cached), or None when not used / unavailable."""
        bi = self._biencoder()
        if bi is None:
            return None
        from chatbot.nlu.intent_transformer import neural_text

        try:
            return bi.encode_cached([neural_text(p) for p in train.pre], biencoder_train_cache(self.cfg))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Bi-encoder train embeddings unavailable (%s); MiniLM SBERT similarity", exc)
            return None

    def _train_embeddings(self, train: IntentData) -> np.ndarray | None:
        from chatbot.nlu.intent_transformer import neural_text, sbert_train_cache
        from chatbot.representation.sentence_vectors import SBERTEncoder

        member = self._sbert_member()
        enc = member.encoder if member is not None else SBERTEncoder(cfg=self.cfg)
        try:
            if not enc.load():
                return None
            return enc.encode_cached([neural_text(p) for p in train.pre], sbert_train_cache(self.cfg))
        except Exception as exc:  # noqa: BLE001
            logger.warning("SBERT train embeddings unavailable (%s); TF-IDF similarity", exc)
            return None

    def _tune_weights(self, probas: dict[str, np.ndarray], gold: Sequence[str], step: float) -> tuple[dict[str, float], float]:
        names = list(probas)
        n_steps = int(round(1.0 / step))
        labels = np.asarray(self.labels)
        best_w: dict[str, float] = {n: 1.0 / len(names) for n in names}
        best_key: tuple[float, float] | None = None
        for combo in itertools.product(range(n_steps + 1), repeat=len(names)):
            if sum(combo) != n_steps:
                continue
            w = {n: c / n_steps for n, c in zip(names, combo)}
            f1 = float(f1_score(gold, labels[self.combine(probas, w).argmax(1)], average="macro"))
            if self.initial_weights:   # ties -> the weights closest to the configured start weights
                total = sum(self.initial_weights.get(n, 0.0) for n in names) or 1.0
                tie = -sum(abs(w[n] - self.initial_weights.get(n, 0.0) / total) for n in names)
            else:                      # ties -> the most even weights
                tie = -float(np.std(list(w.values())))
            key = (round(f1, 6), tie)
            if best_key is None or key > best_key:
                best_key, best_w = key, w
        assert best_key is not None
        return best_w, best_key[0]

    # --- inference ---------------------------------------------------------------
    def predict_proba(self, pre: Sequence[Any]) -> np.ndarray:
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)))
        return self.combine(self.member_probas(pre, self._embeddings(pre)))

    def predict(self, pre: Sequence[Any]) -> list[str]:
        """Final labels including the OOS rule."""
        return [p.intent for p in self.predict_intents(pre)]

    def predict_intents(self, pre: Sequence[Any]) -> list[IntentPrediction]:
        if len(pre) == 0:
            return []
        emb = self._embeddings(pre)
        probas = self.member_probas(pre, emb)
        proba = self.combine(probas)
        sims, kind = self.max_similarity(pre, emb)
        oos = oos_decision(proba, self.labels, sims, self._thresholds_for(kind))
        out = []
        for i in range(len(pre)):
            order = np.argsort(-proba[i])[:TOP_K]
            top = [(self.labels[j], round(float(proba[i, j]), 4)) for j in order]
            scores = {n: (self.labels[int(p[i].argmax())], round(float(p[i].max()), 4)) for n, p in probas.items()}
            out.append(IntentPrediction(OOS_LABEL if oos[i] else top[0][0], top[0][1], top, bool(oos[i]), scores,
                                        None if sims is None else round(float(sims[i]), 4)))
        return out

    def predict_one(self, pre: Any) -> IntentPrediction:
        return self.predict_intents([pre])[0]

    # --- persistence -------------------------------------------------------------
    def save_thresholds_report(self, path: Path | None = None) -> Path:
        from chatbot.config import get_path

        default = THRESHOLDS_REPORT_GPU if self.name == GPU_ENSEMBLE else THRESHOLDS_REPORT
        path = path or get_path("reports", self.cfg) / default
        return write_json(path, {"oos_confidence_threshold": self.thresholds.confidence,
                                 "oos_similarity_threshold": self.thresholds.similarity,
                                 "similarity_kind": self.sim_kind_tuned,
                                 "tfidf_fallback": asdict(self.tfidf_thresholds),
                                 "weights": self.weights, "members": list(self.members),
                                 "val": {k: self.train_info.get(k) for k in ("val_macro_f1", "val_oos_recall")}})

    def _save(self, directory: Path) -> None:
        write_json(directory / ENSEMBLE_FILE, {"member_names": self.member_names, "weights": self.weights,
                                               "initial_weights": self.initial_weights,
                                               "thresholds": asdict(self.thresholds),
                                               "tfidf_thresholds": asdict(self.tfidf_thresholds),
                                               "similarity_kind": self.sim_kind_tuned})
        with open(directory / SIM_FILE, "wb") as fh:
            pickle.dump(self.sim.state(), fh)

    def _load(self, directory: Path) -> None:
        obj = read_json(directory / ENSEMBLE_FILE)
        self.member_names, self.weights = list(obj["member_names"]), dict(obj["weights"])
        self.initial_weights = dict(obj.get("initial_weights", {}))
        self.thresholds = OOSThresholds(**obj["thresholds"])
        self.tfidf_thresholds = OOSThresholds(**obj.get("tfidf_thresholds", obj["thresholds"]))
        self.sim_kind_tuned = obj.get("similarity_kind", "tfidf")
        with open(directory / SIM_FILE, "rb") as fh:
            state = pickle.load(fh)
        self.sim.tfidf, self.sim.tfidf_train, self.sim.in_scope_idx = state["tfidf"], state["tfidf_train"], state["in_scope_idx"]
        if self.sim_kind_tuned == "biencoder":
            path = biencoder_train_cache(self.cfg)
            if path.exists() and self.sim.in_scope_idx is not None and self._biencoder() is not None:
                emb = np.load(path)
                if len(emb) > int(self.sim.in_scope_idx.max()):
                    self.sim.sbert_train = emb[self.sim.in_scope_idx].astype(np.float32)
                    self.sim.encoder = "biencoder"
            if self.sim.sbert_train is None:
                logger.warning("Bi-encoder OOS similarity unavailable (%s or the model missing); TF-IDF similarity", path)
        if self.sim_kind_tuned == "sbert":
            from chatbot.nlu.intent_transformer import sbert_train_cache

            path = sbert_train_cache(self.cfg)
            if path.exists() and self.sim.in_scope_idx is not None:
                emb = np.load(path)
                if len(emb) > int(self.sim.in_scope_idx.max()):
                    self.sim.sbert_train = emb[self.sim.in_scope_idx].astype(np.float32)
            if self.sim.sbert_train is None:
                logger.warning("%s missing; OOS similarity falls back to TF-IDF", path)
        saved_labels = list(self.labels)
        self.load_members()
        if saved_labels and saved_labels != self.labels:
            self.labels = saved_labels


BIENCODER_TRAIN_EMB = "biencoder_train_emb.npy"


def biencoder_train_cache(cfg: dict[str, Any]) -> Path:
    """Cache of the fine-tuned bi-encoder embeddings of the TRAIN intent utterances (OOS similarity)."""
    from chatbot.config import get_path

    return get_path("models", cfg) / BIENCODER_TRAIN_EMB


def _wrap_single(name: str, base: EnsembleIntentModel, cfg: dict[str, Any]) -> EnsembleIntentModel:
    """``name`` as a one-member ensemble that reuses ``base``'s tuned OOS thresholds and similarity index."""
    single = EnsembleIntentModel(name=base.name, cfg=cfg, member_names=[name])
    single.thresholds, single.tfidf_thresholds = base.thresholds, base.tfidf_thresholds
    single.sim, single.sim_kind_tuned = base.sim, base.sim_kind_tuned
    single.load_members()
    return single


def _load_gpu_classifier(cfg: dict[str, Any]) -> EnsembleIntentModel | None:
    """``intent.gpu_production_model`` (default ``ensemble_gpu``), or None when it cannot be used."""
    from chatbot import hw

    name = cfg.get("intent", {}).get("gpu_production_model", GPU_ENSEMBLE)
    if not hw.cuda_available():
        logger.warning("GPU profile requested but CUDA is unavailable: using the CPU intent classifier")
        return None
    try:
        model = load_intent_model(GPU_ENSEMBLE, cfg=cfg)
        assert isinstance(model, EnsembleIntentModel)
    except FileNotFoundError:
        logger.warning("%s not trained (python scripts/train_all.py --profile gpu --only ensemble_gpu): "
                       "using the CPU intent classifier", GPU_ENSEMBLE)
        return None
    except Exception as exc:  # noqa: BLE001 - fall back to the CPU profile (R6)
        logger.warning("Loading %s failed (%s): using the CPU intent classifier", GPU_ENSEMBLE, exc)
        return None
    return model if name == GPU_ENSEMBLE else _wrap_single(name, model, cfg)


def load_intent_classifier(cfg: dict[str, Any] | None = None, profile: str | None = None) -> EnsembleIntentModel:
    """The production intent classifier as an :class:`EnsembleIntentModel`.

    ``profile`` (default ``hardware.profile``) ``"gpu"`` loads
    ``intent.gpu_production_model`` from ``models/intent/ensemble_gpu/``; it
    falls back to the CPU classifier without CUDA or without the trained GPU
    models. CPU: ``intent.production_model`` — ``"ensemble"`` loads
    ``models/intent/ensemble/``; any single model name is wrapped as a
    one-member ensemble that keeps the tuned OOS thresholds.
    """
    from chatbot.config import load_config

    cfg = cfg if cfg is not None else load_config()
    profile = profile or cfg.get("hardware", {}).get("profile", "cpu")
    if profile == "gpu":
        gpu = _load_gpu_classifier(cfg)
        if gpu is not None:
            return gpu
    name = cfg.get("intent", {}).get("production_model", "ensemble")
    try:
        model = load_intent_model("ensemble", cfg=cfg)
        assert isinstance(model, EnsembleIntentModel)
    except FileNotFoundError:
        logger.warning("No tuned ensemble found; using config thresholds")
        model = EnsembleIntentModel(cfg=cfg)
        model.load_members()
        return model
    if name != "ensemble":
        return _wrap_single(name, model, cfg)
    return model
