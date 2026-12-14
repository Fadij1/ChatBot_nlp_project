"""Classical intent classifiers: TF-IDF + Logistic Regression / calibrated linear SVM, and Naive Bayes.

Course topic: NLP with Machine Learning — Bag of Words / TF-IDF features
(word 1–2 grams + character 2–5 grams, ``FeatureUnion``), Logistic Regression,
linear Support Vector Machine, Multinomial Naive Bayes, hyper-parameter tuning
with a held-out validation split (``GridSearchCV`` + ``PredefinedSplit``,
macro-F1), probability calibration.

Models (spec §7.5 M1); the input is ``PreprocessedText.text_for_classical``
(lemmas, stop words removed except the keep-words, entities masked):

* ``tfidf_lr``  — TF-IDF union + ``LogisticRegression(max_iter=3000, C)``,
  balanced class weights.
* ``tfidf_svm`` — TF-IDF union + ``CalibratedClassifierCV(LinearSVC(C), cv=3)``:
  the SVM gives margins, sigmoid calibration turns them into probabilities so
  the confidence threshold of the ensemble is meaningful. Balanced class weights.
* ``nb``        — word 1–2 gram counts + ``MultinomialNB(alpha)``; uniform class
  priors (``fit_prior=False``) play the role of balanced class weights.

Tuning: ``C`` in {0.1, 0.5, 1, 2, 5} / ``alpha`` in {0.1, 0.5, 1} is chosen on
the VAL split (one ``PredefinedSplit`` fold, macro-F1). The vectorizer is fitted
on TRAIN only, and the chosen model is refitted on TRAIN only (``refit=False``)
so the val split stays unseen for the ensemble thresholds (DECISIONS D-035).
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from chatbot.nlu.intent_base import IntentData, IntentModel
from chatbot.representation.bow import build_count_vectorizer, build_tfidf_union

logger = logging.getLogger(__name__)

MODEL_FILE = "model.pkl"
CLASSICAL_NAMES = ("tfidf_lr", "tfidf_svm", "nb")


def classical_text(pre: Any) -> str:
    """The classical-model input of one utterance (a PreprocessedText or a plain string)."""
    return pre if isinstance(pre, str) else pre.text_for_classical


def lr_uses_alpha() -> bool:
    """scikit-learn >= 1.10 replaces LogisticRegression's ``C`` by ``alpha = 1 / C`` (``C`` is deprecated)."""
    return "alpha" in LogisticRegression().get_params()


def lr_c_grid(c_grid: Sequence[float], prefix: str = "") -> dict[str, list[float]]:
    """Grid over the course's inverse regularization strength ``C``, in whichever parameter sklearn uses."""
    if lr_uses_alpha():
        return {f"{prefix}alpha": [1.0 / float(c) for c in c_grid]}
    return {f"{prefix}C": [float(c) for c in c_grid]}


def best_c(params: dict[str, Any]) -> float | None:
    """``C`` of a best-params dict: a ``...C`` key, or the LogisticRegression ``alpha`` converted back (1 / alpha)."""
    for key, value in params.items():
        if key.endswith("C"):
            return float(value)
    for key, value in params.items():
        if key.endswith("alpha") and not key.startswith("estimator"):
            return 1.0 / float(value)
    return None


def predefined_split_search(estimator: Any, grid: dict[str, list[Any]], x_train: Any, y_train: Sequence[str],
                            x_val: Any, y_val: Sequence[str], n_jobs: int = 1) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    """Grid search with the VAL split as the single validation fold, scored by macro-F1.

    Returns ``(best_params, best_val_macro_f1, all_results)``. Nothing is refitted.
    """
    if sp.issparse(x_train):
        x_all = sp.vstack([x_train, x_val]).tocsr()
    else:
        x_all = np.vstack([np.asarray(x_train), np.asarray(x_val)])
    y_all = list(y_train) + list(y_val)
    fold = np.r_[np.full(len(y_train), -1), np.zeros(len(y_val), dtype=int)]
    gs = GridSearchCV(estimator, grid, scoring="f1_macro", cv=PredefinedSplit(fold), refit=False, n_jobs=n_jobs)
    gs.fit(x_all, y_all)
    results = [{"params": p, "val_macro_f1": round(float(s), 5)}
               for p, s in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"])]
    return dict(gs.best_params_), float(gs.best_score_), results


class ClassicalIntentModel(IntentModel):
    """``tfidf_lr`` | ``tfidf_svm`` | ``nb`` (see the module docstring)."""

    family: ClassVar[str] = "classical"

    def __init__(self, name: str | None = "tfidf_lr", cfg: dict[str, Any] | None = None) -> None:
        super().__init__(name, cfg)
        if self.name not in CLASSICAL_NAMES:
            raise ValueError(f"ClassicalIntentModel name must be one of {CLASSICAL_NAMES}, got {self.name!r}")
        ic = self.cfg.get("intent", {})
        self.ccfg: dict[str, Any] = ic.get("classical", {})
        self.vectorizer: Any = None
        self.estimator: Any = None

    # --- building blocks ---------------------------------------------------------
    def _vectorizer(self) -> Any:
        if self.name == "nb":
            tc = self.cfg.get("intent", {}).get("tfidf", {})
            return build_count_vectorizer(ngram_range=tuple(tc.get("word_ngram_range", (1, 2))), min_df=tc.get("min_df", 1))
        return build_tfidf_union(cfg=self.cfg)

    def _estimator_and_grid(self) -> tuple[Any, dict[str, list[Any]]]:
        seed = int(self.cfg.get("seed", 42))
        c_grid = [float(c) for c in self.ccfg.get("C_grid", [0.1, 0.5, 1, 2, 5])]
        class_weight = self.ccfg.get("class_weight", "balanced")
        if self.name == "tfidf_lr":
            est = LogisticRegression(max_iter=int(self.ccfg.get("max_iter", 3000)), class_weight=class_weight, random_state=seed)
            return est, lr_c_grid(c_grid)
        if self.name == "tfidf_svm":
            svm = LinearSVC(class_weight=class_weight, random_state=seed, max_iter=int(self.ccfg.get("svm_max_iter", 5000)))
            est = CalibratedClassifierCV(svm, cv=int(self.ccfg.get("svm_calibration_cv", 3)), method="sigmoid")
            return est, {"estimator__C": c_grid}
        est = MultinomialNB(fit_prior=bool(self.ccfg.get("nb_fit_prior", False)))
        return est, {"alpha": [float(a) for a in self.ccfg.get("alpha_grid", [0.1, 0.5, 1.0])]}

    # --- API ---------------------------------------------------------------------
    def fit(self, train: IntentData, val: IntentData) -> "ClassicalIntentModel":
        t0 = time.perf_counter()
        self.vectorizer = self._vectorizer()
        x_train = self.vectorizer.fit_transform([classical_text(p) for p in train.pre])
        x_val = self.vectorizer.transform([classical_text(p) for p in val.pre])
        est, grid = self._estimator_and_grid()
        best, best_f1, results = predefined_split_search(est, grid, x_train, train.labels, x_val, val.labels,
                                                         n_jobs=int(self.ccfg.get("n_jobs", -1)))
        est.set_params(**best)
        est.fit(x_train, train.labels)
        self.estimator = est
        self.labels = [str(c) for c in est.classes_]
        self.train_info = {"best_params": best, "best_C": None if self.name == "nb" else best_c(best), "val_macro_f1": round(best_f1, 5), "grid": results,
                           "n_features": int(x_train.shape[1]), "fit_seconds": round(time.perf_counter() - t0, 2)}
        logger.info("[%s] best %s val macro-F1 %.4f (%d features)", self.name, best, best_f1, x_train.shape[1])
        return self

    def transform(self, pre: Sequence[Any]) -> Any:
        return self.vectorizer.transform([classical_text(p) for p in pre])

    def predict_proba(self, pre: Sequence[Any]) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError(f"{self.name} is not fitted")
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)))
        return np.asarray(self.estimator.predict_proba(self.transform(pre)), dtype=np.float64)

    def _save(self, directory: Path) -> None:
        with open(directory / MODEL_FILE, "wb") as fh:
            pickle.dump({"vectorizer": self.vectorizer, "estimator": self.estimator}, fh)

    def _load(self, directory: Path) -> None:
        with open(directory / MODEL_FILE, "rb") as fh:
            obj = pickle.load(fh)
        self.vectorizer, self.estimator = obj["vectorizer"], obj["estimator"]
