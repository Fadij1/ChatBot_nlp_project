"""E2 — intent classification evaluation.

Course topic: Evaluation of classifiers — accuracy, precision / recall / F1
(macro and weighted averages), confusion matrix; robustness on a noisy
(typo) test set; inference speed; calibration (expected calibration error).

* :func:`evaluate_model` — metrics of one model on one split, with the
  average inference time per utterance (pre-processing excluded: every model
  receives the same cached ``PreprocessedText`` objects).
* :func:`oos_precision_recall` — precision / recall of the ``out_of_scope`` class.
* :func:`confusion_dataframe`, :func:`top_confused_pairs` — error analysis.
* :func:`upsert_report` — keeps one row per model in ``reports/intent_models.csv``.
* :func:`proba_ece` — ECE (15 bins) of a probability matrix against gold labels.
* :func:`intent_errors_frame` — ``reports/intent_errors.csv`` (spec §18.5):
  every misclassified test example (text, gold, predicted, confidence,
  top-3), then the 20 most confused pairs (``kind`` column tells them apart).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

OOS_LABEL = "out_of_scope"

REPORT_COLUMNS = ["model", "family", "val_macro_f1",
                  "clean_accuracy", "clean_macro_f1", "clean_weighted_f1",
                  "noisy_accuracy", "noisy_macro_f1", "noisy_weighted_f1",
                  "oos_precision", "oos_recall", "train_time_sec", "infer_ms_per_utt", "device",
                  # GPU profile (P-G1): mean ± std over the seeds, calibration
                  "n_seeds", "clean_macro_f1_mean", "clean_macro_f1_std", "noisy_macro_f1_mean", "noisy_macro_f1_std",
                  "ece_test"]


def classification_metrics(gold: Sequence[str], pred: Sequence[str]) -> dict[str, float]:
    return {"accuracy": round(float(accuracy_score(gold, pred)), 5),
            "macro_f1": round(float(f1_score(gold, pred, average="macro", zero_division=0)), 5),
            "weighted_f1": round(float(f1_score(gold, pred, average="weighted", zero_division=0)), 5)}


def oos_precision_recall(gold: Sequence[str], pred: Sequence[str], oos_label: str = OOS_LABEL) -> tuple[float, float]:
    g, p = np.asarray(gold) == oos_label, np.asarray(pred) == oos_label
    tp = int((g & p).sum())
    precision = tp / int(p.sum()) if p.any() else 0.0
    recall = tp / int(g.sum()) if g.any() else 0.0
    return round(precision, 5), round(recall, 5)


def evaluate_model(model: Any, pre: Sequence[Any], gold: Sequence[str]) -> dict[str, Any]:
    """Predict ``pre`` with ``model.predict`` (the ensemble applies its OOS rule) and score it."""
    t0 = time.perf_counter()
    pred = model.predict(pre)
    elapsed = time.perf_counter() - t0
    precision, recall = oos_precision_recall(gold, pred)
    return {**classification_metrics(gold, pred), "oos_precision": precision, "oos_recall": recall,
            "ms_per_utt": round(1000.0 * elapsed / max(1, len(pre)), 4), "n": len(gold), "pred": list(pred)}


def per_intent_report(gold: Sequence[str], pred: Sequence[str]) -> dict[str, Any]:
    return classification_report(gold, pred, output_dict=True, zero_division=0)


def confusion_dataframe(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str] | None = None) -> pd.DataFrame:
    labels = list(labels) if labels is not None else sorted(set(gold) | set(pred))
    cm = confusion_matrix(gold, pred, labels=labels)
    return pd.DataFrame(cm, index=pd.Index(labels, name="gold"), columns=labels)


def top_confused_pairs(gold: Sequence[str], pred: Sequence[str], k: int = 20) -> list[dict[str, Any]]:
    """The ``k`` most frequent (gold, predicted) error pairs."""
    pairs: dict[tuple[str, str], int] = {}
    for g, p in zip(gold, pred):
        if g != p:
            pairs[(g, p)] = pairs.get((g, p), 0) + 1
    ranked = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return [{"gold": g, "pred": p, "count": c} for (g, p), c in ranked]


def upsert_report(path: str | Path, rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Insert or replace rows (keyed by ``model``) in the CSV report; returns the full table."""
    path = Path(path)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=REPORT_COLUMNS)
    new = pd.DataFrame(list(rows))
    for col in REPORT_COLUMNS:
        if col not in new.columns:
            new[col] = np.nan
    keep = old[~old["model"].isin(new["model"])] if len(old) else old
    table = pd.concat([keep, new[REPORT_COLUMNS]], ignore_index=True) if len(keep) else new[REPORT_COLUMNS].copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def proba_ece(proba: np.ndarray, labels: Sequence[str], gold: Sequence[str], n_bins: int = 15) -> float:
    """Expected calibration error of ``proba`` (columns = ``labels``); unknown gold labels count as errors."""
    from chatbot.training.calibration import expected_calibration_error

    index = {lab: j for j, lab in enumerate(labels)}
    return round(expected_calibration_error(proba, np.array([index.get(g, -1) for g in gold]), n_bins), 5)


def intent_errors_frame(texts: Sequence[str], gold: Sequence[str], pred: Sequence[str], proba: np.ndarray,
                        labels: Sequence[str], k_pairs: int = 20) -> pd.DataFrame:
    """Error-analysis table: one ``error`` row per misclassified example, then ``confused_pair`` rows.

    ``confidence`` / ``top3`` come from ``proba`` (the classifier's combined
    probabilities); ``pred`` is the final label (after the OOS rule).
    """
    rows: list[dict[str, Any]] = []
    for i, (g, p) in enumerate(zip(gold, pred)):
        if g == p:
            continue
        order = np.argsort(-proba[i])[:3]
        rows.append({"kind": "error", "text": texts[i], "gold": g, "pred": p,
                     "confidence": round(float(proba[i].max()), 4),
                     "top3": "; ".join(f"{labels[j]}:{proba[i, j]:.3f}" for j in order), "count": np.nan})
    for pair in top_confused_pairs(gold, pred, k_pairs):
        rows.append({"kind": "confused_pair", "text": "", "gold": pair["gold"], "pred": pair["pred"],
                     "confidence": np.nan, "top3": "", "count": pair["count"]})
    return pd.DataFrame(rows, columns=["kind", "text", "gold", "pred", "confidence", "top3", "count"])
