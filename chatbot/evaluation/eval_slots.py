"""E3 — slot tagging evaluation.

Course topic: Evaluation of sequence labelling — entity-level precision /
recall / F1 (exact span + type, implemented in :mod:`chatbot.evaluation.metrics`,
no seqeval) per slot type, and token accuracy. Spec §9 E3.

* :func:`evaluate_tags` — scores predicted BIO sequences against gold ones.
* :func:`evaluate_tagger` — runs any object with ``predict_tags(token_lists)``
  on BIO rows and times it.
* :func:`report_rows` — long-format rows (model, slot, P, R, F1, support) for
  ``reports/slot_models.csv``; slot ``ALL`` is the micro average.
* :func:`comparison_frame` — wide table for ``reports/slot_comparison.csv``:
  one row per slot type (+ ``ALL``), one entity-F1 column per tagger (HMM vs
  BiLSTM vs BERT vs joint, spec §18.6), plus the gold support.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import pandas as pd

from chatbot.evaluation.metrics import entity_prf, token_accuracy

REPORT_COLUMNS = ["model", "slot", "precision", "recall", "f1", "support", "token_accuracy", "ms_per_sentence", "device"]


def evaluate_tags(gold: Sequence[Sequence[str]], pred: Sequence[Sequence[str]]) -> dict[str, Any]:
    overall, per_type = entity_prf(gold, pred)
    return {"precision": round(overall.precision, 5), "recall": round(overall.recall, 5), "f1": round(overall.f1, 5),
            "support": overall.support, "token_accuracy": round(token_accuracy(gold, pred), 5),
            "per_slot": {slot: {"precision": round(p.precision, 5), "recall": round(p.recall, 5),
                                "f1": round(p.f1, 5), "support": p.support} for slot, p in sorted(per_type.items())}}


def evaluate_tagger(tagger: Any, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Predict ``rows`` (``tokens`` / ``tags``) with ``tagger.predict_tags`` and score it."""
    t0 = time.perf_counter()
    pred = tagger.predict_tags([list(r["tokens"]) for r in rows])
    elapsed = time.perf_counter() - t0
    res = evaluate_tags([list(r["tags"]) for r in rows], pred)
    res["ms_per_sentence"] = round(1000.0 * elapsed / max(1, len(rows)), 4)
    res["n"] = len(rows)
    return res


def report_rows(name: str, res: dict[str, Any], device: str = "cpu") -> list[dict[str, Any]]:
    common = {"model": name, "token_accuracy": res["token_accuracy"], "ms_per_sentence": res.get("ms_per_sentence"),
              "device": device}
    rows = [{**common, "slot": "ALL", **{k: res[k] for k in ("precision", "recall", "f1", "support")}}]
    rows += [{**common, "slot": slot, **vals} for slot, vals in res["per_slot"].items()]
    return rows


def comparison_frame(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Entity-F1 per slot type (rows, ``ALL`` first) and tagger (columns, in report order) + ``support``."""
    df = pd.DataFrame(list(rows))
    if df.empty:
        return pd.DataFrame(columns=["support"])
    models = list(dict.fromkeys(df["model"]))
    wide = df.pivot_table(index="slot", columns="model", values="f1", aggfunc="first")[models]
    wide["support"] = df.groupby("slot")["support"].max()
    order = ["ALL", *sorted(s for s in wide.index if s != "ALL")]
    wide = wide.loc[[s for s in order if s in wide.index]]
    wide.columns.name = None
    return wide
