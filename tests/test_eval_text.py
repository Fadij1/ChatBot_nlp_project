"""Tests for the E6 (response text) and E7 (summary) evaluation modules (P-G4, spec §9).

Course topic: Evaluation of NLP systems — BLEU and ROUGE for generated text
and summaries. The metric helper, the data helpers and the E7 report are
tested with stubs (no models); the full E6 / E7 runs are the train_all steps.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from chatbot.config import load_config
from chatbot.evaluation.eval_response import batch_classifier, bleu_rouge, sample_test_rows
from chatbot.evaluation.eval_summary import IDENTITY_SLOTS, collect_slots, load_references, run_e7


def test_bleu_rouge_identical_and_disjoint() -> None:
    same = bleu_rouge(["the refund takes five days"], ["the refund takes five days"])
    assert same == {"bleu": 1.0, "rouge1": 1.0, "rouge2": 1.0, "rougeL": 1.0}
    none = bleu_rouge(["completely unrelated words here"], ["the refund takes five days"])
    assert none["rouge1"] == 0.0 and none["bleu"] == 0.0
    empty = bleu_rouge([""], ["the refund takes five days"])            # an empty reply counts as a miss
    assert empty["rougeL"] == 0.0


def test_sample_test_rows_is_seeded_and_test_only() -> None:
    cfg = load_config()
    a, b = sample_test_rows(cfg, 50), sample_test_rows(cfg, 50)
    assert list(a["text"]) == list(b["text"]) and len(a) == 50
    assert {"text", "intent", "template", "response"} <= set(a.columns)


def test_batch_classifier_returns_intent_and_confidence() -> None:
    pre = SimpleNamespace(process=lambda t: t.upper())
    clf = SimpleNamespace(predict_intents=lambda pres: [SimpleNamespace(intent=p.lower(), confidence=0.5) for p in pres])
    classify = batch_classifier(clf, pre)
    assert classify(["a", "b"]) == [("a", 0.5), ("b", 0.5)] and classify([]) == []


def test_references_match_handed_off_dialogues() -> None:
    dialogues, refs = load_references(load_config())
    assert len(dialogues) == len(refs) == 20
    assert all(d["expected"]["outcome"] == "handed_off" for d in dialogues)


def test_collect_slots_leaves_out_identity_and_keeps_the_latest() -> None:
    values = {"a": {"email": "x@y.com", "order_number": "ORD-1"}, "b": {"order_number": "ORD-2", "customer_name": "Sara"}}

    class Extractor:
        def extract(self, text: str) -> dict:
            return {k: SimpleNamespace(normalized=v) for k, v in values[text].items()}

    assert collect_slots(["a", "b"], Extractor()) == {"order_number": "ORD-2"}
    assert {"customer_name", "email", "phone"} == set(IDENTITY_SLOTS)


def test_run_e7_with_stub_summarizers(monkeypatch, tmp_path: Path) -> None:
    import chatbot.handoff.summarizer as S

    class Abstractive:
        def __init__(self, cfg: dict) -> None:
            self.capped = cfg["gpu"]["summarizer"].get("cap_min_length_to_input", True)
            self.hp, self.device = {"model": "stub"}, "cpu"

        def summarize(self, transcript: list, slots: dict) -> str:
            return ("capped " if self.capped else "fixed ") + " ".join(t["text"] for t in transcript)

        def unload(self) -> None:
            pass

    class Extractive:
        def __init__(self, cfg: dict, sentiment=None) -> None:
            pass

        def summarize(self, transcript: list, slots: dict) -> str:
            return transcript[-1]["text"]

    monkeypatch.setattr(S, "AbstractiveSummarizer", Abstractive)
    monkeypatch.setattr(S, "ExtractiveSummarizer", Extractive)
    cfg = copy.deepcopy(load_config())
    cfg["paths"] = {**cfg["paths"], "reports": str(tmp_path)}
    rep = run_e7(cfg, extractor=SimpleNamespace(extract=lambda t: {}), sentiment=object())
    assert rep["n"] == 20 and set(rep["systems"]) == {"extractive", "abstractive", "abstractive_fixed_min"}
    assert rep["rows"][0]["abstractive"].startswith("capped ") and rep["rows"][0]["abstractive_fixed_min"].startswith("fixed ")
    assert (tmp_path / "summary_eval.json").exists()
    assert all(0.0 <= v <= 1.0 for m in rep["systems"].values() for v in m.values())


@pytest.mark.slow
def test_e6_and_e7_reports_exist_and_meet_p_g4() -> None:
    from chatbot.config import get_path
    from chatbot.utils.io import read_json

    reports = get_path("reports")
    if not (reports / "response_eval.json").exists():
        pytest.skip("E6 not run")
    e6 = read_json(reports / "response_eval.json")
    assert e6["n"] == 1000 and e6["guardrail_calibration_val_gold"]["false_rejection_rate"] < 0.05
    p = e6["systems"]["predicted"]
    assert p["guarded"]["rougeL"] >= p["retrieval"]["rougeL"]
    e7 = read_json(reports / "summary_eval.json")
    assert e7["n"] == 20 and set(e7["systems"]) == {"extractive", "abstractive", "abstractive_fixed_min"}
