"""Tests of the training / evaluation scripts: E8 scoring, isolation checks, SUMMARY.md, --resume.

Course topic: software testing of the evaluation pipeline (spec §9, §12):
the E8 end-to-end scorer, the evaluation-data isolation checks, the
SUMMARY.md builder and the train_all.py / evaluate_all.py command lines,
on small hand-made states and reports (no trained model needed). The slow
test runs E8 on the real NLU.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from chatbot.dialogue.state import DialogueState
from chatbot.evaluation import eval_dialogues as e8
from chatbot.evaluation import isolation, summary

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _expected(**kw: Any) -> dict[str, Any]:
    base = {"outcome": "resolved_by_bot", "intent": "track_order", "alt_intents": [], "slots": {},
            "customer": {"customer_name": "Sara Ali", "email": "sara.ali@gmail.com"}, "escalated": False,
            "escalation_reasons": [], "backend_action": None}
    return {**base, **kw}


def _state(customer: bool = True) -> DialogueState:
    s = DialogueState()
    if customer:
        s.customer.update(customer_name="Sara Ali", email="sara.ali@gmail.com")
    return s


# --- DialogueState keeps a slot snapshot on outcome events -----------------------------------------------

def test_outcome_events_keep_a_copy_of_the_slots() -> None:
    s = _state()
    s.slots = {"order_number": "ORD-100023"}
    s.add_event("backend", "t", intent="track_order", action="get_order_status")
    s.add_event("cancelled", "t", intent="track_order")
    s.slots["order_number"] = "changed"
    assert s.events[0]["slots"] == {"order_number": "ORD-100023"}          # a copy, taken when recorded
    assert "slots" not in s.events[1]                                       # not an outcome event
    s.add_event("ticket", "t", intent="x", slots={"given": "1"})
    assert s.events[-1]["slots"] == {"given": "1"}                          # an explicit snapshot wins


# --- E8 scoring --------------------------------------------------------------------------------------

def test_value_matching_ignores_case_spaces_and_accepts_any_value_for_star() -> None:
    assert e8.value_matches("22 Gameat El Dowal Street, Giza", "22 gameat el  dowal street, giza.")
    assert e8.value_matches("*", "screen flickers") and not e8.value_matches("*", "") and not e8.value_matches("*", None)
    assert not e8.value_matches("ORD-100023", "ORD-100024")


def test_score_resolved_dialogue_with_slots_cleared_after_the_task() -> None:
    s = _state()
    s.slots = {"order_number": "ORD-100023"}
    s.add_event("backend", "t", intent="track_order", action="get_order_status", result="success")
    s.add_event("resolved", "t", intent="track_order", via="get_order_status")
    s.clear_task()                                                          # the slots are gone from the state
    r = e8.score_dialogue(_expected(slots={"order_number": "ORD-100023"}, backend_action="get_order_status"),
                          s, event_counts=[0, 0, 0, 0, 0, 2, 2])
    assert r["success"] and r["slot_ok"] == {"order_number": True} and r["customer_ok"]
    assert r["turns_to_completion"] == 6 and r["user_turns"] == 7 and r["failed"] == []


def test_backend_action_decides_the_task_when_the_label_is_a_neighbour() -> None:
    s = _state()
    s.add_event("backend", "t", intent="delivery_period", action="get_order_status")
    s.add_event("resolved", "t", intent="delivery_period", via="get_order_status")
    r = e8.score_dialogue(_expected(backend_action="get_order_status"), s)
    assert r["success"] and r["task_ok"] and not r["intent_ok"]             # intent accuracy still counts it
    r = e8.score_dialogue(_expected(backend_action="cancel_order"), s)
    assert not r["success"] and r["failed"] == ["backend_action"]


def test_side_question_first_does_not_hide_the_main_intent() -> None:
    s = _state()
    s.add_event("resolved", "t", intent="check_payment_methods", via="kb")
    s.add_event("resolved", "t", intent="change_shipping_address", via="update_address")
    r = e8.score_dialogue(_expected(intent="change_shipping_address"), s)
    assert r["intent"] == "change_shipping_address" and r["intent_ok"] and r["success"]


def test_unclassified_kb_answer_fails_the_intent_check_honestly() -> None:
    s = _state()
    s.add_event("resolved", "t", intent=None, via="kb_unsure_question")
    r = e8.score_dialogue(_expected(intent="check_refund_policy", alt_intents=["get_refund"]), s)
    assert r["outcome_ok"] and not r["success"] and r["failed"] == ["intent"]
    assert e8.score_dialogue(_expected(intent=None), s)["success"]           # null intent: not checked


def test_explicit_request_handoff_serves_contact_human_agent() -> None:
    s = _state()
    s.add_event("handoff", "t", reason="explicit_request", priority="high", intent=None)
    want = _expected(outcome="handed_off", intent="contact_human_agent", escalated=True,
                     escalation_reasons=["explicit_request"])
    r = e8.score_dialogue(want, s)
    assert r["success"] and r["intent"] == "contact_human_agent"


def test_escalation_reason_and_wrong_outcome() -> None:
    s = _state()
    s.slots = {"issue_description": "charged twice"}
    s.add_event("handoff", "t", reason="frustration", priority="high", intent="payment_issue")
    want = _expected(outcome="handed_off", intent="payment_issue", slots={"issue_description": "*"}, escalated=True,
                     escalation_reasons=["always_escalate_intent"])
    r = e8.score_dialogue(want, s)
    assert r["escalated"] and not r["reason_ok"] and r["failed"] == ["escalation_reason"]
    want["escalation_reasons"].append("frustration")
    assert e8.score_dialogue(want, s)["success"]
    r = e8.score_dialogue(_expected(), s)                                    # should have been resolved
    assert not r["success"] and "outcome" in r["failed"] and r["escalated"] and not r["expected_escalated"]


def test_aggregate_escalation_precision_recall_and_success_rate() -> None:
    def row(success: bool, esc: bool, want: bool, outcome: str = "handed_off") -> dict[str, Any]:
        return {"success": success, "outcome_ok": success, "intent_checked": True, "intent_ok": success,
                "slot_ok": {"x": success}, "customer_ok": True, "escalated": esc, "expected_escalated": want,
                "reason_ok": True, "backend_action_ok": True, "turns_to_completion": 4, "user_turns": 5,
                "expected_outcome": outcome}
    rows = [row(True, True, True), row(True, True, True), row(False, True, False, "resolved_by_bot"),
            row(False, False, True)]
    m = e8.aggregate(rows)
    assert m["success_rate"] == 0.5 and not m["meets_target"]
    assert m["escalation"]["tp"] == 2 and m["escalation"]["fp"] == 1 and m["escalation"]["fn"] == 1
    assert m["escalation"]["precision"] == pytest.approx(2 / 3, abs=1e-4) and m["escalation"]["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["slot_accuracy"] == 0.5 and m["avg_turns_to_completion"] == 4.0
    assert m["by_outcome"]["handed_off"] == {"n": 3, "success_rate": pytest.approx(0.6667, abs=1e-4)}


def test_completion_turn() -> None:
    events = [{"type": "backend"}, {"type": "resolved"}, {"type": "handoff"}]
    assert e8.completion_turn([0, 0, 2, 3], events, "resolved") == 3
    assert e8.completion_turn([0, 0, 2, 3], events, "handoff") == 4
    assert e8.completion_turn([0, 0, 2, 3], events, "ticket") is None


def test_play_dialogue_with_a_stub_manager() -> None:
    class Mgr:
        def new_session(self) -> tuple[DialogueState, list[str]]:
            return DialogueState(), []

        def respond(self, text: str, state: DialogueState) -> list[str]:
            if text == "bye":
                state.add_event("resolved", "t", intent="goodbye")
                state.phase = "CLOSED"
            return ["ok"]

    class Clock:
        moved = 0.0

        def advance(self, s: float) -> None:
            self.moved += s

    clock = Clock()
    state, counts, simulated = e8.play_dialogue(Mgr(), ["hi", "bye", "never sent"], clock)
    assert counts == [0, 1] and state.phase == "CLOSED" and clock.moved == 2 * e8.SECONDS_BETWEEN_TURNS
    assert simulated == 0


def test_simulated_customer_skips_optional_questions_after_the_script() -> None:
    class Mgr:
        def __init__(self, optional: list[str]) -> None:
            self.optional, self.heard = optional, []

        def new_session(self) -> tuple[DialogueState, list[str]]:
            return DialogueState(), []

        def respond(self, text: str, state: DialogueState) -> list[str]:
            self.heard.append(text)
            if text == "skip" or not self.optional:
                state.phase, state.pending_slot = "HANDOFF", None
                state.add_event("handoff", "t", reason="always_escalate_intent")
            if self.optional:                                   # the bot asks the next optional detail
                state.phase, state.pending_slot = "COLLECTING", self.optional.pop(0)
                state.asked_optional.append(state.pending_slot)
            return ["ok"]

    class Clock:
        def advance(self, s: float) -> None:
            pass

    mgr = Mgr(["order_number"])
    state, counts, simulated = e8.play_dialogue(mgr, ["my complaint"], Clock())
    assert mgr.heard == ["my complaint", "skip"] and simulated == 1 and state.outcome() == "handed_off"
    assert len(counts) == 2
    endless = Mgr(["a", "b", "c", "d", "e", "f"])
    _, _, simulated = e8.play_dialogue(endless, ["x"], Clock())
    assert simulated == e8.MAX_SIMULATED_SKIPS                   # bounded
    required = DialogueState(phase="COLLECTING", pending_slot="order_number")
    assert not e8.awaits_optional(required)                      # a required question is never skipped


def test_config_for_uses_temporary_folders(tmp_path: Path) -> None:
    from chatbot.config import load_config

    cfg = load_config()
    c = e8.config_for("cpu", cfg, tmp_path)
    assert c["hardware"]["profile"] == "cpu" and c["hardware"]["device"] == "cpu"
    assert Path(c["paths"]["handoff"]).is_relative_to(tmp_path) and cfg["paths"]["handoff"] != c["paths"]["handoff"]
    assert e8.config_for("gpu", cfg, tmp_path)["hardware"]["profile"] == "gpu"


# --- isolation ---------------------------------------------------------------------------------------

def test_scan_source_flags_eval_files_and_loaders_but_not_docstrings() -> None:
    src = '''"""Never reads data/eval/dialogues_eval.json."""
from chatbot.evaluation.eval_qa import load_kb_eval, retrieval_metrics


def fit():
    """kb_qa_eval.json is not used here."""
    path = "data/eval/noisy_test.csv"
    return load_kb_eval(), retrieval_metrics([1])
'''
    hits = isolation.scan_source(src, "m.py")
    assert any("noisy_test" in h for h in hits) and any("uses load_kb_eval" in h for h in hits)
    assert not any("dialogues_eval" in h or "kb_qa_eval" in h for h in hits)
    assert not any("retrieval_metrics" in h for h in hits)


def test_no_training_or_runtime_module_reads_evaluation_data() -> None:
    assert isolation.code_references() == []


def test_eval_isolation_on_the_project_data() -> None:
    try:
        report = isolation.check_eval_isolation()
    except FileNotFoundError as exc:
        pytest.skip(f"prepared data missing ({exc}); run scripts/prepare_data.py")
    hard = {k: c for k, c in report["checks"].items() if c["hard"]}
    assert all(c["ok"] for c in hard.values()), {k: c for k, c in hard.items() if not c["ok"]}
    assert report["ok"], report["checks"]


# --- SUMMARY.md --------------------------------------------------------------------------------------

def _reports() -> dict[str, Any]:
    r: dict[str, Any] = {k: None for k in (*summary.JSON_REPORTS, *summary.CSV_REPORTS)}
    r["pos"] = {"corpus": "treebank", "tagset": "universal", "split": {"test_sents": 10, "test_tokens": 100},
                "accuracy": {"unigram": 0.9, "hmm": 0.95}, "best": "hmm"}
    r["e2e"] = {"protocol": "test", "configs": {
        "gpu": {"metrics": e8.aggregate([{"success": True, "outcome_ok": True, "intent_checked": True, "intent_ok": True,
                                          "slot_ok": {}, "customer_ok": True, "escalated": False,
                                          "expected_escalated": False, "reason_ok": True, "backend_action_ok": True,
                                          "turns_to_completion": 3, "user_turns": 4,
                                          "expected_outcome": "resolved_by_bot"}]),
                "dialogues": [{"id": "E01", "title": "t", "success": True}]},
        "cpu": {"config": "cpu", "skipped": "no CUDA device"}}}
    r["gpu_training"] = pd.DataFrame([{"model": "roberta", "phase": "seed", "epochs_run": 5, "best_epoch": 3,
                                       "train_time_sec": 100.0, "peak_vram_gb": 1.9, "val_metric": 0.99}])
    r["isolation"] = {"ok": True, "checks": {"e8_turns": {"ok": True, "hard": False, "n": 57, "rate": 0.0175,
                                                          "max_rate": 0.05, "coincidences": ["my laptop overheats"],
                                                          "what": "coincidences"}}}
    return r


def test_build_summary_tables_targets_and_missing_reports() -> None:
    from chatbot.config import load_config

    text = summary.build_summary(_reports(), load_config(), generated_at="NOW")
    assert text.startswith("# Nova chatbot — evaluation summary") and "NOW" in text
    assert "| hmm | 0.9500 | - |" in text                                     # E1 table, missing column
    assert "| E8 | GPU task success rate (40 dialogues) | >= 0.85 | 1.0000 | **PASS** |" in text
    assert "1 of 1 targets met." in text
    assert "_Not available: run `python scripts/train_all.py --only intent ensemble`._" in text   # E2 missing
    assert "| roberta | seed | 1 | 5.0 | 3 | 100.0 | 1.90 | 0.9900 |" in text                    # E10
    assert "rate 1.75% (tolerated <= 5%)" in text and "\"my laptop overheats\"" in text
    for n in range(1, 11):
        assert f"## E{n} —" in text


def test_build_summary_with_no_report_at_all() -> None:
    from chatbot.config import load_config

    empty = {k: None for k in (*summary.JSON_REPORTS, *summary.CSV_REPORTS)}
    text = summary.build_summary(empty, load_config())
    assert "0 of 0 targets met." in text and text.count("_Not available") >= 10


def test_fmt_and_table() -> None:
    assert summary.fmt(0.123456) == "0.1235" and summary.fmt(78.4) == "78.4" and summary.fmt(float("nan")) == "-"
    assert summary.fmt(None) == "-" and summary.fmt(True) == "yes" and summary.mean_std(0.5, 0.01) == "0.5000 ± 0.0100"
    assert summary.table(["a", "b"], [(1, None)]) == ["| a | b |", "|---|---|", "| 1 | - |"]


def test_load_reports_reads_json_and_csv(tmp_path: Path) -> None:
    (tmp_path / "pos.json").write_text(json.dumps({"best": "hmm"}), encoding="utf-8")
    pd.DataFrame([{"model": "x"}]).to_csv(tmp_path / "gpu_training.csv", index=False)
    r = summary.load_reports(tmp_path)
    assert r["pos"] == {"best": "hmm"} and list(r["gpu_training"].model) == ["x"] and r["e2e"] is None


# --- command lines -----------------------------------------------------------------------------------

def test_train_all_resume_reasons(tmp_path: Path) -> None:
    ta = _script("train_all")
    cfg = {"seed": 42, "paths": {"models": str(tmp_path)}}
    (tmp_path / "a.pkl").write_text("x", encoding="utf-8")
    h = ta.config_hash(cfg)
    manifest = {"artefacts": {
        "done": {"config_hash": h, "files": ["a.pkl"]},
        "gone": {"config_hash": h, "files": ["b.pkl"]},
        "old": {"config_hash": "something", "files": ["a.pkl"]},
        "gpu": {"config_hash": h, "files": [], "skipped": "CPU profile"}}}
    assert ta.resume_reason(cfg, "done", manifest) is None
    assert "b.pkl is missing" in ta.resume_reason(cfg, "gone", manifest)
    assert "config changed" in ta.resume_reason(cfg, "old", manifest)
    assert "skipped last time" in ta.resume_reason(cfg, "gpu", manifest)
    assert "not in MANIFEST" in ta.resume_reason(cfg, "never", manifest)
    assert ta.config_hash({**cfg, "_cli": {"seeds": 1}}) == h                 # run options are not settings


def test_train_all_flags_and_step_order(capsys: Any) -> None:
    ta = _script("train_all")
    args = ta.parse_args(["--resume", "--profile", "gpu", "--seeds", "1", "--max-quality", "--skip", "generator"])
    assert args.resume and args.profile == "gpu" and args.seeds == 1 and args.max_quality and args.skip == ["generator"]
    assert ta.main(["--list"]) == 0
    listed = capsys.readouterr().out.split("\n")
    assert listed[0].strip() == "1. pos" and any(line.strip().endswith("latency_eval") for line in listed)
    steps = list(ta.STEPS)
    for a, b in (("pos", "spell"), ("spell", "preprocess"), ("w2v", "intent"), ("intent", "ensemble"),
                 ("response", "intent_roberta"), ("generator", "response_eval")):
        assert steps.index(a) < steps.index(b)


def test_evaluate_all_flags_and_status() -> None:
    ev = _script("evaluate_all")
    args = ev.parse_args(["--only", "E8", "--configs", "cpu", "--rerun", "E6", "E9"])
    assert args.only == ["E8"] and args.configs == ["cpu"] and args.rerun == ["E6", "E9"]
    assert ev.parse_args(["--rerun", "all"]).rerun == ["all"]
    with pytest.raises(SystemExit):
        ev.parse_args(["--rerun", "E2"])                                     # E2 needs training
    assert ev.collected_status("E1", {"pos": {"x": 1}}).startswith("collected (pos)")
    assert ev.collected_status("E1", {}).startswith("MISSING")
    assert "missing intent_gpu" in ev.collected_status("E2", {"intent_cpu": {}, "intent_models": pd.DataFrame()})
    with pytest.raises(ValueError):
        ev.runner("E2", {}, ["gpu"])


def test_evaluate_all_summary_only_writes_the_page(tmp_path: Path, monkeypatch: Any) -> None:
    ev = _script("evaluate_all")
    cfg = {"seed": 42, "paths": {"reports": str(tmp_path)}}
    monkeypatch.setattr(ev, "load_config", lambda: cfg)
    import chatbot.config

    monkeypatch.setattr(chatbot.config, "get_path", lambda key, c=None: tmp_path)
    assert ev.main(["--summary-only"]) == 0
    assert (tmp_path / "SUMMARY.md").read_text(encoding="utf-8").startswith("# Nova chatbot")


# --- slow: E8 on the real NLU ------------------------------------------------------------------------

@pytest.mark.slow
def test_e8_runs_on_the_real_nlu() -> None:
    try:
        report = e8.run_e8(configs=("cpu",), n_dialogues=3, write=False)
    except FileNotFoundError as exc:
        pytest.skip(f"trained models missing ({exc})")
    rep = report["configs"]["cpu"]
    assert rep["metrics"]["n"] == 3 and len(rep["dialogues"]) == 3
    assert rep["metrics"]["outcome_accuracy"] >= 2 / 3
