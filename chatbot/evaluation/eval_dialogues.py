"""E8 — end-to-end evaluation of the dialogue system on 40 scripted conversations.

Course topic: Chatbots — evaluating a task-oriented dialogue system end to
end: task success rate, slot (frame) accuracy, escalation precision / recall
and the number of turns a task takes (spec §9 E8).

Protocol (:func:`run_e8`): every conversation of
``data/eval/dialogues_eval.json`` is played through the real NLU
(``NLU.parse``) and :class:`~chatbot.dialogue.manager.DialogueManager`, one
fresh session each, with the file's fake clock (Monday 11:00, inside support
hours; 20 s between turns), the mock backend in memory and tickets in a
temporary folder. Simulated customer (:func:`play_dialogue`): when the
script has run out while the bot asks an *optional* detail ("type skip if
you don't have it"), the customer answers ``skip`` (at most 3 times). The
scripts predate D-064, which makes ESCALATE intents ask their optional slots
once; a real customer would answer that question (D-070). Nothing is fitted, tuned or selected on these dialogues:
the file is only read here and timed by E9.

Scoring of one dialogue (:func:`score_dialogue`, a pure function of the
expectation and the final :class:`~chatbot.dialogue.state.DialogueState`):

* **outcome** — ``state.outcome()`` (handed_off > ticket_created >
  resolved_by_bot > unresolved) equals ``expected.outcome``;
* **intent** — one of the outcome events (resolved / backend / ticket /
  handoff) carries ``expected.intent`` or one of ``alt_intents`` (not checked
  when ``expected.intent`` is null; a side question answered first does not
  count against the main task; a handoff for ``explicit_request`` serves
  ``contact_human_agent``);
* **slots** — every expected slot has that value (case and spaces
  ignored; ``*`` = any non-empty value) in the slot snapshots of the outcome
  events (later events win) or the final slots;
* **escalation** — the bot handed off when it should; when the expected
  outcome is ``handed_off``, the reason is one of ``escalation_reasons``;
* **backend action** — when ``expected.backend_action`` is set, that action
  was called;
* **customer** — the onboarded name and e-mail (reported, not part of
  success);
* **turns to completion** — the user turn (1-based, onboarding included)
  that produced the first event of the observed outcome.

A dialogue is a **success** when the outcome, the task, the slots and the
escalation reason are all right. The task is the expected backend action
when there is one (the policy may run the right action under a neighbouring
intent label, e.g. a delivery question about "my package" gives the order
status, D-065), else the intent. Intent accuracy is reported on its own. Target: success rate >= 0.85.
Configurations: ``gpu`` (GPU profile, production) and ``cpu`` (CPU profile,
``hardware.device = "cpu"``), reported side by side. Output:
``reports/e2e_eval.json``.
"""

from __future__ import annotations

import copy
import logging
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

E8_FILE = "e2e_eval.json"
CONFIGS = ("gpu", "cpu")
SUCCESS_TARGET = 0.85
SECONDS_BETWEEN_TURNS = 20.0
OUTCOME_EVENT_OF = {"handed_off": "handoff", "ticket_created": "ticket", "resolved_by_bot": "resolved"}
OUTCOME_EVENTS = ("resolved", "backend", "ticket", "handoff")
EXPLICIT_REQUEST_INTENT = "contact_human_agent"
SIMULATED_SKIP = "skip"
MAX_SIMULATED_SKIPS = 3


def normalize_value(value: Any) -> str:
    """Case-folded, single-spaced, without surrounding punctuation (slot and customer comparison)."""
    return re.sub(r"\s+", " ", str(value or "")).strip(" .,;:!?").casefold()


def value_matches(expected: str, predicted: Any) -> bool:
    """``*`` accepts any non-empty value; otherwise the normalized values must be equal."""
    if expected == "*":
        return bool(normalize_value(predicted))
    return normalize_value(expected) == normalize_value(predicted)


def observed_slots(state: Any) -> dict[str, Any]:
    """Slot values seen during the dialogue: outcome-event snapshots in order, then the final slots."""
    merged: dict[str, Any] = {}
    for e in state.events:
        if e.get("type") in OUTCOME_EVENTS:
            merged.update({k: v for k, v in (e.get("slots") or {}).items() if v})
    merged.update({k: v for k, v in state.slots.items() if v})
    return merged


def event_intents(state: Any) -> list[str]:
    """The intents of the outcome events, in order. A handoff for ``explicit_request`` also serves
    ``contact_human_agent``: escalation rule 1 fires only for that request (classifier or "talk to a human")."""
    out: list[str] = []
    for e in state.events:
        if e.get("type") not in OUTCOME_EVENTS:
            continue
        if e.get("intent"):
            out.append(str(e["intent"]))
        if e.get("type") == "handoff" and e.get("reason") == "explicit_request":
            out.append(EXPLICIT_REQUEST_INTENT)
    return out


def main_intent(state: Any, accepted: Sequence[str | None] = ()) -> str | None:
    """The first outcome-event intent in ``accepted``, else the first outcome-event intent (None if none)."""
    intents = event_intents(state)
    return next((i for i in intents if i in accepted), intents[0] if intents else None)


def escalation_reason(state: Any) -> str | None:
    """The reason of the first handoff (None if the bot never handed off)."""
    for e in state.events:
        if e.get("type") == "handoff":
            return e.get("reason")
    return None


def completion_turn(event_counts: Sequence[int], events: Sequence[Mapping[str, Any]], kind: str) -> int | None:
    """The user turn (1-based) after which the first ``kind`` event existed; ``event_counts[i]`` is the number
    of events after turn ``i``."""
    first = next((j for j, e in enumerate(events) if e.get("type") == kind), None)
    if first is None:
        return None
    return next((i + 1 for i, n in enumerate(event_counts) if n > first), None)


def score_dialogue(expected: Mapping[str, Any], state: Any, event_counts: Sequence[int] | None = None) -> dict[str, Any]:
    """Score one played dialogue against its expectation (see module docstring)."""
    outcome = state.outcome()
    accepted = [expected.get("intent"), *expected.get("alt_intents", [])]
    intent = main_intent(state, accepted)
    intent_checked = expected.get("intent") is not None
    intent_ok = (not intent_checked) or intent in accepted

    slots = observed_slots(state)
    slot_results = {k: value_matches(v, slots.get(k)) for k, v in expected.get("slots", {}).items()}

    customer = expected.get("customer", {})
    customer_ok = all(value_matches(v, state.customer.get(k)) for k, v in customer.items())

    escalated = escalation_reason(state) is not None or outcome == "handed_off"
    reason = escalation_reason(state)
    reason_ok = (not expected.get("escalated")) or (reason in expected.get("escalation_reasons", []))

    action = expected.get("backend_action")
    actions = [e.get("action") for e in state.events if e.get("type") == "backend"]
    action_ok = action is None or action in actions
    task_ok = action_ok if action is not None else intent_ok

    outcome_ok = outcome == expected["outcome"]
    success = bool(outcome_ok and task_ok and all(slot_results.values()) and reason_ok)
    failed = [name for name, ok in (("outcome", outcome_ok),
                                    ("backend_action" if action is not None else "intent", task_ok),
                                    ("slots", all(slot_results.values())), ("escalation_reason", reason_ok)) if not ok]
    kind = OUTCOME_EVENT_OF.get(outcome)
    turns = completion_turn(event_counts, state.events, kind) if (event_counts is not None and kind) else None
    return {"success": success, "failed": failed,
            "outcome": outcome, "expected_outcome": expected["outcome"], "outcome_ok": outcome_ok,
            "intent": intent, "expected_intent": expected.get("intent"), "intent_checked": intent_checked,
            "intent_ok": intent_ok, "task_ok": task_ok,
            "slots": {k: slots.get(k) for k in expected.get("slots", {})}, "slot_ok": slot_results,
            "customer_ok": customer_ok,
            "escalated": escalated, "expected_escalated": bool(expected.get("escalated")),
            "escalation_reason": reason, "reason_ok": reason_ok,
            "backend_actions": actions, "backend_action_ok": action_ok,
            "turns_to_completion": turns, "user_turns": len(event_counts) if event_counts is not None else None}


def _ratio(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Dialogue-level metrics over the scored rows of one configuration."""
    n = len(rows)
    slot_flags = [ok for r in rows for ok in r["slot_ok"].values()]
    with_slots = [r for r in rows if r["slot_ok"]]
    checked = [r for r in rows if r["intent_checked"]]
    tp = sum(r["escalated"] and r["expected_escalated"] for r in rows)
    fp = sum(r["escalated"] and not r["expected_escalated"] for r in rows)
    fn = sum((not r["escalated"]) and r["expected_escalated"] for r in rows)
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    both = [r for r in rows if r["escalated"] and r["expected_escalated"]]
    done = [r["turns_to_completion"] for r in rows if r["outcome_ok"] and r["turns_to_completion"] is not None]
    by_outcome = {}
    for outcome in sorted({r["expected_outcome"] for r in rows}):
        part = [r for r in rows if r["expected_outcome"] == outcome]
        by_outcome[outcome] = {"n": len(part), "success_rate": _ratio(sum(r["success"] for r in part), len(part))}
    return {
        "n": n,
        "success_rate": _ratio(sum(r["success"] for r in rows), n),
        "outcome_accuracy": _ratio(sum(r["outcome_ok"] for r in rows), n),
        "intent_accuracy": _ratio(sum(r["intent_ok"] for r in checked), len(checked)),
        "slot_accuracy": _ratio(sum(slot_flags), len(slot_flags)),
        "slot_dialogue_accuracy": _ratio(sum(all(r["slot_ok"].values()) for r in with_slots), len(with_slots)),
        "n_slots": len(slot_flags),
        "customer_accuracy": _ratio(sum(r["customer_ok"] for r in rows), n),
        "escalation": {"precision": precision, "recall": recall,
                       "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
                       "tp": tp, "fp": fp, "fn": fn,
                       "reason_accuracy": _ratio(sum(r["reason_ok"] for r in both), len(both))},
        "backend_action_accuracy": _ratio(sum(r["backend_action_ok"] for r in rows), n),
        "avg_turns_to_completion": round(sum(done) / len(done), 2) if done else 0.0,
        "avg_user_turns": round(sum(r["user_turns"] or 0 for r in rows) / n, 2) if n else 0.0,
        "dialogues_with_simulated_skips": sum(1 for r in rows if r.get("simulated_skips")),
        "by_outcome": by_outcome,
        "target_success_rate": SUCCESS_TARGET,
        "meets_target": _ratio(sum(r["success"] for r in rows), n) >= SUCCESS_TARGET,
    }


def awaits_optional(state: Any) -> bool:
    """The bot's last question is an optional detail ("type skip if you don't have it")."""
    return state.phase == "COLLECTING" and state.pending_slot is not None and state.pending_slot in state.asked_optional


def play_dialogue(mgr: Any, turns: Sequence[str], clock: Any) -> tuple[Any, list[int], int]:
    """Play the user turns of one dialogue in a fresh session.

    Simulated customer: when the script has run out and the bot is asking an optional detail, the customer
    answers ``skip`` (at most :data:`MAX_SIMULATED_SKIPS` times). Returns the state, the event count after
    every turn (simulated ones included) and the number of simulated turns.
    """
    state, _ = mgr.new_session()
    counts: list[int] = []
    simulated = 0
    script = list(turns)
    while script or (awaits_optional(state) and simulated < MAX_SIMULATED_SKIPS):
        if state.phase == "CLOSED":
            break
        if script:
            text = script.pop(0)
        else:
            text, simulated = SIMULATED_SKIP, simulated + 1
        clock.advance(SECONDS_BETWEEN_TURNS)
        mgr.respond(text, state)
        counts.append(len(state.events))
    return state, counts, simulated


def config_for(name: str, cfg: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """The configuration of one E8 run: profile / device, temporary ticket and session folders."""
    c = copy.deepcopy(cfg)
    hwc = c.setdefault("hardware", {})
    if name == "cpu":
        hwc.update(profile="cpu", device="cpu")
    else:
        hwc["profile"] = "gpu"
    c.setdefault("paths", {}).update(handoff=str(workdir / name / "handoff"), sessions=str(workdir / name / "sessions"))
    return c


def run_config(name: str, cfg: dict[str, Any], dialogues: Sequence[dict[str, Any]], start: Any,
               workdir: Path, nlu: Any = None) -> dict[str, Any]:
    """One E8 configuration: load the NLU (or reuse ``nlu``), play and score every dialogue."""
    from chatbot.backend.mock_api import MockBackend
    from chatbot.dialogue.manager import DialogueManager
    from chatbot.evaluation.eval_latency import FakeClock
    from chatbot.handoff.tickets import TicketStore
    from chatbot.nlu.pipeline import NLU

    c = config_for(name, cfg, workdir)
    if nlu is None:
        nlu = NLU.load(cfg=c, profile=c["hardware"]["profile"])
    clock = FakeClock(start)
    mgr = DialogueManager(nlu, c, backend=MockBackend(c, persist=False),
                          tickets=TicketStore(c["paths"]["handoff"], cfg=c, clock=clock), clock=clock,
                          sessions_dir=None)
    rows = []
    for d in dialogues:
        state, counts, simulated = play_dialogue(mgr, d["turns"], clock)
        row = {"id": d["id"], "title": d.get("title", ""), **score_dialogue(d["expected"], state, counts),
               "simulated_skips": simulated}
        if not row["success"]:
            row["transcript"] = [f"{t['role']}: {t['text']}" for t in state.transcript]
        rows.append(row)
    report = {"config": name, "profile": c["hardware"]["profile"], "devices": nlu.devices(),
              "metrics": aggregate(rows), "dialogues": rows}
    m = report["metrics"]
    logger.info("E8 %s: success %.3f, outcome %.3f, slots %.3f, escalation P/R %.3f/%.3f", name, m["success_rate"],
                m["outcome_accuracy"], m["slot_accuracy"], m["escalation"]["precision"], m["escalation"]["recall"])
    return report


def run_e8(cfg: dict[str, Any] | None = None, configs: Sequence[str] = CONFIGS, n_dialogues: int | None = None,
           write: bool = True) -> dict[str, Any]:
    """The E8 report (see module docstring); writes ``reports/e2e_eval.json``."""
    from chatbot import hw
    from chatbot.config import get_path, load_config
    from chatbot.evaluation.eval_latency import load_dialogues
    from chatbot.utils.io import write_json

    cfg = cfg if cfg is not None else load_config()
    dialogues, start = load_dialogues(cfg)
    if n_dialogues:
        dialogues = dialogues[:n_dialogues]
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="e8_") as tmp:
        for name in configs:
            if name == "gpu" and not hw.cuda_available():
                results[name] = {"config": name, "skipped": "no CUDA device"}
                continue
            results[name] = run_config(name, cfg, dialogues, start, Path(tmp))
            hw.free_gpu()
    report = {"protocol": "dialogues_eval.json through NLU + DialogueManager, fresh session each, fake clock "
                          f"(+{SECONDS_BETWEEN_TURNS:.0f} s per turn), in-memory mock backend; the customer answers "
                          "'skip' to an optional question asked after the script ends; never used for tuning",
              "target_success_rate": SUCCESS_TARGET, "configs": results}
    if write:
        write_json(get_path("reports", cfg) / E8_FILE, report)
    return report


def format_report(report: dict[str, Any]) -> list[str]:
    """Console lines: the headline metrics per configuration, then the failed dialogues."""
    lines = []
    for name, rep in report["configs"].items():
        if "skipped" in rep:
            lines.append(f"  {name:<4} skipped ({rep['skipped']})")
            continue
        m = rep["metrics"]
        esc = m["escalation"]
        lines.append(f"  {name:<4} success {m['success_rate']:.3f} ({'meets' if m['meets_target'] else 'MISSES'} "
                     f">= {m['target_success_rate']}), outcome {m['outcome_accuracy']:.3f}, intent "
                     f"{m['intent_accuracy']:.3f}, slots {m['slot_accuracy']:.3f}, escalation P/R "
                     f"{esc['precision']:.3f}/{esc['recall']:.3f} (reason {esc['reason_accuracy']:.3f}), "
                     f"avg turns {m['avg_turns_to_completion']:.2f}")
        for r in rep["dialogues"]:
            if not r["success"]:
                lines.append(f"      {r['id']} FAILED {','.join(r['failed'])}: outcome {r['outcome']} "
                             f"(want {r['expected_outcome']}), intent {r['intent']}, reason {r['escalation_reason']}")
    return lines
