"""Tests for escalation, tickets and the ticket summary (spec §7.12, §12 ``test_handoff``).

Course topic: Chatbots — human handoff (escalation rules on intent,
confidence, fallbacks and frustration) and Summarization (the structured
ticket summary with its extractive part). Every escalation rule is tested on
hand-made states; the ticket store runs in a temporary folder.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from chatbot.config import load_company_info, load_config
from chatbot.dialogue.state import DialogueState
from chatbot.handoff.escalation import (EscalationDecision, EscalationPolicy, explicit_human_request, is_affirm,
                                        is_deny)
from chatbot.handoff.summarizer import build_ticket_summary, frustration_trend
from chatbot.handoff.tickets import TicketStore, sort_for_agent, within_support_hours

CAIRO = timezone(timedelta(hours=2))


def nlu(text: str = "", intent: str = "out_of_scope", conf: float = 0.9, oos: bool = False) -> SimpleNamespace:
    return SimpleNamespace(text=text, intent=intent, classifier_intent=intent, confidence=conf, is_oos=oos)


@pytest.fixture(scope="module")
def policy() -> EscalationPolicy:
    return EscalationPolicy(copy.deepcopy(load_config()))


def idle(**kw: Any) -> DialogueState:
    s = DialogueState(phase="IDLE", onboarding_pending=[])
    for k, v in kw.items():
        setattr(s, k, v)
    return s


# --- escalation rules ------------------------------------------------------------------------------------

def test_rule1_explicit_request(policy: EscalationPolicy) -> None:
    d = policy.check(nlu("get me someone", "contact_human_agent", 0.6), idle())
    assert d.escalate and d.reason == "explicit_request" and d.priority == "high"
    assert not policy.check(nlu("hmm", "contact_human_agent", 0.4), idle()).escalate
    d = policy.check(nlu("can I speak to a supervisor please", "complaint", 0.3), idle())
    assert d.reason == "explicit_request"
    assert explicit_human_request("I want a real person") and explicit_human_request("connect me to an operator")
    assert not explicit_human_request("I don't need an agent, just track my order")
    assert not explicit_human_request("my travel agent booked it")                 # no request verb


def test_rule2_always_escalate_after_details(policy: EscalationPolicy) -> None:
    s = idle(phase="COLLECTING", active_intent="complaint", pending_slot="issue_description")
    assert not policy.check(nlu("x"), s).escalate                                 # still collecting
    s.slots = {"issue_description": "the box arrived open"}
    s.pending_slot = None
    assert not policy.check(nlu("x"), s).escalate                                 # optional order not asked yet
    s.asked_optional = ["order_number"]
    d = policy.check(nlu("x"), s)
    assert d.escalate and d.reason == "always_escalate_intent" and d.priority == "medium"
    s.frustration_history = [0.2, 0.65]
    assert policy.check(nlu("x"), s).priority == "high"                           # complaint + frustration >= 0.6
    w = idle(phase="COLLECTING", active_intent="warranty_claim", frustration_history=[0.9],
             slots={"device_model": "NovaBook Air 13", "serial_number": "SN-AB12CD34EF"}, asked_optional=["order_number"])
    assert policy.check(nlu("x"), w).priority == "medium"                         # warranty never "high"
    d = idle(phase="COLLECTING", active_intent="delete_account")                  # ESCALATE type, not in the list
    assert policy.check(nlu("x"), d).reason == "always_escalate_intent"


def test_rule3_repeated_fallback(policy: EscalationPolicy) -> None:
    assert not policy.check(nlu("blah", oos=True), idle(fallback_count=1)).escalate
    d = policy.check(nlu("blah", oos=True), idle(fallback_count=2))
    assert d.reason == "repeated_fallback" and d.priority == "medium"


def test_rule4_frustration(policy: EscalationPolicy) -> None:
    d = policy.check(nlu("argh", "track_order"), idle(frustration_history=[0.1, 0.92]))
    assert d.reason == "frustration" and d.priority == "high"
    assert policy.check(nlu("argh", "track_order"), idle(frustration_history=[0.8, 0.76])).reason == "frustration"
    assert not policy.check(nlu("argh", "track_order"), idle(frustration_history=[0.5, 0.8])).escalate
    # an always-escalate intent collects its details first (golden dialogue D4)
    assert not policy.check(nlu("charged twice!!!", "payment_issue"), idle(frustration_history=[0.95])).escalate
    s = idle(phase="COLLECTING", active_intent="complaint", pending_slot="order_number", frustration_history=[0.95])
    assert not policy.check(nlu("ORD-100001", "inform"), s).escalate


def test_rule5_slot_validation_failed(policy: EscalationPolicy) -> None:
    s = idle(phase="COLLECTING", active_intent="track_order", pending_slot="order_number",
             slot_attempts={"order_number": 3})
    d = policy.check(nlu("nope"), s)
    assert d.reason == "slot_validation_failed" and d.priority == "medium"
    s.slot_attempts = {"order_number": 2}
    assert not policy.check(nlu("nope"), s).escalate


def test_rule6_low_confidence_sensitive(policy: EscalationPolicy) -> None:
    d = policy.check(nlu("cancel?", "cancel_order", 0.5), idle())
    assert not d.escalate and d.clarify and d.intent == "cancel_order" and d.reason == "low_confidence_sensitive"
    assert not policy.check(nlu("cancel my order", "cancel_order", 0.9), idle()).clarify
    assert not policy.check(nlu("where?", "track_order", 0.3), idle()).clarify      # not sensitive
    asked = idle(phase="AWAITING_FEEDBACK", feedback_kind="clarify_intent", clarify_intent="cancel_order")
    assert not policy.check(nlu("no", "deny"), asked).escalate                     # first denial
    asked.clarify_denials = 1
    d = policy.check(nlu("no", "deny"), asked)
    assert d.escalate and d.reason == "low_confidence_sensitive" and d.priority == "low"


def test_rule7_backend_not_allowed(policy: EscalationPolicy) -> None:
    s = idle(phase="AWAITING_FEEDBACK", feedback_kind="backend_alternative", active_intent="cancel_order")
    d = policy.check(nlu("no", "deny"), s)
    assert d.reason == "backend_not_allowed" and d.priority == "medium"
    assert not policy.check(nlu("yes that works", "affirm"), s).escalate


def test_first_matching_rule_wins(policy: EscalationPolicy) -> None:
    s = idle(fallback_count=5, frustration_history=[0.99])
    assert policy.check(nlu("let me talk to a human", "contact_human_agent", 0.9), s).reason == "explicit_request"
    assert policy.check(nlu("???", oos=True), s).reason == "repeated_fallback"


def test_yes_no_reading() -> None:
    assert is_affirm(nlu("yes please")) and is_affirm(nlu("sure, go ahead")) and is_affirm(nlu("hm", "affirm"))
    assert is_deny(nlu("no")) and is_deny(nlu("nope, it didn't help")) and is_deny(nlu("hm", "deny"))
    assert not is_affirm(nlu("no")) and not is_deny(nlu("yes")) and not is_deny(nlu("nobody told me", "complaint"))
    assert EscalationDecision(True, "frustration") and not EscalationDecision(False)


# --- tickets -----------------------------------------------------------------------------------------------

class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 14, 11, 0, tzinfo=CAIRO)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture()
def store(tmp_path: Any) -> TicketStore:
    return TicketStore(tmp_path, clock=Clock())


def state_with_details() -> DialogueState:
    s = DialogueState(phase="COLLECTING", onboarding_pending=[], active_intent="payment_issue",
                      customer={"customer_name": "Sara Ali", "email": "sara.ali@gmail.com", "phone": "+201012345678",
                                "verified": True},
                      slots={"order_number": "ORD-100045", "payment_method": "credit card",
                             "issue_description": "charged twice"})
    s.intent_history = [("greeting", 0.4), ("payment_issue", 0.93)]
    s.frustration_history = [0.2, 0.5, 0.8]
    s.escalation_reason, s.escalation_priority = "frustration", "high"
    s.transcript = [{"role": "bot", "text": "Hi!"}, {"role": "user", "text": "I was charged twice for ORD-100045!"}]
    return s


def test_ticket_create_list_assign_close(store: TicketStore) -> None:
    s = state_with_details()
    t1 = store.create_ticket(s, EscalationDecision(True, "frustration", "high"), live=True, summary="sum")
    t2 = store.create_ticket(s, EscalationDecision(False, "ticket_intent", "low"), live=False)
    assert t1 == "T-20261214-0001" and t2 == "T-20261214-0002"
    assert {t["ticket_id"]: t["status"] for t in store.list_tickets()} == {t1: "open", t2: "queued_noncritical"}
    store.assign(t1, "Omar")
    assert store.get(t1)["status"] == "assigned" and store.get(t1)["agent"] == "Omar"
    store.close(t1, "Reversal started")
    closed = store.get(t1)
    assert closed["status"] == "closed" and closed["resolution"] == "Reversal started" and closed["summary"] == "sum"
    assert [t["ticket_id"] for t in store.list_tickets("closed")] == [t1]
    assert closed["slots"]["order_number"] == "ORD-100045" and closed["customer"]["email"] == "sara.ali@gmail.com"
    with pytest.raises(KeyError):
        store.assign("T-20261214-0099", "Omar")
    with pytest.raises(ValueError):
        store.update(t1, status="lost")


def test_message_channel_tolerates_a_partial_last_line(store: TicketStore) -> None:
    tid = store.create_ticket(state_with_details(), live=True)
    a = store.post_message(tid, "user", "hello?")
    b = store.post_message(tid, "agent", "Hi Sara, I'm here.")
    path = store.messages_dir / f"{tid}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"seq": 2, "ts": "2026-12-14T11:0')                              # a writer mid-line
    msgs = store.read_messages(tid)
    assert [m["text"] for m in msgs] == ["hello?", "Hi Sara, I'm here."]
    assert [m["text"] for m in store.read_messages(tid, since_ts=a["ts"])] == ["Hi Sara, I'm here."]
    assert store.read_messages(tid, since_seq=b["seq"]) == []
    with (store.tickets_path).open("a", encoding="utf-8") as fh:
        fh.write('{"ticket_id": "T-2026')
    assert len(store.list_tickets()) == 1
    with pytest.raises(ValueError):
        store.read_messages("../../etc/passwd")
    with pytest.raises(ValueError):
        store.post_message(tid, "hacker", "x")


def test_agent_sorting_and_support_hours() -> None:
    tickets = [{"ticket_id": "a", "priority": "low", "created_at": "1"},
               {"ticket_id": "b", "priority": "high", "created_at": "3"},
               {"ticket_id": "c", "priority": "medium", "created_at": "0"},
               {"ticket_id": "d", "priority": "high", "created_at": "2"}]
    assert [t["ticket_id"] for t in sort_for_agent(tickets)] == ["d", "b", "c", "a"]
    company = load_company_info()
    assert within_support_hours(datetime(2026, 12, 14, 11, 0, tzinfo=CAIRO), company)           # Monday 11:00
    assert not within_support_hours(datetime(2026, 12, 14, 17, 0, tzinfo=CAIRO), company)       # closing time
    assert not within_support_hours(datetime(2026, 12, 18, 11, 0, tzinfo=CAIRO), company)       # Friday
    assert within_support_hours(datetime(2026, 12, 13, 7, 30, tzinfo=timezone.utc), company)    # Sunday 9:30 Cairo


# --- ticket summary ------------------------------------------------------------------------------------------

def test_build_ticket_summary_has_header_details_and_both_parts() -> None:
    s = state_with_details()
    text = build_ticket_summary(s, abstractive=False, extractive=lambda t, sl, k: "I was charged twice for ORD-100045!")
    lines = text.splitlines()
    assert lines[0] == "Customer: Sara Ali <sara.ali@gmail.com> (+201012345678) | verified"
    assert lines[1] == "Main issue: payment_issue (conf 0.93) | Priority: HIGH | Reason: frustration"
    assert lines[2] == ("Details: issue_description='charged twice'; order_number=ORD-100045; "
                        "payment_method=credit card")
    assert lines[3] == "Sentiment: frustration rising 0.20 -> 0.80"
    assert lines[-1] == "Key customer sentences: I was charged twice for ORD-100045!"
    assert "{{" not in text


def test_ticket_summary_without_details_and_with_the_real_extractive_summary() -> None:
    s = DialogueState(customer={"customer_name": None, "email": None, "phone": None, "verified": False})
    text = build_ticket_summary(s, abstractive=False, extractive=lambda t, sl, k: "")
    assert "unknown customer | not verified" in text and "Main issue: unclear" in text
    assert "Details: none collected" in text and "Sentiment: no data" in text and "(none)" in text
    boom = build_ticket_summary(s, extractive=lambda *a: 1 / 0)                     # R6: never blocks a handoff
    assert boom.endswith("Key customer sentences: (none)")


def test_frustration_trend() -> None:
    assert frustration_trend([]) == "no data"
    assert frustration_trend([0.3]) == "frustration steady at 0.30"
    assert frustration_trend([0.8, 0.2]) == "frustration falling 0.80 -> 0.20"
    assert frustration_trend([0.1, 0.9, 0.15]) == "frustration steady at 0.15 (peak 0.90)"


def test_ticket_snapshot_is_valid_json_per_line(store: TicketStore) -> None:
    store.create_ticket(state_with_details(), live=True)
    for line in store.tickets_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row["event"] == "created" and row["ticket_id"].startswith("T-2026")
