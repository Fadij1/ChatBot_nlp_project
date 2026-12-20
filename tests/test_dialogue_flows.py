"""End-to-end dialogue tests: the golden transcripts D1–D7 (spec §10) and the other policy paths.

Course topic: Chatbots — task-oriented dialogue management (frame-based slot
filling, confirmation, intent switching, ELIZA clarification, escalation to a
human). Spec §12 ``test_dialogue_flows``.

The fast tests run the real :class:`DialogueManager` with a deterministic NLU:
the real :class:`~chatbot.nlu.pipeline.NLU` facade (so the ``inform`` rule is
the production one) over a scripted intent classifier, the real regex /
expected-slot entity extractor (no tagger, no NER), and a scripted
frustration score; KB answers come from a stub; the mock backend never writes
its runtime files; tickets and sessions go to a temporary folder; the clock
is fixed on a Monday inside support hours. The ``slow`` tests replay D1–D7
with the real NLU (``--no-transformers`` profile).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from chatbot.backend.mock_api import MockBackend
from chatbot.config import load_config
from chatbot.dialogue import eliza
from chatbot.dialogue.manager import DialogueManager
from chatbot.dialogue.schema import DialogueSchema
from chatbot.dialogue.state import DialogueState
from chatbot.handoff.tickets import TicketStore
from chatbot.nlu.pipeline import NLU
from chatbot.nlu.sentiment import SentimentResult
from chatbot.response.engine import ResponseEngine

CAIRO = timezone(timedelta(hours=2))
MONDAY_11 = datetime(2026, 12, 14, 11, 0, tzinfo=CAIRO)        # inside support hours (Sun–Thu 9–17)
FRIDAY_11 = datetime(2026, 12, 18, 11, 0, tzinfo=CAIRO)        # outside


class FakeClock:
    def __init__(self, start: datetime = MONDAY_11) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


# --- the deterministic NLU ------------------------------------------------------------------------------

class StubPre:
    def process(self, text: str) -> SimpleNamespace:
        return SimpleNamespace(raw=text, cleaned=text, text_for_neural=text.lower(), content_tokens=text.lower().split())


class ScriptedClassifier:
    """``predict_one`` from a ``text -> (intent, confidence)`` table; unknown text is out of scope."""

    def __init__(self, script: dict[str, tuple[str, float]]) -> None:
        self.script = {k.lower(): v for k, v in script.items()}

    def predict_one(self, pre: Any) -> SimpleNamespace:
        intent, conf = self.script.get(str(pre.raw).lower(), ("out_of_scope", 0.30))
        is_oos = intent == "out_of_scope"
        return SimpleNamespace(intent=intent, confidence=conf, top_k=[(intent, conf)], is_oos=is_oos)


class ScriptedSentiment:
    def __init__(self, frustration: dict[str, float]) -> None:
        self.frustration = {k.lower(): v for k, v in frustration.items()}

    def score(self, text: str) -> SentimentResult:
        f = self.frustration.get(text.lower(), 0.05)
        return SentimentResult(f, 0.0, 0.0, 0.0, f, "stub")


@pytest.fixture(scope="module")
def extractor() -> Any:
    from chatbot.nlu.entity_extractor import EntityExtractor

    return EntityExtractor(copy.deepcopy(load_config()), tagger=None, use_ner=False)


def make_nlu(extractor: Any, script: dict[str, tuple[str, float]],
             frustration: dict[str, float] | None = None) -> NLU:
    cfg = copy.deepcopy(load_config())
    return NLU(cfg, StubPre(), ScriptedClassifier(script), extractor, ScriptedSentiment(frustration or {}))


# --- the KB stub ------------------------------------------------------------------------------------------

@dataclass
class StubAnswer:
    text: str
    answer_only: str


class StubKB:
    def __init__(self, answers: dict[str, str] | None = None) -> None:
        self.answers = {k.lower(): v for k, v in (answers or {}).items()}
        self.questions: list[str] = []

    def answer(self, question: str, intent: str | None = None) -> StubAnswer | None:
        self.questions.append(question)
        a = self.answers.get(question.lower())
        return StubAnswer(f"{a}\nSource: Stub Doc", a) if a else None


# --- the manager ------------------------------------------------------------------------------------------

ONBOARDING_SCRIPT: dict[str, tuple[str, float]] = {
    "skip": ("deny", 0.90), "no thanks bye": ("goodbye", 0.92), "no": ("deny", 0.97), "yes": ("affirm", 0.98),
    "thanks": ("thanks", 0.97), "bye": ("goodbye", 0.97),
}


@dataclass
class Bot:
    mgr: DialogueManager
    clock: FakeClock
    tickets: TicketStore
    kb: StubKB
    backend: MockBackend

    def start(self) -> tuple[DialogueState, list[str]]:
        return self.mgr.new_session()

    def say(self, state: DialogueState, text: str) -> list[str]:
        return self.mgr.respond(text, state)

    def run(self, state: DialogueState, turns: list[str]) -> list[list[str]]:
        return [self.say(state, t) for t in turns]

    def onboarded(self, name: str = "Sara Ali", email: str = "sara.ali@gmail.com", phone: str = "skip") -> DialogueState:
        state, _ = self.start()
        self.run(state, [name, email, phone])
        assert state.phase == "IDLE" and state.onboarded, state.transcript
        return state


@pytest.fixture()
def bot_factory(tmp_path: Any, extractor: Any) -> Any:
    def make(script: dict[str, tuple[str, float]] | None = None, frustration: dict[str, float] | None = None,
             kb: dict[str, str] | None = None, start: datetime = MONDAY_11) -> Bot:
        cfg = copy.deepcopy(load_config())
        clock = FakeClock(start)
        tickets = TicketStore(tmp_path / "handoff", cfg=cfg, clock=clock)
        stub_kb = StubKB(kb)
        backend = MockBackend(cfg, persist=False)
        engine = ResponseEngine(cfg, retriever=None, generator=None, seed=0)
        nlu = make_nlu(extractor, {**ONBOARDING_SCRIPT, **(script or {})}, frustration)
        mgr = DialogueManager(nlu, cfg, engine=engine, backend=backend, kbqa=stub_kb, tickets=tickets, clock=clock,
                              sessions_dir=tmp_path / "sessions", abstractive_summary=False,
                              extractive_summary=lambda t, s, k: "stub summary")
        return Bot(mgr, clock, tickets, stub_kb, backend)

    return make


def joined(replies: list[str]) -> str:
    return " ".join(replies)


# === D1–D7 (spec §10) ======================================================================================

def test_d1_track_order_with_onboarding_and_invalid_email(bot_factory: Any) -> None:
    bot = bot_factory({"where is my package": ("track_order", 0.97)})
    state, hello = bot.start()
    assert "Nova" in hello[0] and "name" in hello[0].lower() and state.phase == "ONBOARDING"
    r = bot.run(state, ["hey, I'm Sara Ali", "sara.ali@gmail", "sara.ali@gmail.com", "01012345678",
                        "where is my package", "100023", "no thanks bye"])
    assert "Sara" in r[0][0] and "email" in joined(r[0]).lower()
    assert "email" in joined(r[1]).lower() and state.slot_attempts == {}            # re-asked, then accepted
    assert state.customer["email"] == "sara.ali@gmail.com" and state.customer["verified"] is True
    assert "phone" in joined(r[2]).lower() and "skip" in joined(r[2]).lower()
    assert state.customer["phone"] == "+201012345678"
    assert r[3][-1].endswith("?") and "today" in joined(r[3])
    assert "order number" in joined(r[4]).lower() and "ORD-123456" in joined(r[4])
    assert "ORD-100023" in joined(r[5]) and "NovaBuds 2" in joined(r[5]) and "shipped" in joined(r[5])
    assert "18 Dec 2026" in joined(r[5]) and "anything else" in joined(r[5]).lower()
    assert state.phase == "CLOSED" and "Sara" in joined(r[6])
    assert state.outcome() == "resolved_by_bot"
    assert [e["action"] for e in state.events if e["type"] == "backend"] == ["get_order_status"]
    assert all("{" not in m for turn in r for m in turn)


def test_d2_cancel_with_order_in_request_and_confirmation(bot_factory: Any) -> None:
    bot = bot_factory({"i need to cancel order ord-100031 please": ("cancel_order", 0.96)})
    state = bot.onboarded()
    r1 = bot.say(state, "I need to cancel order ORD-100031 please")
    assert state.phase == "CONFIRMING" and "ORD-100031" in joined(r1) and "(yes/no)" in joined(r1)
    r2 = bot.say(state, "yes")
    assert "cancelled" in joined(r2) and "ORD-100031" in joined(r2)
    assert bot.backend.tables["orders"][[o["order_number"] for o in bot.backend.tables["orders"]].index(
        "ORD-100031")]["status"] == "cancelled"
    assert state.outcome() == "resolved_by_bot" and state.phase == "IDLE"


def test_d3_policy_question_answered_from_the_kb(bot_factory: Any) -> None:
    q = "how long do I have to send back a laptop I don't like?"
    answer = "You can return most products within 14 days of delivery."
    bot = bot_factory({q: ("check_refund_policy", 0.91)}, kb={q: answer})
    state = bot.onboarded("Omar Khaled", "omar.khaled@outlook.com")
    r = bot.say(state, q)
    assert answer in joined(r) and "Source:" in joined(r)
    assert bot.kb.questions == [q] and state.outcome() == "resolved_by_bot"


def test_d4_payment_issue_collects_details_then_hands_off(bot_factory: Any) -> None:
    first = "I was charged TWICE for my order this is ridiculous!!!"
    bot = bot_factory({first: ("payment_issue", 0.93)}, frustration={first: 0.95})
    state = bot.onboarded()
    r1 = bot.say(state, first)
    # frustration 0.95 > the one-turn threshold, but payment_issue always escalates: details first (D4)
    assert state.phase == "COLLECTING" and state.pending_slot == "order_number"
    assert state.slots["issue_description"] == first
    assert "sorry" in joined(r1).lower() or "frustrating" in joined(r1).lower()
    r2 = bot.say(state, "ORD-100045")
    assert state.pending_slot == "payment_method" and "pay" in joined(r2).lower()
    r3 = bot.say(state, "visa card")
    assert state.phase == "HANDOFF" and state.ticket_id and state.ticket_id in joined(r3)
    assert state.escalation_reason == "always_escalate_intent" and state.escalation_priority == "high"
    ticket = bot.tickets.get(state.ticket_id)
    assert ticket["status"] == "open" and ticket["live"] is True and ticket["priority"] == "high"
    assert ticket["slots"] == {"issue_description": first, "order_number": "ORD-100045",
                               "payment_method": "credit card"}
    assert "Sara Ali <sara.ali@gmail.com>" in ticket["summary"] and "order_number=ORD-100045" in ticket["summary"]
    assert "Key customer sentences: stub summary" in ticket["summary"]
    # the agent answers through the channel; the customer's messages are forwarded, the bot stays silent
    bot.tickets.assign(state.ticket_id, "Omar")
    bot.tickets.post_message(state.ticket_id, "agent", "Hi Sara, I can see the double charge on ORD-100045.")
    assert bot.say(state, "thank you!") == []
    msgs = bot.tickets.read_messages(state.ticket_id)
    assert [m["sender"] for m in msgs] == ["system", "agent", "user"] and msgs[-1]["text"] == "thank you!"
    assert state.outcome() == "handed_off"


def test_d5_intent_switch_mid_collection_and_resume(bot_factory: Any) -> None:
    q = "actually first, what payment methods do you accept?"
    answer = "We accept credit and debit cards, PayPal, Fawry, Apple Pay and cash on delivery."
    bot = bot_factory({"i want to change my shipping address": ("change_shipping_address", 0.95),
                       q: ("check_payment_methods", 0.94)}, kb={q: answer})
    state = bot.onboarded()
    r1 = bot.say(state, "I want to change my shipping address")
    assert state.pending_slot == "order_number" and "order" in joined(r1).lower()
    r2 = bot.say(state, q)
    assert r2[0].startswith(answer) or answer in r2[0]
    assert "back to changing your shipping address" in joined(r2) and "order" in r2[-1].lower()
    assert state.active_intent == "change_shipping_address" and state.pending_slot == "order_number"
    assert state.intent_stack == []
    bot.say(state, "ORD-100031")
    assert state.pending_slot == "new_address"
    r4 = bot.say(state, "25 Nile Street, Giza")
    assert state.phase == "CONFIRMING" and "25 Nile Street, Giza" in joined(r4)
    r5 = bot.say(state, "yes")
    assert "ORD-100031" in joined(r5) and state.outcome() == "resolved_by_bot"


def test_d6_repeated_fallback_goes_to_a_human(bot_factory: Any) -> None:
    bot = bot_factory()
    state = bot.onboarded()
    r1 = bot.say(state, "the thing with the stuff isn't working")
    text = joined(r1)
    assert "You said the thing with the stuff isn't working" in text
    assert "1) a technical issue" in text and "2) an order" in text and "3) your account" in text
    assert state.fallback_count == 1 and state.feedback_kind == "options"
    r2 = bot.say(state, "blah")
    assert state.phase == "HANDOFF" and state.escalation_reason == "repeated_fallback"
    assert "trouble" in joined(r2).lower() or "couldn't follow" in joined(r2).lower()


def test_d7_technical_issue_with_kb_tips_then_ticket(bot_factory: Any) -> None:
    msg = "my NovaBook Pro 14 keeps overheating"
    tips = "Keep the vents clear and update the BIOS from Settings > Update."
    bot = bot_factory({msg: ("technical_issue", 0.95)}, kb={msg: tips})
    state = bot.onboarded()
    r1 = bot.say(state, msg)
    assert tips in joined(r1) and "(yes/no)" in joined(r1) and state.feedback_kind == "kb_tips"
    assert state.slots == {"device_model": "NovaBook Pro 14", "issue_description": msg}
    r2 = bot.say(state, "no")
    assert state.ticket_id and state.ticket_id in joined(r2) and "technician" in joined(r2).lower()
    ticket = bot.tickets.get(state.ticket_id)
    assert ticket["status"] == "queued_noncritical" and ticket["live"] is False and ticket["priority"] == "low"
    assert state.feedback_kind == "offer_agent"
    r3 = bot.say(state, "no")
    assert state.ticket_id in joined(r3) and state.phase == "IDLE" and state.outcome() == "ticket_created"


# === other paths ==========================================================================================

def test_d7_accepting_the_technician_reuses_the_ticket_live(bot_factory: Any) -> None:
    msg = "my NovaBook Pro 14 keeps overheating"
    bot = bot_factory({msg: ("technical_issue", 0.95)}, kb={msg: "Keep the vents clear."})
    state = bot.onboarded()
    bot.run(state, [msg, "no"])
    tid = state.ticket_id
    bot.say(state, "yes")
    assert state.phase == "HANDOFF" and state.ticket_id == tid
    assert bot.tickets.get(tid)["status"] == "open" and len(bot.tickets.list_tickets()) == 1


def test_kb_tips_that_help_resolve_the_issue(bot_factory: Any) -> None:
    msg = "my NovaPhone X2 battery drains fast"
    bot = bot_factory({msg: ("technical_issue", 0.95)}, kb={msg: "Turn on battery saver."})
    state = bot.onboarded()
    bot.say(state, msg)
    r = bot.say(state, "yes")
    assert "glad" in joined(r).lower() and state.outcome() == "resolved_by_bot" and state.ticket_id is None


def test_request_in_the_first_message_is_resumed_after_onboarding(bot_factory: Any) -> None:
    first = "hi, can you tell me where my order ORD-100023 is? it's been a while"
    bot = bot_factory({first: ("track_order", 0.95)})
    state, _ = bot.start()
    r1 = bot.say(state, first)
    assert state.phase == "ONBOARDING" and state.intent_stack == ["track_order"] and "name" in joined(r1).lower()
    r = bot.run(state, ["Sara Ali", "sara.ali@gmail.com", "skip"])
    assert "about tracking your order" in joined(r[2]) and "ORD-100023" in joined(r[2])
    assert state.outcome() == "resolved_by_bot" and state.intent_stack == []


def test_explicit_request_first_asks_only_name_and_email(bot_factory: Any) -> None:
    first = "I want to talk to a real person right now"
    bot = bot_factory({first: ("contact_human_agent", 0.97)})
    state, _ = bot.start()
    r1 = bot.say(state, first)
    assert state.phase == "ONBOARDING" and state.onboarding_pending == ["customer_name", "email"]
    assert "name" in joined(r1).lower()
    bot.say(state, "Sara Ali")
    r3 = bot.say(state, "sara.ali@gmail.com")
    assert state.phase == "HANDOFF" and state.escalation_reason == "explicit_request" and state.customer["phone"] is None
    assert state.ticket_id in joined(r3)


def test_agent_command_and_restart_and_quit(bot_factory: Any) -> None:
    bot = bot_factory({"i want to cancel my order": ("cancel_order", 0.95)})
    state = bot.onboarded()
    bot.say(state, "I want to cancel my order")
    assert state.active_intent == "cancel_order"
    r = bot.say(state, "start over")
    assert state.active_intent is None and state.phase == "IDLE" and state.customer["customer_name"] == "Sara Ali"
    assert "start" in joined(r).lower()
    bot.say(state, "/agent")
    assert state.phase == "HANDOFF" and state.escalation_reason == "explicit_request"
    bot.say(state, "/quit")
    assert state.phase == "CLOSED"
    assert bot.tickets.read_messages(state.ticket_id)[-1]["text"] == "The customer left the chat."


def test_agent_wait_notice_once_and_handback_when_the_ticket_closes(bot_factory: Any) -> None:
    bot = bot_factory()
    state = bot.onboarded()
    bot.say(state, "/agent")
    assert bot.say(state, "hello?") == []
    bot.clock.advance(61)
    r = bot.say(state, "anyone there?")
    assert len(r) == 1 and "shortly" in r[0]
    bot.clock.advance(30)
    assert bot.say(state, "still waiting") == []                    # the notice is sent once
    bot.tickets.assign(state.ticket_id, "Omar")
    bot.tickets.close(state.ticket_id, "Refund issued")
    r = bot.say(state, "thanks")
    assert state.phase == "IDLE" and ("Nova is back" in joined(r) or "back with Nova" in joined(r))
    out = bot.mgr.end_handoff(DialogueState(phase="HANDOFF"), "done")
    assert "Nova" in out[0]


def test_off_hours_handoff_queues_the_ticket(bot_factory: Any) -> None:
    bot = bot_factory(start=FRIDAY_11)
    state = bot.onboarded()
    r = bot.say(state, "/agent")
    ticket = bot.tickets.get(state.ticket_id)
    assert ticket["status"] == "queued_noncritical" and ticket["live"] is False
    assert state.phase == "IDLE" and "Sunday to Thursday" in joined(r) and state.outcome() == "handed_off"


def test_slot_validation_fails_three_times(bot_factory: Any) -> None:
    bot = bot_factory({"where is my order": ("track_order", 0.96)})
    state = bot.onboarded()
    bot.say(state, "where is my order")
    r1 = bot.say(state, "it's the blue one")
    assert state.slot_attempts == {"order_number": 1} and "ORD-" in joined(r1)
    bot.say(state, "12345")
    r3 = bot.say(state, "I don't remember")
    assert state.phase == "HANDOFF" and state.escalation_reason == "slot_validation_failed"
    assert state.ticket_id in joined(r3)


def test_slot_answers_classified_as_social_still_count_as_attempts(bot_factory: Any) -> None:
    # D-070: "123" / "ORD-99" classified greeting / affirm used to be re-asked without counting, so the
    # 3-attempt handoff never came; a plain "ok" is still small talk and does not count
    bot = bot_factory({"track my order": ("track_order", 0.96), "ok": ("affirm", 0.90), "123": ("greeting", 0.34),
                       "ord-99": ("affirm", 0.53), "my order": ("place_order", 0.44)})
    state = bot.onboarded()
    bot.say(state, "track my order")
    bot.say(state, "ok")
    assert state.slot_attempts == {} and state.pending_slot == "order_number"
    bot.say(state, "123")
    bot.say(state, "ORD-99")
    assert state.slot_attempts == {"order_number": 2}
    bot.say(state, "my order")
    assert state.phase == "HANDOFF" and state.escalation_reason == "slot_validation_failed", state.transcript


def test_backend_not_found_counts_an_attempt_and_reasks(bot_factory: Any) -> None:
    bot = bot_factory({"track order ord-999999": ("track_order", 0.97)})
    state = bot.onboarded()
    r = bot.say(state, "track order ORD-999999")
    assert "couldn't find" in joined(r).lower() or "can't see" in joined(r).lower()
    assert state.pending_slot == "order_number" and state.slot_attempts == {"order_number": 1}
    bot.say(state, "ORD-100023")
    assert state.outcome() == "resolved_by_bot"


def test_other_customers_orders_are_not_shown(bot_factory: Any) -> None:
    bot = bot_factory({"where is ord-100023": ("track_order", 0.97)})
    state = bot.onboarded("Omar Khaled", "omar.khaled@outlook.com")
    r = bot.say(state, "where is ORD-100023")
    assert "NovaBuds" not in joined(r) and state.pending_slot == "order_number"


def test_backend_not_allowed_then_deny_escalates(bot_factory: Any) -> None:
    bot = bot_factory({"cancel order ord-100023": ("cancel_order", 0.97)})
    state = bot.onboarded()
    bot.say(state, "cancel order ORD-100023")
    r = bot.say(state, "yes")                                       # ORD-100023 is already shipped
    assert "shipped" in joined(r) and state.feedback_kind == "backend_alternative"
    bot.say(state, "no")
    assert state.phase == "HANDOFF" and state.escalation_reason == "backend_not_allowed"


def test_confirmation_denied_then_changed(bot_factory: Any) -> None:
    bot = bot_factory({"cancel order ord-100023": ("cancel_order", 0.97)})
    state = bot.onboarded()
    bot.say(state, "cancel order ORD-100023")
    r = bot.say(state, "no")
    assert state.phase == "CONFIRMING" and "change" in joined(r).lower()
    r = bot.say(state, "ORD-100031")
    assert state.slots["order_number"] == "ORD-100031" and "ORD-100031" in joined(r)
    bot.say(state, "yes")
    assert state.outcome() == "resolved_by_bot"
    bot.say(state, "cancel order ORD-100023")
    bot.say(state, "no")
    r = bot.say(state, "no")
    assert state.phase == "IDLE" and state.active_intent is None and "anything else" in joined(r).lower()


def test_low_confidence_sensitive_intent_is_clarified_then_escalated(bot_factory: Any) -> None:
    bot = bot_factory({"what about my order money": ("get_refund", 0.45),
                       "the money for my order": ("get_refund", 0.50)})
    state = bot.onboarded()
    r = bot.say(state, "what about my order money")
    assert "refund" in joined(r) and state.feedback_kind == "clarify_intent"
    bot.say(state, "no")
    assert state.clarify_denials == 1 and state.phase == "IDLE"
    bot.say(state, "the money for my order")
    bot.say(state, "no")
    assert state.phase == "HANDOFF" and state.escalation_reason == "low_confidence_sensitive"
    assert state.escalation_priority == "low"


def test_frustration_over_two_turns_escalates_with_apology(bot_factory: Any) -> None:
    a, b = "this is taking forever", "seriously this is so annoying"
    bot = bot_factory({a: ("track_order", 0.9), b: ("out_of_scope", 0.4)}, frustration={a: 0.8, b: 0.8})
    state = bot.onboarded()
    bot.say(state, a)
    r = bot.say(state, b)
    assert state.phase == "HANDOFF" and state.escalation_reason == "frustration"
    assert state.escalation_priority == "high" and ("sorry" in joined(r).lower() or "frustrating" in joined(r).lower())


def test_eliza_option_choice_starts_the_technical_flow(bot_factory: Any) -> None:
    bot = bot_factory()
    state = bot.onboarded()
    bot.say(state, "my laptop is broken")
    bot.say(state, "1")
    assert state.active_intent == "technical_issue" and state.fallback_count == 0
    assert state.slots.get("issue_description") == "my laptop is broken" and state.pending_slot == "device_model"


def test_goodbye_asks_anything_else_once(bot_factory: Any) -> None:
    bot = bot_factory()
    state = bot.onboarded()
    r = bot.say(state, "bye")
    assert state.phase == "IDLE" and "anything else" in joined(r).lower()
    bot.say(state, "bye")
    assert state.phase == "CLOSED"
    r = bot.say(state, "hello again")
    assert state.phase == "CLOSED" and r


def test_ticket_intent_creates_a_non_urgent_ticket(bot_factory: Any) -> None:
    req = "I want a refund for order ORD-100023"
    bot = bot_factory({req: ("get_refund", 0.95)})
    state = bot.onboarded()
    r1 = bot.say(state, req)
    assert state.pending_slot == "refund_reason" and "reason" in joined(r1).lower()
    r2 = bot.say(state, "the earbuds keep disconnecting from my phone")
    ticket = bot.tickets.get(state.ticket_id)
    assert ticket["status"] == "queued_noncritical" and ticket["intent"] == "get_refund"
    assert state.ticket_id in joined(r2) and state.outcome() == "ticket_created"


def test_newsletter_unsubscribe_uses_the_customer_email(bot_factory: Any) -> None:
    bot = bot_factory({"please unsubscribe me from the newsletter": ("newsletter_subscription", 0.95)})
    state = bot.onboarded()
    r = bot.say(state, "please unsubscribe me from the newsletter")
    assert "unsubscribe" in joined(r) and "sara.ali@gmail.com" in joined(r)
    r = bot.say(state, "yes")
    assert "unsubscribed from" in joined(r)


def test_internal_error_escalates_and_never_crashes(bot_factory: Any) -> None:
    bot = bot_factory({"where is my order": ("track_order", 0.96)})
    state = bot.onboarded()

    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("backend exploded")

    bot.mgr._advance = boom                                        # type: ignore[method-assign]
    r = bot.say(state, "where is my order")
    assert "something went wrong" in joined(r).lower()
    assert state.phase == "HANDOFF" and state.escalation_reason == "internal_error"


def test_state_is_persisted_after_every_turn(bot_factory: Any, tmp_path: Any) -> None:
    bot = bot_factory()
    state = bot.onboarded()
    path = tmp_path / "sessions" / f"{state.session_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["customer"]["email"] == "sara.ali@gmail.com" and data["phase"] == "IDLE"
    again = DialogueState.load(state.session_id, tmp_path / "sessions")
    assert again.to_json() == state.to_json() and isinstance(again.intent_history[0], tuple)
    roles = [t["role"] for t in again.transcript]
    assert roles[0] == "bot" and roles.count("user") == 3


def test_delivery_question_about_my_order_gives_its_status(bot_factory: Any) -> None:
    q = "when will my package arrive"
    bot = bot_factory({q: ("delivery_period", 0.9), "how long does delivery take": ("delivery_period", 0.9)},
                      kb={q: "Delivery takes 2-5 business days in Egypt.",
                          "how long does delivery take": "Delivery takes 2-5 business days in Egypt."})
    state = bot.onboarded()
    r = bot.say(state, q)
    assert state.pending_slot == "order_number" and "skip" in joined(r)
    r = bot.say(state, "ORD-100023")
    assert "NovaBuds 2" in joined(r) and [e["action"] for e in state.events if e["type"] == "backend"] == \
        ["get_order_status"]
    bot.say(state, q)
    r = bot.say(state, "skip")
    assert "2-5 business days" in joined(r)
    r = bot.say(state, "how long does delivery take")                 # not about an own order: KB directly
    assert "2-5 business days" in joined(r) and state.pending_slot is None


def test_unsure_question_is_tried_on_the_kb_first(bot_factory: Any) -> None:
    q = "can I still send back the laptop?"
    bot = bot_factory({q: ("review", 0.54)}, kb={q: "You can return most products within 14 days."})
    state = bot.onboarded()
    r = bot.say(state, q)
    assert "14 days" in joined(r) and state.active_intent is None and state.outcome() == "resolved_by_bot"
    sure = bot_factory({q: ("review", 0.95)}, kb={q: "You can return most products within 14 days."})
    state = sure.onboarded()
    sure.say(state, q)
    assert state.outcome() == "ticket_created" and state.events[-1]["intent"] == "review"   # followed


def test_generator_guardrail_classifier_is_wired(bot_factory: Any) -> None:
    bot = bot_factory()
    assert bot.mgr.engine.intent_classifier == bot.mgr.nlu.classify


def test_no_braces_in_any_reply_of_the_flows(bot_factory: Any) -> None:
    bot = bot_factory({"i need to cancel order ord-100031 please": ("cancel_order", 0.96),
                       "where is my package": ("track_order", 0.97)})
    state = bot.onboarded()
    replies = bot.run(state, ["where is my package", "ORD-100023", "I need to cancel order ORD-100031 please",
                              "yes", "thanks", "bye"])
    assert all("{" not in m and "}" not in m for turn in replies for m in turn)


# === module-level units ===================================================================================

def test_schema_loads_every_intent() -> None:
    schema = DialogueSchema.load()
    assert len(schema.intents) == 35 and schema.type_of("track_order") == "ACTION"
    assert schema.spec("technical_issue").kb_tips_first and schema.spec("recover_password").uses_customer_email
    assert schema.is_meta("greeting") and not schema.is_task("greeting") and schema.is_free_text("issue_description")
    assert schema.label("change_shipping_address") == "changing your shipping address"
    assert all(i in schema.intents for i in ("contact_human_agent", "complaint", "payment_issue", "warranty_claim"))


def test_state_json_round_trip_and_outcome() -> None:
    s = DialogueState()
    s.intent_history.append(("track_order", 0.9))
    s.add_event("ticket", "t", ticket_id="T-20261214-0001")
    back = DialogueState.from_json(json.loads(json.dumps(s.to_json())))
    assert back.intent_history == [("track_order", 0.9)] and back.outcome() == "ticket_created"
    with pytest.raises(ValueError):
        DialogueState.from_json({**s.to_json(), "phase": "NOPE"})


def test_eliza_reflection_and_patterns() -> None:
    assert eliza.reflect("my laptop and I am sad") == "your laptop and you are sad"
    assert eliza.echo("I need help with my order!") == "you need help with your order"
    assert eliza.echo("I'm locked out") == "you are locked out"
    assert eliza.echo("My screen is cracked.") == "your screen is cracked"
    assert eliza.echo("I can't log in") == "you can't log in"
    assert eliza.echo("ORD-100023 never came") == "ORD-100023 never came"
    assert eliza.echo(" ".join(["word"] * 30), max_words=5).endswith("...")
    q = eliza.clarify("my laptop is broken")
    assert q.startswith("I'm not sure I understood. You said your laptop is broken") and q.endswith("account?")
    assert [eliza.match_option(x) for x in ("2", "the first one", "account", "blah", "order and account")] == \
        [2, 1, 3, None, None]


# === slow: the golden dialogues with the real NLU =========================================================

@pytest.fixture(scope="module", params=["production", "no_transformers"])
def real_nlu(request: Any) -> Any:
    """The production NLU (GPU profile when CUDA is there) and the ``--no-transformers`` one."""
    try:
        return NLU.load(no_transformers=request.param == "no_transformers")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"trained models missing ({exc})")


# Classifier errors on golden messages (measured, DECISIONS D-066): the dialogue policy is right, the
# predicted intent is not. Reported as expected failures, never "fixed" by tuning on these dialogues.
KNOWN_NLU_ERRORS = {
    ("production", "D4"): "first message predicted get_refund (0.49): a clarifying question instead of payment_issue",
    ("production", "D6"): "the vague message is predicted technical_issue (0.73), not out of scope",
    ("no_transformers", "D4"): "first message predicted check_cancellation_fee (0.42) with frustration 0.91: an "
                               "immediate frustration handoff before the order details are collected (D-067)",
}


@pytest.mark.slow
@pytest.mark.parametrize("turns, expect", [
    (["hey, I'm Sara Ali", "sara.ali@gmail", "sara.ali@gmail.com", "01012345678", "where is my package", "100023",
      "no thanks bye"], {"outcome": "resolved_by_bot", "action": "get_order_status", "phase": "CLOSED"}),
    (["Sara Ali", "sara.ali@gmail.com", "skip", "I need to cancel order ORD-100031 please", "yes"],
     {"outcome": "resolved_by_bot", "action": "cancel_order"}),
    (["Sara Ali", "sara.ali@gmail.com", "skip", "I was charged TWICE for my order this is ridiculous!!!",
      "ORD-100045", "visa card"], {"outcome": "handed_off", "phase": "HANDOFF", "reason": "always_escalate_intent"}),
    (["Sara Ali", "sara.ali@gmail.com", "skip", "I want to change my shipping address",
      "actually first, what payment methods do you accept?"], {"active": "change_shipping_address"}),
    (["Sara Ali", "sara.ali@gmail.com", "skip", "the thing with the stuff isn't working", "blah"],
     {"outcome": "handed_off", "reason": "repeated_fallback"}),
    (["Sara Ali", "sara.ali@gmail.com", "skip", "my NovaBook Pro 14 keeps overheating", "no", "no"],
     {"outcome": "ticket_created"}),
], ids=["D1", "D2", "D4", "D5", "D6", "D7"])
def test_golden_dialogues_with_the_real_nlu(real_nlu: Any, tmp_path: Any, turns: list[str],
                                            expect: dict[str, str], request: Any) -> None:
    profile, dialogue = request.node.callspec.id.split("-")[:2]
    known = KNOWN_NLU_ERRORS.get((profile, dialogue))
    try:
        _replay_golden(real_nlu, tmp_path, turns, expect)
    except AssertionError:
        if known:
            pytest.xfail(known)
        raise


def _replay_golden(real_nlu: Any, tmp_path: Any, turns: list[str], expect: dict[str, str]) -> None:
    cfg = copy.deepcopy(load_config())
    clock = FakeClock()
    mgr = DialogueManager(real_nlu, cfg, engine=ResponseEngine(cfg, generator=None, seed=0),
                          backend=MockBackend(cfg, persist=False), tickets=TicketStore(tmp_path, cfg=cfg, clock=clock),
                          clock=clock, sessions_dir=None, abstractive_summary=False)
    state, _ = mgr.new_session()
    replies = [mgr.respond(t, state) for t in turns]
    assert all("{" not in m for turn in replies for m in turn)
    if "outcome" in expect:
        assert state.outcome() == expect["outcome"], state.transcript
    if "action" in expect:
        assert expect["action"] in [e.get("action") for e in state.events], state.events
    if "phase" in expect:
        assert state.phase == expect["phase"], state.transcript
    if "reason" in expect:
        assert state.escalation_reason == expect["reason"], state.transcript
    if "active" in expect:
        assert state.active_intent == expect["active"] and state.pending_slot == "order_number", state.transcript


@pytest.mark.slow
def test_golden_d3_with_the_real_nlu_and_kb(real_nlu: Any, tmp_path: Any) -> None:
    cfg = copy.deepcopy(load_config())
    clock = FakeClock()
    mgr = DialogueManager(real_nlu, cfg, engine=ResponseEngine(cfg, generator=None, seed=0),
                          backend=MockBackend(cfg, persist=False), tickets=TicketStore(tmp_path, cfg=cfg, clock=clock),
                          clock=clock, sessions_dir=None, abstractive_summary=False)
    state, _ = mgr.new_session()
    for t in ["Omar Khaled", "omar.khaled@outlook.com", "skip"]:
        mgr.respond(t, state)
    r = mgr.respond("how long do I have to send back a laptop I don't like?", state)
    assert "14 days" in " ".join(r) and state.outcome() == "resolved_by_bot", state.transcript
