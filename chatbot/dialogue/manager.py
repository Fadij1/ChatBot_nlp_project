"""Dialogue manager: the bot's turn-by-turn policy (a finite-state machine over phases).

Course topic: Chatbots — task-oriented dialogue management: a frame-based
(slot-filling) state machine with onboarding, slot collection, confirmation,
intent switching with a stack of interrupted tasks, ELIZA-style clarification
and escalation to a human agent. Spec §7.11 ``manager.py`` and §7.12.

:meth:`DialogueManager.handle` ``(nlu, state) -> list[str]`` runs the spec's
policy steps in this exact order:

0. record the user turn (transcript, frustration and intent histories);
1. global commands: ``/restart`` or "start over" (keep the customer),
   ``/quit`` or phase CLOSED (goodbye), ``/agent`` (= contact_human_agent);
2. phase HANDOFF: forward the message to the ticket channel and stay silent,
   except a one-time "An agent will be with you shortly" after
   ``dialogue.agent_wait_notice_sec`` without an agent (a closed ticket hands
   the conversation back to the bot first). Between customer messages the
   customer CLI's polling thread calls :meth:`DialogueManager.poll_handoff`:
   agent messages, the wait notice, and the hand-back when the agent closes;
3. :class:`~chatbot.handoff.escalation.EscalationPolicy`: an explicit request
   or high frustration apologises, asks for the missing name / e-mail only,
   then hands off; rule 6 asks its clarifying question;
4. ONBOARDING: name, e-mail (checked against the accounts: ``verified`` and
   the stored name), optional phone ("skip"); a request in the first messages
   is remembered on ``intent_stack`` and resumed afterwards;
5. CONFIRMING: yes -> backend action; no -> "what should I change?" (a new
   value or a slot name re-opens it, "cancel" drops the request); a clear
   different intent -> switch. (AWAITING_FEEDBACK answers the other open
   yes/no questions: KB tips, agent offer, backend alternative, rule-6
   clarification, ELIZA options);
6. COLLECTING: (a) fill every valid slot of the active intent, in any order;
   (b) an invalid answer counts an attempt (max -> escalate
   ``slot_validation_failed``) and re-asks with the validator's message; a
   social reply ("hi", "ok") is re-asked without counting, unless it holds a
   digit or an invalid value for the awaited slot ("123", "ORD-99" classified
   as greeting / affirm are failed attempts, D-070);
   (c) a clear different intent (>= ``switch_intent_confidence``, not META,
   not ``inform``) pushes the active one on the stack ("I'll come back to
   ..."); (d) all required slots -> execute by type: INFO (KB QA, else the
   retrieved Bitext response), ACTION (confirm if needed, mock backend;
   not_found re-asks and counts an attempt, not_allowed explains and offers an
   alternative), TICKET (non-urgent ticket; technical_issue gives KB tips
   first), ESCALATE (collects the optional slots too, asked once, so the
   agent has everything, then live handoff); (e) else ask the next slot;
7. IDLE: greeting / thanks / goodbye (goodbye closes after one "anything
   else?"); out-of-scope -> ``fallback_count`` + 1, KB QA on the raw question,
   else an ELIZA clarification with 3 numbered options (``eliza.py``), and
   ``repeated_fallback`` at the limit; otherwise start the predicted intent
   with slots pre-filled from the message and the customer profile;
8. after an intent: resume the stacked one ("Now, back to ..."), else
   "Is there anything else I can help you with?";
9. personalise (first name, at most every 3 bot turns), record the bot
   turns, persist the state (atomic JSON in ``paths.sessions``).

The whole turn is wrapped in try/except: an exception replies "Sorry,
something went wrong on my side. Let me connect you with a colleague." and
escalates with reason ``internal_error`` (spec §11, rule R6).

Design choices beyond the spec's text (DECISIONS D-064): a free-text slot
(issue description, refund reason, ...) is taken from the request itself when
it says more than the request words ("I was charged TWICE for my order" ->
issue_description); while the bot waits for a free-text answer the message is
that answer, never an intent switch; the frustration rule waits while an
always-escalate intent collects its details (D4). Two KB / order rules
(D-065): a question whose predicted intent is not INFO and below
``switch_intent_confidence`` is first tried on the KB (as step 7 does for
out-of-scope messages); a ``delivery_period`` question about the customer's
own order ("where is my package") asks for the optional order number and
reports that order's status ("skip" gives the KB answer).

GPU runtime (P-G5): :meth:`DialogueManager.warm_up` loads the KB QA and the
retriever before the first message; a CUDA failure in the KB QA or the
response engine moves every registered model to the CPU and retries once
(``hw.with_cpu_fallback``), and one that reaches the turn-level handler
still moves them, so the next turns run on the CPU.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Any, Callable, Mapping

from chatbot import hw
from chatbot.dialogue import eliza
from chatbot.dialogue.schema import DialogueSchema, IntentSpec
from chatbot.dialogue.state import DialogueState
from chatbot.dialogue.validators import content_tokens, validate
from chatbot.handoff.escalation import (HIGH_PRIORITY_INTENTS, EscalationDecision, EscalationPolicy, is_affirm,
                                        is_deny)
from chatbot.handoff.tickets import TicketStore, company_timezone, within_support_hours

logger = logging.getLogger(__name__)

INFORM = "inform"
RESTART_RE = re.compile(r"^\s*/restart\b|\bstart over\b", re.IGNORECASE)
QUIT_RE = re.compile(r"^\s*/quit\b", re.IGNORECASE)
AGENT_CMD_RE = re.compile(r"^\s*/agent\b", re.IGNORECASE)
CANCEL_RE = re.compile(r"^\W*(?:cancel|stop|never ?mind|forget (?:it|that)|drop it)\W*$|"
                       r"\b(?:cancel (?:that|this|it|the request)|never ?mind|forget (?:it|that))\b", re.IGNORECASE)
WARM_UP_QUESTION = "how long does delivery take"
WARM_UP_INTENT = "delivery_options"
SKIP_RE = re.compile(r"^\W*(?:skip|no|none|nope|no thanks?|n/?a|not now|i don'?t have (?:it|one)|"
                     r"i'?d rather not|prefer not(?: to)?|don'?t know|i don'?t know|no idea|later)\W*$", re.IGNORECASE)
NAME_PREFIX_RE = re.compile(r"^\W*(?:(?:hi|hey|hello|hiya)\W+)?(?:i'?m|i am|my name is|my name'?s|this is|it'?s|"
                            r"name'?s|call me|me)\s+", re.IGNORECASE)
NOT_NAMES = frozenset({"hi", "hello", "hey", "yes", "no", "ok", "okay", "thanks", "thank you", "bye", "skip", "help",
                       "agent", "human", "sure", "nope", "yeah", "please"})
NEGATIVE_FEEDBACK_RE = re.compile(r"\b(?:didn'?t|did not|doesn'?t|does not|not)\s+(?:really\s+)?"
                                  r"(?:help|work|solve|fix)|\bstill\b", re.IGNORECASE)
SLOT_WORDS: dict[str, re.Pattern[str]] = {
    "order_number": re.compile(r"\border\b", re.IGNORECASE),
    "new_address": re.compile(r"\baddress\b", re.IGNORECASE),
    "invoice_number": re.compile(r"\binvoice\b", re.IGNORECASE),
    "device_model": re.compile(r"\b(?:device|model|product)\b", re.IGNORECASE),
    "serial_number": re.compile(r"\bserial\b", re.IGNORECASE),
}
# words that only say WHAT the request is, not what happened ("I want to make a complaint")
REQUEST_WORDS = frozenset("""want need like would make file lodge submit raise open report help please hi hello
    complaint complain complaining problem problems issue issues trouble refund refunds reimbursement money back
    request review feedback leave write change changes modify edit update order orders purchase account register
    registration registering sign signup error technical support device warranty claim payment charge
    something someone thing things get give tell know""".split())
CLARIFY_QUESTIONS: dict[str, str] = {
    "cancel_order": "to cancel an order", "get_refund": "to request a refund",
    "delete_account": "to delete your account", "payment_issue": "help with a payment problem",
}
OPTION_INTENTS = {1: "technical_issue"}
ORDER_ACTIONS = frozenset({"get_order_status", "cancel_order", "update_address", "get_invoice_info",
                           "send_invoice"})       # "not found" re-asks the order number (not for refunds)
BYE_RE = re.compile(r"\b(?:bye|goodbye|good bye|see you|that'?s all|that is all|nothing else)\b", re.IGNORECASE)
SOCIAL_INTENTS = frozenset({"greeting", "thanks", "goodbye", "affirm", "deny"})
SLOT_ATTEMPT_RE = re.compile(r"\d")      # a reply with a digit is an attempt at the awaited value, not small talk
SHORT_MESSAGE_WORDS = 6
OWN_ORDER_RE = re.compile(r"\b(?:my|our)\s+(?:\w+\s+)?(?:order|package|parcel|delivery|shipment|purchase|item)s?\b",
                          re.IGNORECASE)
QUESTION_RE = re.compile(r"\?\s*$|^\W*(?:how|what|when|where|which|who|why|can|could|do|does|did|is|are|will|"
                         r"would|should|may)\b", re.IGNORECASE)
UNSUBSCRIBE_RE = re.compile(r"\b(?:un-?subscribe|stop|opt[ -]?out|remove me|no more|cancel)\b", re.IGNORECASE)


def _fmt_date(value: Any) -> str:
    """"2026-12-18" -> "18 Dec 2026" (anything else unchanged)."""
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").strftime("%d %b %Y").lstrip("0")
    except (TypeError, ValueError):
        return str(value)


class DialogueManager:
    """The dialogue policy (see module docstring). Components are injected; defaults load the real ones."""

    def __init__(self, nlu: Any = None, cfg: dict[str, Any] | None = None, engine: Any = None, backend: Any = None,
                 kbqa: Any = "auto", tickets: Any = None, policy: EscalationPolicy | None = None,
                 schema: DialogueSchema | None = None, clock: Callable[[], datetime] | None = None,
                 company: Mapping[str, Any] | None = None, sessions_dir: Any = "auto",
                 abstractive_summary: bool | None = None, extractive_summary: Any = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        if company is None:
            from chatbot.config import load_company_info

            company = load_company_info()
        self.company = company
        self.schema = schema or DialogueSchema.load()
        self.policy = policy or EscalationPolicy(cfg, self.schema)
        self.nlu = nlu
        if engine is None:
            from chatbot.response.engine import ResponseEngine

            engine = ResponseEngine(cfg, company=company)
        self.engine = engine
        if nlu is not None and hasattr(nlu, "classify") and hasattr(engine, "set_intent_classifier"):
            engine.set_intent_classifier(nlu.classify)        # guardrail 5 of the generator (P-G4 carry-over)
        hw.register_for_cpu_fallback(engine)                  # P-G5: its models move to the CPU on a CUDA failure
        if backend is None:
            from chatbot.backend.mock_api import MockBackend

            backend = MockBackend(cfg)
        self.backend = backend
        self._kbqa = kbqa
        self.clock = clock or (lambda: datetime.now(company_timezone(company)))
        self.tickets = tickets or TicketStore(cfg=cfg, clock=self.clock)
        dc = cfg.get("dialogue", {})
        self.wait_notice_sec = float(dc.get("agent_wait_notice_sec", 60))
        self.echo_words = int(dc.get("eliza_echo_max_words", 15))
        self.kb_fallback_min_words = int(dc.get("kb_fallback_min_words", 3))
        self.free_text_min_words = int(dc.get("free_text_min_request_words", 2))
        self.switch_confidence = float(cfg.get("intent", {}).get("switch_intent_confidence", 0.8))
        self.max_attempts = int(cfg.get("slots", {}).get("max_attempts_per_slot", 3))
        self.ignore_support_hours = bool(cfg.get("handoff", {}).get("ignore_support_hours", False))
        if sessions_dir == "auto":
            from chatbot.config import get_path

            sessions_dir = get_path("sessions", cfg) if dc.get("persist_sessions", True) else None
        self.sessions_dir = sessions_dir
        if abstractive_summary is None:
            abstractive_summary = cfg.get("hardware", {}).get("profile") == "gpu" and self._cuda()
        self.abstractive_summary = bool(abstractive_summary)
        self.extractive_summary = extractive_summary

    @staticmethod
    def _cuda() -> bool:
        try:
            from chatbot import hw

            return bool(hw.cuda_available())
        except Exception:  # noqa: BLE001
            return False

    @property
    def kbqa(self) -> Any:
        """The KB question answerer, loaded on first use (None when unavailable: R6)."""
        if self._kbqa == "auto":
            try:
                from chatbot.qa.kb_qa import KBQA

                self._kbqa = KBQA(self.cfg)
                hw.register_for_cpu_fallback(self._kbqa)
            except Exception as exc:  # noqa: BLE001
                logger.warning("KB QA unavailable (%s): INFO intents use the retrieved responses", exc)
                self._kbqa = None
        return self._kbqa

    def warm_up(self) -> float:
        """Load and exercise the KB QA and the response retriever once, outside any session (P-G5).

        Their models (bi-encoder, cross-encoder, reader, retrieval encoder) load lazily; without this the
        first question of a chat pays for it. The generator and the abstractive summarizer stay lazy
        (spec §18.10). Never raises; returns the time taken in ms.
        """
        import time

        t0 = time.perf_counter()
        try:
            kb = self.kbqa
            if kb is not None:
                hw.with_cpu_fallback(kb.answer, WARM_UP_QUESTION, WARM_UP_INTENT)
        except Exception as exc:  # noqa: BLE001
            logger.warning("KB QA warm-up failed (%s)", exc)
        try:
            retriever = getattr(self.engine, "retriever", None)
            if retriever is not None and retriever.has_intent(WARM_UP_INTENT):
                hw.with_cpu_fallback(retriever.best_response, WARM_UP_INTENT, WARM_UP_QUESTION)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Response retriever warm-up failed (%s)", exc)
        return (time.perf_counter() - t0) * 1000.0

    # === public API ======================================================================================
    def new_session(self, session_id: str | None = None) -> tuple[DialogueState, list[str]]:
        """A fresh state in phase ONBOARDING and the welcome message (already recorded and persisted)."""
        state = DialogueState(**({"session_id": session_id} if session_id else {}))
        state.created_at = state.updated_at = self._now()
        out = [self._render("welcome")]
        self._finish_turn(state, out)
        return state, out

    def expected_slot(self, state: DialogueState) -> str | None:
        """The slot the bot is waiting for (passed to the NLU's ``inform`` rule)."""
        if state.phase == "ONBOARDING" and state.onboarding_pending:
            return state.onboarding_pending[0]
        return state.pending_slot if state.phase == "COLLECTING" else None

    def respond(self, text: str, state: DialogueState) -> list[str]:
        """Parse ``text`` with the NLU and run :meth:`handle`."""
        if self.nlu is None:
            raise RuntimeError("DialogueManager.respond needs an NLU (use handle() with a parsed NLUResult)")
        try:
            nlu = self.nlu.parse(text, expected_slot=self.expected_slot(state), active_intent=state.active_intent)
        except Exception:  # noqa: BLE001 - R6: the turn still gets a reply
            logger.exception("NLU failed")
            nlu = _empty_nlu(text)
        return self.handle(nlu, state)

    def handle(self, nlu: Any, state: DialogueState) -> list[str]:
        """One customer turn (policy steps 0–9 of the module docstring)."""
        out: list[str] = []
        try:
            self._record_user(nlu, state)                      # step 0
            self._turn(nlu, state, out)                        # steps 1–8
        except Exception as exc:  # noqa: BLE001 - spec §11: never crash, escalate instead
            logger.exception("Dialogue turn failed (session %s)", state.session_id)
            hw.recover_from_cuda_failure(exc)                  # a CUDA failure: the next turns run on the CPU
            out = self._internal_error(state)
        self._finish_turn(state, out)                          # step 9
        return out

    def handoff_status(self, state: DialogueState) -> dict[str, Any] | None:
        """The live ticket of a session in HANDOFF (None otherwise)."""
        if state.phase != "HANDOFF" or not state.ticket_id:
            return None
        return self.tickets.get(state.ticket_id)

    def end_handoff(self, state: DialogueState, resolution: str | None = None) -> list[str]:
        """The agent closed the ticket: back to the bot ("Nova is back. Anything else?"), recorded and saved."""
        self._back_from_handoff(state, resolution)
        out = [self._render("handoff_resumed")]
        self._finish_turn(state, out)
        return out

    def poll_handoff(self, state: DialogueState) -> list[dict[str, Any]]:
        """One poll of the live channel, for the customer CLI's background thread (spec §7.12).

        Returns the new agent / system messages (also recorded in the transcript, with roles
        ``agent`` / ``system``), the one-time wait notice once ``dialogue.agent_wait_notice_sec`` passed
        without an agent, and — when the agent closed the ticket — the bot's hand-back ("Nova is back.
        Anything else?"). Each item is ``{"sender": "agent" | "system" | "bot", "text", "agent"}``.
        The last message read is kept in ``state.context["handoff_seq"]``, so a resumed session does not
        replay the channel. The ticket is read before the messages: the store posts the closing note
        before it marks the ticket closed, so a closed ticket's note is always delivered.
        """
        if state.phase != "HANDOFF" or not state.ticket_id:
            return []
        ticket = self.tickets.get(state.ticket_id)
        seen = int(state.context.get("handoff_seq", -1))
        out: list[dict[str, Any]] = []
        agent = (ticket or {}).get("agent")
        for msg in self.tickets.read_messages(state.ticket_id, since_seq=seen):
            seen = max(seen, int(msg.get("seq", seen)))
            sender = str(msg.get("sender"))
            if sender == "user":                                  # the customer's own forwarded messages
                continue
            role = "agent" if sender == "agent" else "system"
            extra = {"agent": agent} if role == "agent" and agent else {}
            state.add_turn(role, str(msg.get("text", "")), self._now(), **extra)
            out.append({"sender": role, "text": str(msg.get("text", "")), "agent": agent})
        state.context["handoff_seq"] = seen
        if ticket is not None and ticket.get("status") == "closed":
            out.extend({"sender": "bot", "text": t, "agent": None}
                       for t in self.end_handoff(state, ticket.get("resolution")))
            return out
        bot: list[str] = []
        if self._wait_notice_due(state, ticket):
            state.wait_notice_sent = True
            bot.append(self._render("agent_wait_notice"))
        if out or bot:
            self._finish_turn(state, bot)                         # records the notice and saves the state
            out.extend({"sender": "bot", "text": t, "agent": None} for t in bot)
        return out

    def customer_disconnected(self, state: DialogueState) -> None:
        """The customer left the CLI (Ctrl+C) in a live handoff: tell the agent; the state is saved."""
        if state.phase == "HANDOFF" and state.ticket_id:
            try:
                self.tickets.post_message(state.ticket_id, "system",
                                          "The customer disconnected (the conversation is saved).")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not notify the agent (%s)", exc)
        if self.sessions_dir is not None:
            try:
                state.save(self.sessions_dir)
            except Exception as exc:  # noqa: BLE001
                logger.error("Could not save session %s (%s)", state.session_id, exc)

    def _back_from_handoff(self, state: DialogueState, resolution: str | None) -> None:
        state.add_event("handoff_closed", self._now(), ticket_id=state.ticket_id, resolution=resolution)
        state.clear_task()
        state.intent_stack, state.saved_slots = [], {}
        state.phase = "IDLE"
        state.asked_anything_else = True

    # === step 0 / 9 =====================================================================================
    def _now(self) -> str:
        return self.clock().isoformat(timespec="seconds")

    def _record_user(self, nlu: Any, state: DialogueState) -> None:
        frustration = float(getattr(getattr(nlu, "sentiment", None), "frustration", 0.0) or 0.0)
        intent = getattr(nlu, "classifier_intent", "") or getattr(nlu, "intent", "out_of_scope")
        conf = float(getattr(nlu, "confidence", 0.0) or 0.0)
        state.add_turn("user", str(getattr(nlu, "text", "")), self._now(), frustration=round(frustration, 4),
                       nlu={"intent": getattr(nlu, "intent", None), "confidence": round(conf, 4),
                            "is_oos": bool(getattr(nlu, "is_oos", False))})
        state.frustration_history.append(round(frustration, 4))
        state.intent_history.append((str(intent), round(conf, 4)))

    def _finish_turn(self, state: DialogueState, out: list[str]) -> None:
        out[:] = [str(m).strip() for m in out if m and str(m).strip()]
        if out and state.first_name and state.phase != "HANDOFF":
            try:
                text, used = self.engine.personalize(out[0], state.first_name, state.bot_turns,
                                                     state.last_personalized_turn)
                if used:
                    out[0] = text
                    state.last_personalized_turn = state.bot_turns
            except Exception as exc:  # noqa: BLE001
                logger.debug("Personalisation skipped (%s)", exc)
        now = self._now()
        for msg in out:
            state.add_turn("bot", msg, now)
        if out:
            state.bot_turns += 1
        state.updated_at = now
        if self.sessions_dir is not None:
            try:
                state.save(self.sessions_dir)
            except Exception as exc:  # noqa: BLE001 - a full disk must not end the conversation
                logger.error("Could not save session %s (%s)", state.session_id, exc)

    # === rendering helpers ================================================================================
    def _render(self, kind: str, state: DialogueState | None = None, **ctx: Any) -> str:
        base: dict[str, Any] = {}
        if state is not None:
            base.update(state.slots)
            base["email"] = state.customer.get("email") or ""
            base["first_name"] = state.first_name or ""
        base.update({k: v for k, v in ctx.items() if v is not None})
        return self.engine.render(kind, **base)

    def _has_kind(self, kind: str) -> bool:
        from chatbot.response.templates import TEMPLATES

        return kind in TEMPLATES

    def _ask_slot(self, state: DialogueState, slot: str, out: list[str], optional: bool = False) -> None:
        kind = f"ask_{slot}" if self._has_kind(f"ask_{slot}") else "ask_issue_description"
        text = self._render(kind, state)
        if optional:
            text = f"{text} {self._render('skip_hint')}"
            if slot not in state.asked_optional:
                state.asked_optional.append(slot)
        state.pending_slot = slot
        state.phase = "COLLECTING"
        out.append(text)

    def _invalid(self, state: DialogueState, slot: str, error: str | None, out: list[str]) -> None:
        kind = f"invalid_{slot}"
        out.append(self._render(kind, state) if self._has_kind(kind) else (error or self._render("fallback")))

    # === the policy ======================================================================================
    def _turn(self, nlu: Any, state: DialogueState, out: list[str]) -> None:
        text = str(getattr(nlu, "text", ""))
        # step 1: global commands
        if RESTART_RE.search(text):
            self._restart(state, out)
            return
        if QUIT_RE.match(text) or state.phase == "CLOSED":
            self._close(state, out)
            return
        # step 2: live handoff
        if state.phase == "HANDOFF":
            ticket = self.tickets.get(state.ticket_id) if state.ticket_id else None
            if ticket is None or ticket.get("status") != "closed":
                self._forward(state, text, out)
                return
            self._back_from_handoff(state, ticket.get("resolution"))      # closed by the agent: the bot is back
            out.append(self._render("handoff_resumed"))
        if AGENT_CMD_RE.match(text):
            self._escalate(state, EscalationDecision(True, "explicit_request", "high"), out)
            return
        # step 3: escalation policy
        decision = self.policy.check(nlu, state)
        if decision.escalate:
            self._escalate(state, decision, out)
            return
        # step 4: onboarding
        if state.phase == "ONBOARDING":
            self._onboarding(nlu, state, out)
            return
        if decision.clarify and decision.intent:
            self._ask_clarification(decision.intent, nlu, state, out)
            return
        # step 5: confirmation and the other yes/no questions
        if state.phase == "CONFIRMING":
            self._confirming(nlu, state, out)
            return
        if state.phase == "AWAITING_FEEDBACK":
            self._feedback(nlu, state, out)
            return
        # step 6 / 7
        if state.phase == "COLLECTING" and state.active_intent:
            self._collecting(nlu, state, out)
            return
        state.phase = "IDLE"
        self._idle(nlu, state, out)

    # --- step 1 ------------------------------------------------------------------------------------------
    def _restart(self, state: DialogueState, out: list[str]) -> None:
        state.clear_task()
        state.intent_stack, state.saved_slots = [], {}
        state.fallback_count, state.clarify_denials = 0, 0
        state.pending_escalation, state.clarify_intent = None, None
        state.context.pop("switched_from", None)
        if state.onboarding_pending:
            state.phase = "ONBOARDING"
            out.append(self._render("restart"))
            out.append(self._ask_onboarding(state, state.onboarding_pending[0]))
        else:
            state.phase = "IDLE"
            out.append(self._render("restart"))

    def _close(self, state: DialogueState, out: list[str]) -> None:
        if state.phase == "HANDOFF" and state.ticket_id:
            try:
                self.tickets.post_message(state.ticket_id, "system", "The customer left the chat.")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not notify the agent (%s)", exc)
        state.clear_task()
        state.phase = "CLOSED"
        out.append(self._render("goodbye_named" if state.first_name else "goodbye", state))

    # --- step 2 ------------------------------------------------------------------------------------------
    def _forward(self, state: DialogueState, text: str, out: list[str]) -> None:
        ticket = self.tickets.get(state.ticket_id) if state.ticket_id else None
        if state.ticket_id:
            self.tickets.post_message(state.ticket_id, "user", text)
        if self._wait_notice_due(state, ticket):
            state.wait_notice_sent = True
            out.append(self._render("agent_wait_notice"))

    def _wait_notice_due(self, state: DialogueState, ticket: Mapping[str, Any] | None) -> bool:
        """No agent joined within ``agent_wait_notice_sec`` and the notice was not sent yet."""
        joined = ticket is not None and (ticket.get("status") == "assigned" or bool(ticket.get("agent")))
        if joined or state.wait_notice_sent or not state.handoff_started_at:
            return False
        started = datetime.fromisoformat(state.handoff_started_at)
        return self.clock() - started >= timedelta(seconds=self.wait_notice_sec)

    def _support_open(self) -> bool:
        """Inside the support hours of ``company_info.json`` (``handoff.ignore_support_hours``: always)."""
        return self.ignore_support_hours or within_support_hours(self.clock(), self.company)

    # --- step 3: escalation and handoff ------------------------------------------------------------------
    def _escalate(self, state: DialogueState, decision: EscalationDecision, out: list[str]) -> None:
        if state.pending_escalation is None:
            prefix = {"explicit_request": "handoff_explicit", "frustration": "empathy_prefix",
                      "repeated_fallback": "handoff_repeated_fallback", "slot_validation_failed": "handoff_slot_failed",
                      "backend_not_allowed": "handoff_not_allowed", "always_escalate_intent": "handoff_thanks",
                      "internal_error": "internal_error"}.get(decision.reason)
            if prefix:
                out.append(self._render(prefix, state))
            missing = [f for f in ("customer_name", "email") if not state.customer.get(f)]
            if missing and decision.reason in ("explicit_request", "frustration"):
                state.pending_escalation = {"reason": decision.reason, "priority": decision.priority}
                state.onboarding_pending = missing
                state.phase = "ONBOARDING"
                out.append(self._render("handoff_need_details"))
                out.append(self._ask_onboarding(state, missing[0]))
                return
        else:
            pending = state.pending_escalation
            decision = EscalationDecision(True, pending["reason"], pending["priority"])
            state.pending_escalation = None
        self._handoff(state, decision, out)

    def _summary(self, state: DialogueState) -> str:
        from chatbot.handoff.summarizer import build_ticket_summary

        try:
            return build_ticket_summary(state, abstractive=self.abstractive_summary, cfg=self.cfg,
                                        extractive=self.extractive_summary)
        except Exception as exc:  # noqa: BLE001 - never block a handoff on the summary (R6)
            logger.warning("Ticket summary failed (%s)", exc)
            return ""

    def _handoff(self, state: DialogueState, decision: EscalationDecision, out: list[str]) -> None:
        state.escalation_reason, state.escalation_priority = decision.reason, decision.priority
        live = self._support_open()
        summary = self._summary(state)
        intent = state.active_intent or state.context.get("last_intent")
        existing = self.tickets.get(state.ticket_id) if state.ticket_id else None
        if existing is not None and existing.get("status") != "closed" and existing.get("session_id") == state.session_id:
            self.tickets.update(state.ticket_id, status="open" if live else "queued_noncritical", live=live,
                                priority=decision.priority, reason=decision.reason, summary=summary,
                                slots=dict(state.slots), customer=dict(state.customer),
                                transcript=list(state.transcript))
            tid = state.ticket_id
        else:
            tid = self.tickets.create_ticket(state, decision, live=live, summary=summary, intent=intent)
        state.ticket_id = tid
        state.add_event("handoff", self._now(), reason=decision.reason, priority=decision.priority,
                        ticket_id=tid, intent=intent, live=live)
        if live:
            wait = self.company.get("support", {}).get("live_handoff_estimated_wait", "a few minutes")
            out.append(self._render("handoff_start", state))
            out.append(self._render("handoff_ticket", state, ticket_id=tid, wait=wait))
            state.phase = "HANDOFF"
            state.handoff_started_at = self.clock().isoformat()
            state.wait_notice_sent = False
            state.context["handoff_seq"] = -1
        else:
            out.append(self._render("handoff_offhours", state, ticket_id=tid))
            state.clear_task()
            state.intent_stack, state.saved_slots = [], {}
            state.phase = "IDLE"
            state.asked_anything_else = False

    def _internal_error(self, state: DialogueState) -> list[str]:
        out: list[str] = []
        try:
            self._escalate(state, EscalationDecision(True, "internal_error", "medium"), out)
        except Exception:  # noqa: BLE001
            logger.exception("Escalation after an internal error failed")
            out = [self._safe_error_text()]
        return out or [self._safe_error_text()]

    def _safe_error_text(self) -> str:
        try:
            return self._render("internal_error")
        except Exception:  # noqa: BLE001
            return "Sorry, something went wrong on my side. Let me connect you with a colleague."

    # --- step 4: onboarding ------------------------------------------------------------------------------
    def _ask_onboarding(self, state: DialogueState, field: str) -> str:
        if field == "customer_name":
            return self._render("ask_customer_name", state)
        if field == "email":
            return self._render("ask_email_named" if state.first_name else "ask_email", state)
        return self._render("ask_phone_optional", state)

    def _onboarding_value(self, field: str, nlu: Any, expected: bool) -> tuple[str | None, str | None]:
        """``(value, error)`` for one onboarding field from the message (both None: nothing there)."""
        ents = getattr(nlu, "entities", {}) or {}
        text = " ".join(str(getattr(nlu, "text", "")).split())
        if field in ents:
            ok, norm, err = validate(field, getattr(ents[field], "normalized", ents[field]))
            if ok:
                return norm, None
        invalid = (getattr(nlu, "invalid_entities", {}) or {}).get(field)
        if not expected:
            return None, None
        if invalid:
            return None, invalid
        if field == "customer_name":
            prefixed = NAME_PREFIX_RE.match(text) is not None
            candidate = NAME_PREFIX_RE.sub("", text).strip(" .,!?")
            social = getattr(nlu, "classifier_intent", "") in SOCIAL_INTENTS
            if candidate.lower() in NOT_NAMES or len(candidate.split()) > 4 or (social and not prefixed):
                return None, None
            ok, norm, err = validate("customer_name", candidate)
            return (norm, None) if ok else (None, err)
        if field == "email":
            token = next((t.strip(".,;!?<>()") for t in text.split() if "@" in t), text)
            ok, norm, err = validate("email", token)
            return (norm, None) if ok else (None, err)
        ok, norm, err = validate("phone", text)
        return (norm, None) if ok else (None, err)

    def _onboarding(self, nlu: Any, state: DialogueState, out: list[str]) -> None:
        expected = state.onboarding_pending[0]
        text = str(getattr(nlu, "text", ""))
        filled: list[str] = []
        error: str | None = None
        for field in list(state.onboarding_pending):
            value, err = self._onboarding_value(field, nlu, expected=field == expected)
            if value:
                state.customer[field] = value
                state.onboarding_pending.remove(field)
                filled.append(field)
                if field == "email":
                    out.extend(self._verify_account(state))
            elif field == expected:
                error = err
        skipped = expected == "phone" and expected not in filled and SKIP_RE.match(text) is not None
        if skipped:
            state.onboarding_pending.remove("phone")
        intent = getattr(nlu, "intent", None)
        long_message = len(text.split()) > SHORT_MESSAGE_WORDS
        is_request = (self.schema.is_task(intent) and not getattr(nlu, "is_oos", False) and not skipped
                      and (not filled or long_message) and state.pending_escalation is None)
        if is_request:
            self._remember_request(nlu, state)
        if state.onboarding_pending and state.onboarding_pending[0] == expected and not filled and not skipped:
            if is_request:
                out.append(self._render("request_first") if expected == "customer_name"
                           else f"{self._render('ack_request')} {self._ask_onboarding(state, expected)}")
                return
            if getattr(nlu, "classifier_intent", "") in ("greeting", "thanks", "affirm") and not error:
                out.append(self._ask_onboarding(state, expected))
                return
            state.slot_attempts[expected] = state.slot_attempts.get(expected, 0) + 1
            if state.slot_attempts[expected] >= self.max_attempts:
                if expected == "phone":
                    state.onboarding_pending.remove("phone")
                else:
                    self._escalate(state, EscalationDecision(True, "slot_validation_failed", "medium"), out)
                    return
            else:
                self._invalid(state, expected, error, out)
                return
        state.slot_attempts.pop(expected, None)
        if state.onboarding_pending:
            out.append(self._ask_onboarding(state, state.onboarding_pending[0]))
            return
        self._onboarding_complete(state, out)

    def _verify_account(self, state: DialogueState) -> list[str]:
        try:
            account = self.backend.find_account(state.customer.get("email"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Account lookup failed (%s)", exc)
            account = None
        if not account:
            state.customer["verified"] = False
            return []
        state.customer["verified"] = True
        if account.get("name"):
            state.customer["customer_name"] = account["name"]
            if "customer_name" in state.onboarding_pending:
                state.onboarding_pending.remove("customer_name")
        return [self._render("account_found", state)]

    def _remember_request(self, nlu: Any, state: DialogueState) -> None:
        intent = str(nlu.intent)
        if intent not in state.intent_stack:
            state.intent_stack.append(intent)
        state.saved_slots[intent] = {"entities": self._entity_values(nlu), "request_text": str(nlu.text),
                                     "confidence": float(getattr(nlu, "confidence", 0.0) or 0.0), "fresh": True}

    def _onboarding_complete(self, state: DialogueState, out: list[str]) -> None:
        state.slot_attempts = {}
        if state.pending_escalation is not None:
            pending = state.pending_escalation
            state.pending_escalation = None
            self._handoff(state, EscalationDecision(True, pending["reason"], pending["priority"]), out)
            return
        state.phase = "IDLE"
        if state.intent_stack:
            intent = state.intent_stack[-1]
            out.append(self._render("onboarding_done_resume", state, request_label=self.schema.label(intent)))
            self._resume(state, out, announce=False)
            return
        out.append(self._render("onboarding_done", state))

    # --- rule 6 clarification ----------------------------------------------------------------------------
    def _ask_clarification(self, intent: str, nlu: Any, state: DialogueState, out: list[str]) -> None:
        state.clarify_intent = intent
        state.context["clarify"] = {"text": str(nlu.text), "entities": self._entity_values(nlu),
                                    "confidence": float(getattr(nlu, "confidence", 0.0) or 0.0)}
        state.feedback_kind = "clarify_intent"
        state.phase = "AWAITING_FEEDBACK"
        out.append(self._render("clarify_sensitive", state,
                                intent_question=CLARIFY_QUESTIONS.get(intent, self.schema.label(intent))))

    # --- step 5: confirmation ----------------------------------------------------------------------------
    def _confirm_question(self, state: DialogueState) -> str:
        intent = str(state.active_intent)
        subscribe = state.context.get("subscribe", True)
        text = self._render(f"confirm_{intent}", state,
                            newsletter_action="subscribe" if subscribe else "unsubscribe")
        return text if "(yes/no)" in text else f"{text} (yes/no)"

    def _confirming(self, nlu: Any, state: DialogueState, out: list[str]) -> None:
        spec = self._spec(state)
        if self._is_switch(nlu, state):
            self._switch(nlu, state, out)
            return
        changed = self._fill_slots(nlu, state, spec, only_changes=True)
        if changed:
            state.confirm_denied = False
            out.append(self._confirm_question(state))
            return
        text = str(nlu.text)
        if is_affirm(nlu) and not CANCEL_RE.search(text):
            self._execute_action(spec, state, out, confirmed=True)
            return
        if CANCEL_RE.search(text) or (is_deny(nlu) and (state.confirm_denied or not spec.all_slots)):
            self._cancel_request(state, out)
            return
        if is_deny(nlu):
            state.confirm_denied = True
            names = [s.replace("_", " ") for s in spec.all_slots if s in state.slots]
            out.append(self._render("confirm_change", state, slot_list=", ".join(names) or "the details"))
            return
        if state.confirm_denied:
            for slot in spec.all_slots:
                if slot in SLOT_WORDS and SLOT_WORDS[slot].search(text):
                    state.slots.pop(slot, None)
                    state.confirm_denied = False
                    self._ask_slot(state, slot, out)
                    return
        out.append(f"{self._render('yes_no_reminder')} {self._confirm_question(state)}")

    # --- AWAITING_FEEDBACK -------------------------------------------------------------------------------
    def _feedback(self, nlu: Any, state: DialogueState, out: list[str]) -> None:
        kind = state.feedback_kind
        text = str(nlu.text)
        if kind == "options":
            option = eliza.match_option(text)
            state.feedback_kind = None
            state.phase = "IDLE"
            if option is None:
                self._idle(nlu, state, out)
                return
            state.fallback_count = 0
            if option in OPTION_INTENTS:
                said = state.context.pop("clarify_text", text)
                self._start_intent(OPTION_INTENTS[option], state, out, text=said, entities=self._entity_values(nlu))
            else:
                out.append(self._render("option_order" if option == 2 else "option_account", state))
            return
        if kind == "clarify_intent":
            clar = state.context.pop("clarify", {})
            intent, state.clarify_intent = state.clarify_intent, None
            state.feedback_kind = None
            state.phase = "IDLE"
            if is_affirm(nlu) and intent:
                entities = {**clar.get("entities", {}), **self._entity_values(nlu)}
                self._start_intent(intent, state, out, text=clar.get("text", text), entities=entities,
                                   confidence=clar.get("confidence", 0.0))
            elif is_deny(nlu):
                state.clarify_denials += 1
                out.append(self._render("clarify_rephrase", state))
            else:
                self._idle(nlu, state, out)
            return
        if self._is_switch(nlu, state):
            state.feedback_kind = None
            self._switch(nlu, state, out, push=False)
            return
        if kind == "kb_tips":
            if is_affirm(nlu) and not NEGATIVE_FEEDBACK_RE.search(text):
                state.feedback_kind = None
                out.append(self._render("kb_tips_solved", state))
                state.add_event("resolved", self._now(), intent=state.active_intent, via="kb_tips")
                self._finish_intent(state, out)
            elif is_deny(nlu) or NEGATIVE_FEEDBACK_RE.search(text):
                state.feedback_kind = None
                self._tips_failed(state, out)
            else:
                out.append(f"{self._render('yes_no_reminder')} Did that solve the problem? (yes/no)")
            return
        if kind == "offer_agent":
            if is_affirm(nlu):
                state.feedback_kind = None
                self._handoff(state, EscalationDecision(True, "explicit_request", "medium"), out)
            elif is_deny(nlu):
                state.feedback_kind = None
                out.append(self._render("offer_agent_declined", state, ticket_id=state.ticket_id))
                self._finish_intent(state, out)
            else:
                out.append(f"{self._render('yes_no_reminder')} Would you like to talk to a technician now? (yes/no)")
            return
        if kind == "backend_alternative":           # "no" is escalation rule 7 (step 3)
            if is_affirm(nlu):
                state.feedback_kind = None
                out.append(self._render("alternative_accepted", state))
                state.add_event("resolved", self._now(), intent=state.active_intent, via="alternative")
                self._finish_intent(state, out)
            else:
                out.append(f"{self._render('yes_no_reminder')} {self._render('backend_alternative_question')}")
            return
        state.feedback_kind = None
        state.phase = "IDLE"
        self._idle(nlu, state, out)

    # --- step 6: collecting ------------------------------------------------------------------------------
    def _spec(self, state: DialogueState) -> IntentSpec:
        spec = self.schema.spec(state.active_intent)
        if spec is None:
            raise ValueError(f"no schema for intent {state.active_intent!r}")
        return spec

    @staticmethod
    def _entity_values(nlu: Any) -> dict[str, str]:
        ents = getattr(nlu, "entities", {}) or {}
        return {k: str(getattr(v, "normalized", v)) for k, v in ents.items() if v not in (None, "")}

    def _fill_slots(self, nlu: Any, state: DialogueState, spec: IntentSpec, only_changes: bool = False) -> list[str]:
        """Valid entities for the intent's slots go into ``state.slots``; returns the slots set or changed."""
        filled = []
        for slot, value in self._entity_values(nlu).items():
            if slot not in spec.all_slots:
                continue
            ok, norm, _ = validate(slot, value)
            if ok and state.slots.get(slot) != norm:
                if only_changes and slot not in state.slots:
                    continue
                state.slots[slot] = norm
                filled.append(slot)
        return filled

    def _is_switch(self, nlu: Any, state: DialogueState) -> bool:
        """A clear request for a different intent (step 6c); never while a free-text answer is awaited."""
        intent = getattr(nlu, "intent", None)
        if (not self.schema.is_task(intent) or intent == state.active_intent or getattr(nlu, "is_oos", False)
                or float(getattr(nlu, "confidence", 0.0) or 0.0) < self.switch_confidence):
            return False
        pending = state.pending_slot if state.phase == "COLLECTING" else None
        return not (pending and self.schema.is_free_text(pending))

    def _switch(self, nlu: Any, state: DialogueState, out: list[str], push: bool = True) -> None:
        old = state.active_intent
        if push and old:
            if old in state.intent_stack:
                state.intent_stack.remove(old)
            state.intent_stack.append(old)
            state.saved_slots[old] = {"slots": dict(state.slots), "request_text": state.request_text,
                                      "confidence": state.active_confidence,
                                      "asked_optional": list(state.asked_optional),
                                      "attempts": dict(state.slot_attempts), "context": dict(state.context)}
        self._start_intent(str(nlu.intent), state, out, text=str(nlu.text), entities=self._entity_values(nlu),
                           confidence=float(nlu.confidence), switched_from=self.schema.label(old) if push and old else None)

    def _cancel_request(self, state: DialogueState, out: list[str]) -> None:
        state.add_event("cancelled", self._now(), intent=state.active_intent)
        state.clear_task()
        state.phase = "IDLE"
        out.append(self._render("request_cancelled", state))
        if state.intent_stack:
            self._resume(state, out)
        else:
            state.asked_anything_else = True

    def _collecting(self, nlu: Any, state: DialogueState, out: list[str]) -> None:
        spec = self._spec(state)
        text = " ".join(str(nlu.text).split())
        if self._is_switch(nlu, state):                                    # (c)
            self._switch(nlu, state, out)
            return
        if CANCEL_RE.search(text):
            self._cancel_request(state, out)
            return
        filled = self._fill_slots(nlu, state, spec)                         # (a)
        pending = state.pending_slot
        attempt = bool(pending and (SLOT_ATTEMPT_RE.search(text)
                                    or pending in (getattr(nlu, "invalid_entities", {}) or {})))
        social = getattr(nlu, "intent", None) in SOCIAL_INTENTS and not filled and not attempt
        if social and nlu.intent == "goodbye":
            self._close(state, out)
            return
        if social and pending and not self.schema.is_free_text(pending) and nlu.intent != "deny":
            self._ask_slot(state, pending, out, optional=pending in state.asked_optional)
            return
        if pending and pending not in state.slots:                          # (b)
            optional = pending not in spec.required_slots
            if optional and (SKIP_RE.match(text) or is_deny(nlu)):
                state.pending_slot = None
            elif self.schema.is_free_text(pending):
                ok, norm, err = validate(pending, text)
                if ok:
                    state.slots[pending] = norm
                elif optional:
                    state.pending_slot = None
                else:
                    self._attempt_failed(state, pending, err, out)
                    return
            elif not filled:
                ok, norm, err = validate(pending, text)                     # the whole message as the value
                if ok:
                    state.slots[pending] = norm
                elif optional:
                    state.pending_slot = None                               # an optional detail is never blocking
                else:
                    error = (getattr(nlu, "invalid_entities", {}) or {}).get(pending) or err
                    self._attempt_failed(state, pending, error, out)
                    return
        if state.pending_slot in state.slots:
            state.pending_slot = None
        self._advance(state, nlu, out)                                      # (d) / (e)

    def _attempt_failed(self, state: DialogueState, slot: str, error: str | None, out: list[str]) -> None:
        state.slot_attempts[slot] = state.slot_attempts.get(slot, 0) + 1
        if state.slot_attempts[slot] >= self.max_attempts:
            self._escalate(state, EscalationDecision(True, "slot_validation_failed", "medium"), out)
            return
        self._invalid(state, slot, error, out)

    def _start_intent(self, intent: str, state: DialogueState, out: list[str], text: str = "",
                      entities: Mapping[str, str] | None = None, confidence: float = 0.0,
                      switched_from: str | None = None, lead: bool = True) -> None:
        """Step 7 -> 6: make ``intent`` active, pre-fill its slots, then ask / execute."""
        state.clear_task()
        spec = self.schema.spec(intent)
        if spec is None or spec.type == "META":
            out.append(self._render("fallback", state))
            return
        state.active_intent, state.request_text, state.active_confidence = intent, text, float(confidence)
        state.context["last_intent"] = intent
        state.fallback_count = 0
        state.asked_anything_else = False
        if switched_from:
            state.context["switched_from"] = switched_from
        else:
            state.context.pop("switched_from", None)
        for slot, value in (entities or {}).items():
            if slot in spec.all_slots:
                ok, norm, _ = validate(slot, value)
                if ok:
                    state.slots[slot] = norm
        for slot in spec.required_slots:
            if slot not in state.slots and self.schema.is_free_text(slot):
                value = self._free_text_from_request(text, entities or {})
                if value:
                    state.slots[slot] = value
                break                                 # one free-text slot from the request at most
        if spec.backend_action == "toggle_newsletter":
            state.context["subscribe"] = not bool(UNSUBSCRIBE_RE.search(text))
        state.phase = "COLLECTING"
        if lead:
            state.context["new_request"] = True
        self._advance(state, None, out)

    def _free_text_from_request(self, text: str, entities: Mapping[str, str]) -> str | None:
        """The request as the description when it says more than the request words (module docstring)."""
        rest = text
        for value in entities.values():
            rest = rest.replace(str(value), " ")
        words = [w for w in content_tokens(rest) if w not in REQUEST_WORDS]
        if len(words) < self.free_text_min_words:
            return None
        ok, norm, _ = validate("issue_description", text)
        return norm if ok else None

    @staticmethod
    def _ask_own_order(spec: IntentSpec, slot: str, state: DialogueState) -> bool:
        """delivery_period about "my order / package": ask the optional order number and report its status."""
        return (spec.type == "INFO" and slot == "order_number" and spec.backend_action == "get_order_status"
                and OWN_ORDER_RE.search(state.request_text) is not None)

    def _lead(self, state: DialogueState) -> str | None:
        """The opening line before the first question of a new request (ack, empathy or switch notice)."""
        if not state.context.pop("new_request", False):
            return None
        switched = state.context.pop("switched_from", None)
        if switched:
            return self._render("switch_intent", state, old_label=switched)
        h = state.frustration_history
        if state.active_intent in HIGH_PRIORITY_INTENTS or (h and h[-1] >= 0.5):
            return self._render("empathy_prefix", state)
        return self._render("ack_request", state)

    def _advance(self, state: DialogueState, nlu: Any, out: list[str]) -> None:
        """Step 6d / 6e: ask the next missing slot, or execute the intent."""
        spec = self._spec(state)
        missing = [s for s in spec.required_slots if s not in state.slots]
        optional = [s for s in spec.optional_slots if s not in state.slots and s not in state.asked_optional]
        if spec.type != "ESCALATE":                 # only an INFO question about the customer's own order
            optional = [s for s in optional if self._ask_own_order(spec, s, state)]
        if missing or optional:
            lead = self._lead(state)
            if lead:
                out.append(lead)
            if missing:
                self._ask_slot(state, missing[0], out)
            else:
                self._ask_slot(state, optional[0], out, optional=True)
            return
        state.context.pop("new_request", None)
        state.pending_slot = None
        if spec.type == "INFO":
            self._answer_info(spec, state, out)
        elif spec.type == "ACTION":
            self._execute_action(spec, state, out)
        elif spec.type == "TICKET":
            self._execute_ticket(spec, state, out)
        else:
            decision = self.policy.always_escalate_intent(nlu, state) or EscalationDecision(
                True, "always_escalate_intent", self.policy.priority_for(spec.name, state))
            self._escalate(state, decision, out)

    # --- execution by intent type --------------------------------------------------------------------------
    def _answer_info(self, spec: IntentSpec, state: DialogueState, out: list[str]) -> None:
        text = state.request_text
        if spec.backend_action and "order_number" in state.slots:          # delivery_period with an order
            self._execute_action(spec, state, out, confirmed=True)
            return
        answer, source = None, None
        kb = self.kbqa
        if kb is not None and text:
            try:
                ans = hw.with_cpu_fallback(kb.answer, text, spec.name)
                if ans is not None:
                    answer, source = ans.text, "kb"
            except Exception as exc:  # noqa: BLE001
                logger.warning("KB QA failed (%s)", exc)
        if answer is None:
            try:
                res = hw.with_cpu_fallback(self.engine.respond, spec.name, text, state.slots)
                if res:
                    answer, source = res[0], getattr(self.engine, "last_source", "retrieval") or "retrieval"
            except Exception as exc:  # noqa: BLE001
                logger.warning("Response retrieval failed (%s)", exc)
        if answer is None:
            out.append(self._render("fallback", state))
            self._finish_intent(state, out, announce_resume=True)
            return
        out.append(answer)
        state.add_event("resolved", self._now(), intent=spec.name, via=source)
        self._finish_intent(state, out)

    def _backend_args(self, action: str, state: DialogueState) -> dict[str, Any]:
        email = state.customer.get("email")
        s = state.slots
        if action in ("get_order_status", "cancel_order", "get_invoice_info", "get_refund_status"):
            return {"order_number": s.get("order_number"), "email": email}
        if action == "send_invoice":
            return {"order_number": s.get("order_number"), "email": email}
        if action == "update_address":
            return {"order_number": s.get("order_number"), "new_address": s.get("new_address"), "email": email}
        if action == "save_default_address":
            return {"email": email, "new_address": s.get("new_address")}
        if action == "send_password_reset":
            return {"email": email}
        if action == "toggle_newsletter":
            return {"email": email, "subscribe": bool(state.context.get("subscribe", True))}
        raise ValueError(f"no argument mapping for backend action {action!r}")

    def _execute_action(self, spec: IntentSpec, state: DialogueState, out: list[str], confirmed: bool = False) -> None:
        if spec.confirm and not confirmed:
            state.phase = "CONFIRMING"
            state.confirm_denied = False
            out.append(self._confirm_question(state))
            return
        action = str(spec.backend_action)
        result = self.backend.call(action, **self._backend_args(action, state))
        state.add_event("backend", self._now(), intent=spec.name, action=action, result=result.get("result"))
        res = result.get("result")
        ctx = {k: v for k, v in result.items() if k not in ("ok", "result") and not isinstance(v, (list, dict))}
        if "items" in result:
            ctx["items"] = ", ".join(map(str, result["items"]))
        for key in ("expected_delivery", "updated_at"):
            if ctx.get(key):
                ctx[key] = _fmt_date(ctx[key])
        if action == "toggle_newsletter":
            ctx["newsletter_state"] = "subscribed to" if state.context.get("subscribe", True) else "unsubscribed from"
        kind = f"{action}_{res}"
        if res == "not_found" and action in ORDER_ACTIONS:
            out.append(self._render(kind, state, **ctx))
            state.slots.pop("order_number", None)
            state.phase = "COLLECTING"
            self._attempt_failed_then_ask(state, "order_number", out)
            return
        if res == "not_allowed":
            out.append(f"{self._render(kind, state, **ctx)} {self._render('backend_alternative_question')}")
            state.phase = "AWAITING_FEEDBACK"
            state.feedback_kind = "backend_alternative"
            return
        if res == "error" or not self._has_kind(kind):
            out.append(self._render("backend_error", state))
            self._finish_intent(state, out)
            return
        out.append(self._render(kind, state, **ctx))
        if res == "success":
            state.add_event("resolved", self._now(), intent=spec.name, via=action)
        self._finish_intent(state, out)

    def _attempt_failed_then_ask(self, state: DialogueState, slot: str, out: list[str]) -> None:
        """Backend "not found": counts an attempt (spec §7.11), then asks again or escalates."""
        state.slot_attempts[slot] = state.slot_attempts.get(slot, 0) + 1
        if state.slot_attempts[slot] >= self.max_attempts:
            self._escalate(state, EscalationDecision(True, "slot_validation_failed", "medium"), out)
            return
        self._ask_slot(state, slot, out)

    def _execute_ticket(self, spec: IntentSpec, state: DialogueState, out: list[str]) -> None:
        if spec.kb_tips_first and not state.context.get("tips_given"):
            tips = self._kb_tips(spec, state)
            if tips:
                state.context["tips_given"] = True
                out.append(self._render("kb_tips", state, tips=tips))
                state.phase = "AWAITING_FEEDBACK"
                state.feedback_kind = "kb_tips"
                return
        tid = self._create_ticket(state)
        out.append(self._render("ticket_created", state, ticket_id=tid))
        self._finish_intent(state, out)

    def _kb_tips(self, spec: IntentSpec, state: DialogueState) -> str | None:
        kb = self.kbqa
        question = state.slots.get("issue_description") or state.request_text
        if kb is None or not question:
            return None
        try:
            ans = hw.with_cpu_fallback(kb.answer, question, spec.name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("KB tips failed (%s)", exc)
            return None
        if ans is None:
            return None
        tips = getattr(ans, "answer_only", "") or getattr(ans, "text", "")
        return tips.strip() or None

    def _tips_failed(self, state: DialogueState, out: list[str]) -> None:
        """technical_issue: the tips did not help -> ticket, and a live technician if the team is in."""
        tid = self._create_ticket(state)
        if self._support_open():
            out.append(self._render("offer_agent_after_ticket", state, ticket_id=tid))
            state.phase = "AWAITING_FEEDBACK"
            state.feedback_kind = "offer_agent"
            return
        out.append(self._render("ticket_created", state, ticket_id=tid))
        self._finish_intent(state, out)

    def _create_ticket(self, state: DialogueState) -> str:
        state.escalation_reason, state.escalation_priority = "ticket_intent", "low"
        summary = self._summary(state)
        decision = EscalationDecision(False, "ticket_intent", "low")
        tid = self.tickets.create_ticket(state, decision, live=False, summary=summary, intent=state.active_intent)
        state.escalation_reason = state.escalation_priority = None
        state.ticket_id = tid
        state.add_event("ticket", self._now(), intent=state.active_intent, ticket_id=tid)
        return tid

    # --- step 8 ------------------------------------------------------------------------------------------
    def _finish_intent(self, state: DialogueState, out: list[str], announce_resume: bool = True) -> None:
        state.clear_task()
        state.context.pop("switched_from", None)
        state.context.pop("tips_given", None)
        state.phase = "IDLE"
        if state.intent_stack:
            self._resume(state, out, announce=announce_resume)
            return
        out.append(self._render("anything_else", state))
        state.asked_anything_else = True

    def _resume(self, state: DialogueState, out: list[str], announce: bool = True) -> None:
        intent = state.intent_stack.pop()
        saved = state.saved_slots.pop(intent, {})
        if saved.get("fresh"):                     # a request remembered during onboarding: start it now
            self._start_intent(intent, state, out, text=saved.get("request_text", ""),
                               entities=saved.get("entities"), confidence=saved.get("confidence", 0.0), lead=False)
            return
        state.clear_task()
        state.active_intent = intent
        state.slots = dict(saved.get("slots", {}))
        state.request_text = saved.get("request_text", "")
        state.active_confidence = float(saved.get("confidence", 0.0))
        state.asked_optional = list(saved.get("asked_optional", []))
        state.slot_attempts = dict(saved.get("attempts", {}))
        state.context.update({k: v for k, v in saved.get("context", {}).items()
                              if k not in ("switched_from", "new_request")})
        state.context["last_intent"] = intent
        state.phase = "COLLECTING"
        if announce:
            label = self.schema.label(intent)
            out.append(self._render("resume_intent", state, label=label))
        self._advance(state, None, out)

    # --- step 7: idle ------------------------------------------------------------------------------------
    def _idle(self, nlu: Any, state: DialogueState, out: list[str]) -> None:
        intent = getattr(nlu, "intent", None)
        text = str(getattr(nlu, "text", ""))
        task = self.schema.is_task(intent) and not getattr(nlu, "is_oos", False)
        if not task:
            if intent == "goodbye" or BYE_RE.search(text) or (state.asked_anything_else and is_deny(nlu)):
                if state.asked_anything_else:                   # goodbye closes after one "anything else?"
                    self._close(state, out)
                else:
                    out.append(self._render("anything_else", state))
                    state.asked_anything_else = True
                return
            if intent == "thanks":
                out.append(self._render("thanks_reply", state))
                state.asked_anything_else = True
                return
            if intent == "greeting":
                out.append(self._render("greeting_again", state))
                return
            if intent == "affirm" or (state.asked_anything_else and is_affirm(nlu)):
                out.append(self._render("idle_affirm", state))
                state.asked_anything_else = False
                return
            if intent == "deny" or is_deny(nlu):
                out.append(self._render("anything_else", state))
                state.asked_anything_else = True
                return
            self._fallback(nlu, state, out)
            return
        conf = float(getattr(nlu, "confidence", 0.0) or 0.0)
        if (conf < self.switch_confidence and self.schema.type_of(intent) != "INFO" and QUESTION_RE.search(text)
                and self._kb_first(text, state, out)):
            return
        self._start_intent(str(intent), state, out, text=text, entities=self._entity_values(nlu), confidence=conf)

    def _kb_first(self, text: str, state: DialogueState, out: list[str]) -> bool:
        """An unsure prediction on a question: answer from the KB when it can (like step 7's OOS case)."""
        kb = self.kbqa
        if kb is None:
            return False
        try:
            ans = hw.with_cpu_fallback(kb.answer, text)
        except Exception as exc:  # noqa: BLE001
            logger.warning("KB QA failed (%s)", exc)
            return False
        if ans is None:
            return False
        out.append(ans.text)
        state.add_event("resolved", self._now(), intent=None, via="kb_unsure_question")
        out.append(self._render("anything_else", state))
        state.asked_anything_else = True
        return True

    def _fallback(self, nlu: Any, state: DialogueState, out: list[str]) -> None:
        text = str(getattr(nlu, "text", ""))
        state.fallback_count += 1
        kb = self.kbqa
        if kb is not None and len(text.split()) >= self.kb_fallback_min_words and QUESTION_RE.search(text):
            try:
                ans = hw.with_cpu_fallback(kb.answer, text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("KB QA failed (%s)", exc)
                ans = None
            if ans is not None:
                out.append(ans.text)
                state.fallback_count = 0
                state.add_event("resolved", self._now(), intent=None, via="kb_fallback")
                out.append(self._render("anything_else", state))
                state.asked_anything_else = True
                return
        decision = self.policy.check(nlu, state)
        if decision.escalate:
            self._escalate(state, decision, out)
            return
        if (getattr(nlu, "classifier_intent", "") == "out_of_scope"
                and float(getattr(nlu, "confidence", 0.0) or 0.0) >= self.switch_confidence):
            out.append(self._render("out_of_scope", state))
            return
        state.context["clarify_text"] = text
        state.phase = "AWAITING_FEEDBACK"
        state.feedback_kind = "options"
        out.append(eliza.clarify(text, self.echo_words))


def _empty_nlu(text: str) -> Any:
    """A neutral NLU result for a turn whose parsing failed (R6)."""
    from chatbot.nlu.pipeline import NLUResult
    from chatbot.nlu.sentiment import SentimentResult

    return NLUResult(text, None, "out_of_scope", 0.0, [], True, {}, {}, SentimentResult(0, 0, 0, 0, 0, "error"), 0.0,
                     "out_of_scope", False, ["nlu failed"])
