"""Escalation policy: when the bot hands the conversation to a human.

Course topic: Chatbots — human handoff (a task-oriented bot must know its
limits), driven by NLU signals: intent and confidence, repeated
misunderstanding, and sentiment / frustration analysis. Spec §7.12
``escalation.py``.

:meth:`EscalationPolicy.check` returns an :class:`EscalationDecision`; the
rules are tried in order and the first match wins:

1. ``explicit_request`` (high) — intent ``contact_human_agent`` with
   confidence >= 0.5, or a "human" word (human, real person, agent, ...)
   together with a request verb (talk, speak, connect, ...) and no negation
   before it ("I don't need an agent" is not a request).
2. ``always_escalate_intent`` (medium; complaint / payment_issue high when
   the frustration reached 0.6) — the active intent is in
   ``escalation.always_escalate_intents`` or has type ESCALATE in the schema
   (``delete_account``) and its details are collected: required slots filled,
   no slot question open, optional slots filled or asked once.
3. ``repeated_fallback`` (medium) — ``fallback_count >= max_consecutive_fallbacks``.
4. ``frustration`` (high) — last turn >= ``frustration_single_turn`` or the
   last two >= ``frustration_two_turns``. Not while an escalation is already
   planned (the active or predicted intent always escalates): then the bot
   first collects the details the agent needs, as in golden dialogue D4.
5. ``slot_validation_failed`` (medium) — a slot failed ``max_attempts_per_slot`` times.
6. ``low_confidence_sensitive`` — a new request (phase IDLE) for a sensitive intent below
   ``low_confidence_sensitive`` confidence gets a clarifying question first
   (``clarify=True``, no escalation); the customer denying it
   ``clarify_max_denials`` times escalates (low).
7. ``backend_not_allowed`` (medium) — an action was refused by the backend,
   the bot offered an alternative and the customer said no.

``internal_error`` (medium) is raised by the dialogue manager itself when a
turn fails (spec §11). :func:`is_affirm` / :func:`is_deny` read yes / no
answers (a short-reply regex first, then the classifier's affirm / deny at
confidence >= 0.5).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

REASONS = ("explicit_request", "always_escalate_intent", "repeated_fallback", "frustration",
           "slot_validation_failed", "low_confidence_sensitive", "backend_not_allowed", "internal_error")
PRIORITIES = ("high", "medium", "low")
PRIORITY_RANK = {p: i for i, p in enumerate(PRIORITIES)}
EXPLICIT_MIN_CONFIDENCE = 0.5
HIGH_FRUSTRATION_FOR_PRIORITY = 0.6
HIGH_PRIORITY_INTENTS = frozenset({"complaint", "payment_issue"})
YES_NO_MAX_WORDS = 8
CLASSIFIER_YES_NO_MIN_CONFIDENCE = 0.5

HUMAN_RE = re.compile(r"\b(human|real person|agent|representative|operator|manager|supervisor|customer care|"
                      r"someone real)\b", re.IGNORECASE)
REQUEST_VERB_RE = re.compile(r"\b(talk|speak|connect|transfer|call|want|need)\b", re.IGNORECASE)
NEGATED_HUMAN_RE = re.compile(r"\b(?:don'?t|do not|doesn'?t|no need|not|never|without)\b[^.?!]{0,30}?"
                              r"\b(?:human|real person|agent|representative|operator|manager|supervisor|"
                              r"customer care|someone real)\b", re.IGNORECASE)
YES_RE = re.compile(r"^\W*(?:yes|yeah|yea|yep|yup|ya|sure|ok(?:ay)?|correct|right|exactly|absolutely|definitely|"
                    r"of course|please do|go ahead|do it|y|that's right|it did|it worked|that worked|perfect)\b",
                    re.IGNORECASE)
NO_RE = re.compile(r"^\W*(?:no|nope|nah|not really|n|negative|nothing|not now|no thanks?|it didn'?t|didn'?t|"
                   r"that didn'?t|still not|wrong)\b", re.IGNORECASE)


@dataclass
class EscalationDecision:
    """The policy's answer for one turn."""

    escalate: bool
    reason: str = ""
    priority: str = "low"
    clarify: bool = False           # rule 6: ask "Just to confirm, ...?" before anything else
    intent: str | None = None       # rule 6: the intent to confirm

    def __bool__(self) -> bool:
        return self.escalate


NO_ESCALATION = EscalationDecision(False)


def _words(text: str) -> int:
    return len(str(text).split())


def _classifier_says(nlu: Any, label: str) -> bool:
    intent = getattr(nlu, "classifier_intent", "") or getattr(nlu, "intent", "")
    return intent == label and float(getattr(nlu, "confidence", 0.0) or 0.0) >= CLASSIFIER_YES_NO_MIN_CONFIDENCE


def is_affirm(nlu: Any) -> bool:
    """A "yes" answer: a short reply starting with yes / sure / ok ..., or the classifier says ``affirm``."""
    text = str(getattr(nlu, "text", ""))
    if _words(text) <= YES_NO_MAX_WORDS and YES_RE.match(text):
        return True
    if NO_RE.match(text):
        return False
    return _classifier_says(nlu, "affirm")


def is_deny(nlu: Any) -> bool:
    """A "no" answer: a short reply starting with no / nope / not really ..., or the classifier says ``deny``."""
    text = str(getattr(nlu, "text", ""))
    if _words(text) <= YES_NO_MAX_WORDS and NO_RE.match(text):
        return True
    if YES_RE.match(text):
        return False
    return _classifier_says(nlu, "deny")


def explicit_human_request(text: str) -> bool:
    """Rule 1's regex part: a human word + a request verb, not negated."""
    return bool(HUMAN_RE.search(text) and REQUEST_VERB_RE.search(text) and not NEGATED_HUMAN_RE.search(text))


class EscalationPolicy:
    """Rules 1–7 of spec §7.12 (see module docstring)."""

    def __init__(self, cfg: dict[str, Any] | None = None, schema: Any = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        if schema is None:
            from chatbot.dialogue.schema import DialogueSchema

            schema = DialogueSchema.load()
        self.schema = schema
        esc = cfg.get("escalation", {})
        self.always = set(esc.get("always_escalate_intents", [])) | {
            n for n, s in schema.intents.items() if s.type == "ESCALATE"}
        self.max_fallbacks = int(esc.get("max_consecutive_fallbacks", 2))
        self.frustration_single = float(esc.get("frustration_single_turn", 0.9))
        self.frustration_two = float(esc.get("frustration_two_turns", 0.75))
        self.low_conf_sensitive = float(esc.get("low_confidence_sensitive", 0.6))
        self.sensitive = set(esc.get("sensitive_intents", []))
        self.clarify_max_denials = int(esc.get("clarify_max_denials", 2))
        self.max_attempts = int(cfg.get("slots", {}).get("max_attempts_per_slot", 3))

    # --- helpers --------------------------------------------------------------------------------------
    def always_escalates(self, intent: str | None) -> bool:
        return bool(intent) and intent in self.always

    def details_complete(self, state: Any) -> bool:
        """The active intent's details are collected (rule 2): see module docstring."""
        spec = self.schema.spec(state.active_intent)
        if spec is None or state.pending_slot is not None:
            return False
        if any(s not in state.slots for s in spec.required_slots):
            return False
        return all(s in state.slots or s in state.asked_optional for s in spec.optional_slots)

    def priority_for(self, intent: str | None, state: Any) -> str:
        history = list(getattr(state, "frustration_history", []) or [])
        if intent in HIGH_PRIORITY_INTENTS and history and max(history) >= HIGH_FRUSTRATION_FOR_PRIORITY:
            return "high"
        return "medium"

    # --- rules ----------------------------------------------------------------------------------------
    def explicit_request(self, nlu: Any, state: Any) -> EscalationDecision | None:
        intent = getattr(nlu, "classifier_intent", "") or getattr(nlu, "intent", "")
        if intent == "contact_human_agent" and float(getattr(nlu, "confidence", 0.0)) >= EXPLICIT_MIN_CONFIDENCE:
            return EscalationDecision(True, "explicit_request", "high")
        if explicit_human_request(str(getattr(nlu, "text", ""))):
            return EscalationDecision(True, "explicit_request", "high")
        return None

    def always_escalate_intent(self, nlu: Any, state: Any) -> EscalationDecision | None:
        if self.always_escalates(state.active_intent) and self.details_complete(state):
            return EscalationDecision(True, "always_escalate_intent", self.priority_for(state.active_intent, state))
        return None

    def repeated_fallback(self, nlu: Any, state: Any) -> EscalationDecision | None:
        if state.fallback_count >= self.max_fallbacks:
            return EscalationDecision(True, "repeated_fallback", "medium")
        return None

    def frustration(self, nlu: Any, state: Any) -> EscalationDecision | None:
        predicted = getattr(nlu, "intent", None)
        if self.always_escalates(state.active_intent) or (
                self.always_escalates(predicted) and not getattr(nlu, "is_oos", False)):
            return None                     # an escalation is planned: collect the details first (D4)
        h = list(state.frustration_history)
        if h and h[-1] >= self.frustration_single:
            return EscalationDecision(True, "frustration", "high")
        if len(h) >= 2 and h[-1] >= self.frustration_two and h[-2] >= self.frustration_two:
            return EscalationDecision(True, "frustration", "high")
        return None

    def slot_validation_failed(self, nlu: Any, state: Any) -> EscalationDecision | None:
        if any(int(n) >= self.max_attempts for n in state.slot_attempts.values()):
            return EscalationDecision(True, "slot_validation_failed", "medium")
        return None

    def low_confidence_sensitive(self, nlu: Any, state: Any) -> EscalationDecision | None:
        if state.feedback_kind == "clarify_intent":
            if is_deny(nlu) and state.clarify_denials + 1 >= self.clarify_max_denials:
                return EscalationDecision(True, "low_confidence_sensitive", "low")
            return None
        intent = getattr(nlu, "intent", None)
        if (state.phase == "IDLE" and intent in self.sensitive and not getattr(nlu, "is_oos", False)
                and float(getattr(nlu, "confidence", 1.0)) < self.low_conf_sensitive):
            return EscalationDecision(False, "low_confidence_sensitive", "low", clarify=True, intent=intent)
        return None

    def backend_not_allowed(self, nlu: Any, state: Any) -> EscalationDecision | None:
        if state.feedback_kind == "backend_alternative" and is_deny(nlu):
            return EscalationDecision(True, "backend_not_allowed", "medium")
        return None

    def check(self, nlu: Any, state: Any) -> EscalationDecision:
        """The first matching rule's decision (rule 6 may return a non-escalating ``clarify`` decision)."""
        for rule in (self.explicit_request, self.always_escalate_intent, self.repeated_fallback, self.frustration,
                     self.slot_validation_failed, self.low_confidence_sensitive, self.backend_not_allowed):
            decision = rule(nlu, state)
            if decision is not None:
                return decision
        return NO_ESCALATION
