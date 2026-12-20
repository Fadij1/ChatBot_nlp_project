"""Dialogue state: everything the bot remembers about one conversation.

Course topic: Chatbots — dialogue state tracking for a frame-based,
task-oriented dialogue system (phase of the state machine, active frame and
its slots, interrupted tasks, conversation history). Spec §7.11 ``state.py``.

:class:`DialogueState` holds the spec's fields (session id, phase, customer,
onboarding queue, active intent, slots, pending slot, attempts, intent
stack, consecutive fallbacks, frustration and intent histories, transcript,
ticket id, timestamps) plus the few the policy needs to stay a pure function
of the state (see :mod:`chatbot.dialogue.manager`):

* ``feedback_kind`` — which yes/no question is open in phase
  ``AWAITING_FEEDBACK``: ``kb_tips`` (technical issue: did the tips help?),
  ``offer_agent`` (talk to a person now?), ``backend_alternative`` (an action
  was not allowed: does the alternative work?), ``clarify_intent`` (a
  sensitive intent at low confidence) or ``options`` (the ELIZA numbered
  options after a fallback);
* ``saved_slots`` — the slots of every interrupted intent on ``intent_stack``;
* ``pending_escalation`` — a handoff waiting for the missing customer details;
* ``events`` — what happened (backend calls, tickets, handoffs, resolved
  requests), read by the end-to-end evaluation (E8).

Transcript turns are ``{"role": "user" | "bot" | "agent" | "system", "text",
"ts", "nlu"?, "frustration"?}``. :meth:`DialogueState.save` writes
``data/sessions/<session_id>.json`` atomically (temp file + ``os.replace``).
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

PHASES = ("ONBOARDING", "IDLE", "COLLECTING", "CONFIRMING", "AWAITING_FEEDBACK", "HANDOFF", "CLOSED")
FEEDBACK_KINDS = ("kb_tips", "offer_agent", "backend_alternative", "clarify_intent", "options")
ONBOARDING_FIELDS = ("customer_name", "email", "phone")
OUTCOME_EVENTS = ("resolved", "backend", "ticket", "handoff")      # events that carry a slot snapshot


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def new_customer() -> dict[str, Any]:
    return {"customer_name": None, "email": None, "phone": None, "verified": False}


@dataclass
class DialogueState:
    """The state of one conversation (see module docstring)."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    phase: str = "ONBOARDING"
    customer: dict[str, Any] = field(default_factory=new_customer)
    onboarding_pending: list[str] = field(default_factory=lambda: list(ONBOARDING_FIELDS))
    active_intent: str | None = None
    slots: dict[str, str] = field(default_factory=dict)
    pending_slot: str | None = None
    slot_attempts: dict[str, int] = field(default_factory=dict)
    intent_stack: list[str] = field(default_factory=list)
    fallback_count: int = 0
    frustration_history: list[float] = field(default_factory=list)
    intent_history: list[tuple[str, float]] = field(default_factory=list)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    ticket_id: str | None = None
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    # --- policy bookkeeping (beyond the spec's list; see module docstring) ----------------------------
    request_text: str = ""                        # the message that started the active intent
    active_confidence: float = 0.0
    asked_optional: list[str] = field(default_factory=list)
    saved_slots: dict[str, dict[str, Any]] = field(default_factory=dict)
    feedback_kind: str | None = None
    clarify_intent: str | None = None
    clarify_denials: int = 0
    confirm_denied: bool = False
    asked_anything_else: bool = False
    pending_escalation: dict[str, Any] | None = None
    escalation_reason: str | None = None
    escalation_priority: str | None = None
    handoff_started_at: str | None = None
    wait_notice_sent: bool = False
    context: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    bot_turns: int = 0
    last_personalized_turn: int | None = None

    # --- convenience ----------------------------------------------------------------------------------
    @property
    def first_name(self) -> str | None:
        name = self.customer.get("customer_name")
        return str(name).split()[0] if name else None

    @property
    def onboarded(self) -> bool:
        return not self.onboarding_pending

    def add_turn(self, role: str, text: str, ts: str, **extra: Any) -> None:
        self.transcript.append({"role": role, "text": text, "ts": ts, **extra})
        self.updated_at = ts

    def add_event(self, kind: str, ts: str, **data: Any) -> None:
        """Record an event; outcome events also keep a copy of the slots (the task clears them, E8 scores them)."""
        if kind in OUTCOME_EVENTS and "slots" not in data:
            data["slots"] = dict(self.slots)
        self.events.append({"type": kind, "ts": ts, **data})

    def outcome(self) -> str:
        """``handed_off`` > ``ticket_created`` > ``resolved_by_bot`` > ``unresolved`` over all events."""
        kinds = {e["type"] for e in self.events}
        if "handoff" in kinds:
            return "handed_off"
        if "ticket" in kinds:
            return "ticket_created"
        return "resolved_by_bot" if "resolved" in kinds else "unresolved"

    def clear_task(self) -> None:
        """Forget the active request (the customer, history and stack stay)."""
        self.active_intent = None
        self.slots = {}
        self.pending_slot = None
        self.slot_attempts = {}
        self.request_text = ""
        self.active_confidence = 0.0
        self.asked_optional = []
        self.feedback_kind = None
        self.confirm_denied = False
        self.context.pop("subscribe", None)

    # --- (de)serialisation ------------------------------------------------------------------------------
    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["intent_history"] = [[i, c] for i, c in self.intent_history]
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "DialogueState":
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        kwargs["intent_history"] = [(str(i), float(c)) for i, c in data.get("intent_history", [])]
        state = cls(**kwargs)
        if state.phase not in PHASES:
            raise ValueError(f"unknown phase {state.phase!r}")
        return state

    def save(self, sessions_dir: str | Path) -> Path:
        """Atomic write to ``<sessions_dir>/<session_id>.json``."""
        from chatbot.utils.io import write_json

        return write_json(Path(sessions_dir) / f"{self.session_id}.json", self.to_json())

    @classmethod
    def load(cls, session_id: str, sessions_dir: str | Path) -> "DialogueState":
        from chatbot.utils.io import read_json

        return cls.from_json(read_json(Path(sessions_dir) / f"{session_id}.json"))
