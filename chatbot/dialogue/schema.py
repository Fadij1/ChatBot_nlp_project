"""Intent schema: what each intent needs before the bot can act on it.

Course topic: Chatbots — frame-based (slot-filling) dialogue: every task is a
frame with required / optional slots, an optional yes/no confirmation and a
backend action. Spec §7.11 (``config/intents_schema.json``).

:class:`DialogueSchema` wraps the JSON file: ``spec(intent)`` gives an
:class:`IntentSpec` (type INFO / ACTION / TICKET / ESCALATE / META, slots,
``confirm``, ``kb_docs``, ``backend_action``, ``uses_customer_email``,
``kb_tips_first``). :data:`INTENT_LABELS` names each request in plain words
for the bot's replies ("I'll come back to *changing your shipping address*").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

INTENT_TYPES = ("INFO", "ACTION", "TICKET", "ESCALATE", "META")

INTENT_LABELS: dict[str, str] = {
    "track_order": "tracking your order", "cancel_order": "cancelling your order",
    "change_order": "changing your order", "change_shipping_address": "changing your shipping address",
    "set_up_shipping_address": "setting up your shipping address", "check_invoice": "your invoice",
    "get_invoice": "getting your invoice", "check_cancellation_fee": "the cancellation fee question",
    "check_payment_methods": "the payment methods question", "check_refund_policy": "the refund policy question",
    "delivery_options": "the delivery options question", "delivery_period": "the delivery time question",
    "place_order": "placing an order", "get_refund": "your refund request", "track_refund": "tracking your refund",
    "create_account": "creating an account", "edit_account": "editing your account",
    "switch_account": "switching your account", "delete_account": "deleting your account",
    "recover_password": "recovering your password", "registration_problems": "the registration problem",
    "newsletter_subscription": "the newsletter", "review": "your review",
    "contact_customer_service": "contacting customer service", "contact_human_agent": "talking to an agent",
    "complaint": "your complaint", "payment_issue": "the payment issue", "technical_issue": "the technical issue",
    "warranty_claim": "your warranty claim",
}


@dataclass(frozen=True)
class IntentSpec:
    """One intent of ``intents_schema.json``."""

    name: str
    type: str
    required_slots: tuple[str, ...] = ()
    optional_slots: tuple[str, ...] = ()
    confirm: bool = False
    kb_docs: tuple[str, ...] = ()
    backend_action: str | None = None
    uses_customer_email: bool = False
    kb_tips_first: bool = False

    @property
    def all_slots(self) -> tuple[str, ...]:
        return self.required_slots + tuple(s for s in self.optional_slots if s not in self.required_slots)

    @property
    def label(self) -> str:
        return INTENT_LABELS.get(self.name, self.name.replace("_", " "))


@dataclass
class DialogueSchema:
    """All intents and slots of the schema file."""

    intents: dict[str, IntentSpec]
    slots: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DialogueSchema":
        intents: dict[str, IntentSpec] = {}
        for name, s in raw.get("intents", {}).items():
            typ = str(s.get("type", "INFO")).upper()
            if typ not in INTENT_TYPES:
                raise ValueError(f"intent {name!r}: unknown type {typ!r}")
            intents[name] = IntentSpec(
                name=name, type=typ, required_slots=tuple(s.get("required_slots", [])),
                optional_slots=tuple(s.get("optional_slots", [])), confirm=bool(s.get("confirm", False)),
                kb_docs=tuple(s.get("kb_docs", [])), backend_action=s.get("backend_action"),
                uses_customer_email=bool(s.get("uses_customer_email", False)),
                kb_tips_first=bool(s.get("kb_tips_first", False)))
        return cls(intents, dict(raw.get("slots", {})))

    @classmethod
    def load(cls) -> "DialogueSchema":
        from chatbot.config import load_intents_schema

        return cls.from_dict(load_intents_schema())

    def spec(self, intent: str | None) -> IntentSpec | None:
        return self.intents.get(intent) if intent else None

    def type_of(self, intent: str | None) -> str | None:
        s = self.spec(intent)
        return s.type if s else None

    def is_meta(self, intent: str | None) -> bool:
        return self.type_of(intent) == "META"

    def is_task(self, intent: str | None) -> bool:
        """A real customer request (a known, non-META intent)."""
        t = self.type_of(intent)
        return t is not None and t != "META"

    def slot_kind(self, slot: str) -> str:
        return str(self.slots.get(slot, {}).get("kind", "structured"))

    def is_free_text(self, slot: str) -> bool:
        return self.slot_kind(slot) == "free_text"

    def label(self, intent: str | None) -> str:
        s = self.spec(intent)
        return s.label if s else "your request"
