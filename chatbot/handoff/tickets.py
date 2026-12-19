"""File-based ticket store and live message channel between customer and agent.

Course topic: Chatbots — human handoff: the bot passes the conversation, a
structured summary and the collected details to a human agent, then relays
messages both ways. Supporting code (stdlib only, no NLP technique).
Spec §7.12 ``tickets.py``.

Files (``paths.handoff``, git-ignored because they hold PII):

* ``tickets.jsonl`` — append-only, one JSON snapshot of a ticket per event
  (``created`` / ``assigned`` / ``updated`` / ``closed``); the latest event of
  a ticket wins. Fields: ``ticket_id`` (``T-YYYYMMDD-XXXX``), ``session_id``,
  ``created_at``, ``status`` (open | assigned | closed | queued_noncritical),
  ``priority``, ``reason``, ``intent``, ``live``, ``customer``, ``slots``,
  ``summary``, ``transcript``, ``agent``, ``resolution``.
* ``messages/<ticket_id>.jsonl`` — ``{"seq", "ts", "sender": user | agent |
  system, "text"}``.

Two processes (the customer CLI and the agent console) share the files, so
every write is a single appended line and readers skip a partially written
last line (:func:`chatbot.utils.io.iter_jsonl`). Live tickets are ``open``;
non-urgent tickets (TICKET intents) and handoffs outside the support hours of
``company_info.json`` are ``queued_noncritical`` (no live chat).
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from chatbot.utils.io import append_jsonl, ensure_dir, read_jsonl

logger = logging.getLogger(__name__)

STATUSES = ("open", "assigned", "closed", "queued_noncritical")
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}
TICKET_ID_RE = re.compile(r"^T-\d{8}-\d{4}$")
DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def company_timezone(company: Mapping[str, Any]) -> timezone:
    hours = company.get("support", {}).get("hours", {})
    return timezone(timedelta(hours=float(hours.get("utc_offset_hours", 0))))


def within_support_hours(now: datetime, company: Mapping[str, Any]) -> bool:
    """True when ``now`` is a support day between start and end (company local time)."""
    hours = company.get("support", {}).get("hours", {})
    if not hours:
        return True
    local = now.astimezone(company_timezone(company)) if now.tzinfo else now
    if DAY_NAMES[local.weekday()] not in hours.get("days", DAY_NAMES):
        return False
    hhmm = local.strftime("%H:%M")
    return str(hours.get("start", "00:00")) <= hhmm < str(hours.get("end", "24:00"))


def sort_for_agent(tickets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Priority (high > medium > low), then oldest first (spec §7.15 agent console)."""
    return sorted(tickets, key=lambda t: (PRIORITY_ORDER.get(str(t.get("priority")), 3), str(t.get("created_at"))))


def _default_clock() -> datetime:
    return datetime.now().astimezone()


class TicketStore:
    """Tickets and message channels under one folder (see module docstring)."""

    def __init__(self, root: str | Path | None = None, cfg: dict[str, Any] | None = None,
                 clock: Callable[[], datetime] | None = None) -> None:
        if root is None:
            from chatbot.config import get_path

            root = get_path("handoff", cfg)
        self.root = Path(root)
        self.tickets_path = self.root / "tickets.jsonl"
        self.messages_dir = self.root / "messages"
        self.clock = clock or _default_clock

    def _ts(self) -> str:
        return self.clock().isoformat(timespec="microseconds")

    # --- tickets ----------------------------------------------------------------------------------------
    def _events(self) -> list[dict[str, Any]]:
        return read_jsonl(self.tickets_path)

    def _new_id(self) -> str:
        day = self.clock().strftime("%Y%m%d")
        taken = {e.get("ticket_id") for e in self._events()}
        n = sum(1 for t in taken if str(t).startswith(f"T-{day}-")) + 1
        while f"T-{day}-{n:04d}" in taken:
            n += 1
        return f"T-{day}-{n:04d}"

    def _append(self, ticket: dict[str, Any], event: str) -> dict[str, Any]:
        row = {**ticket, "event": event, "event_ts": self._ts()}
        ensure_dir(self.root)
        append_jsonl(self.tickets_path, row)
        return row

    def create_ticket(self, state: Any, decision: Any = None, live: bool = True, summary: str = "",
                      intent: str | None = None) -> str:
        """A new ticket from the dialogue state; ``live`` -> ``open`` (agent chat), else ``queued_noncritical``."""
        tid = self._new_id()
        ticket = {
            "ticket_id": tid, "session_id": getattr(state, "session_id", ""), "created_at": self._ts(),
            "status": "open" if live else "queued_noncritical", "live": bool(live),
            "priority": getattr(decision, "priority", None) or "low",
            "reason": getattr(decision, "reason", None) or "ticket_intent",
            "intent": intent or getattr(state, "active_intent", None),
            "customer": dict(getattr(state, "customer", {}) or {}), "slots": dict(getattr(state, "slots", {}) or {}),
            "summary": summary, "transcript": list(getattr(state, "transcript", []) or []),
            "agent": None, "resolution": None,
        }
        self._append(ticket, "created")
        logger.info("Ticket %s created (%s, priority %s, reason %s)", tid, ticket["status"], ticket["priority"],
                    ticket["reason"])
        return tid

    def get(self, ticket_id: str) -> dict[str, Any] | None:
        latest = None
        for e in self._events():
            if e.get("ticket_id") == ticket_id:
                latest = e
        return latest

    def list_tickets(self, status: str | None = None) -> list[dict[str, Any]]:
        """The latest snapshot of every ticket (optionally of one status), in creation order."""
        latest: dict[str, dict[str, Any]] = {}
        for e in self._events():
            if e.get("ticket_id"):
                latest[e["ticket_id"]] = e
        out = list(latest.values())
        return [t for t in out if status is None or t.get("status") == status]

    def update(self, ticket_id: str, event: str = "updated", **changes: Any) -> dict[str, Any]:
        """Append a new snapshot of ``ticket_id`` with ``changes`` (KeyError if unknown)."""
        ticket = self.get(ticket_id)
        if ticket is None:
            raise KeyError(f"unknown ticket {ticket_id}")
        if "status" in changes and changes["status"] not in STATUSES:
            raise ValueError(f"unknown status {changes['status']!r}")
        ticket = {k: v for k, v in ticket.items() if k not in ("event", "event_ts")}
        ticket.update(changes)
        return self._append(ticket, event)

    def assign(self, ticket_id: str, agent_name: str) -> dict[str, Any]:
        row = self.update(ticket_id, "assigned", status="assigned", agent=agent_name)
        self.post_message(ticket_id, "system", f"{agent_name} joined the conversation.")
        return row

    def close(self, ticket_id: str, resolution_note: str = "") -> dict[str, Any]:
        """Close with a resolution note. The note is posted to the channel BEFORE the status changes, so a
        reader that sees the ticket closed and then reads the messages always gets the note (the customer
        CLI polls in that order)."""
        if self.get(ticket_id) is None:
            raise KeyError(f"unknown ticket {ticket_id}")
        self.post_message(ticket_id, "system", f"Ticket closed: {resolution_note}".strip())
        return self.update(ticket_id, "closed", status="closed", resolution=resolution_note,
                           closed_at=self._ts())

    # --- message channel --------------------------------------------------------------------------------
    def _messages_path(self, ticket_id: str) -> Path:
        if not TICKET_ID_RE.match(ticket_id):           # never build a path from an arbitrary string
            raise ValueError(f"bad ticket id {ticket_id!r}")
        return self.messages_dir / f"{ticket_id}.jsonl"

    def post_message(self, ticket_id: str, sender: str, text: str) -> dict[str, Any]:
        if sender not in ("user", "agent", "system"):
            raise ValueError(f"bad sender {sender!r}")
        path = self._messages_path(ticket_id)
        ensure_dir(path.parent)
        msg = {"seq": len(read_jsonl(path)), "ts": self._ts(), "sender": sender, "text": str(text)}
        append_jsonl(path, msg)
        return msg

    def read_messages(self, ticket_id: str, since_ts: str | None = None,
                      since_seq: int | None = None) -> list[dict[str, Any]]:
        """Messages after ``since_ts`` (ISO time, exclusive) and/or after sequence number ``since_seq``."""
        out = []
        for m in read_jsonl(self._messages_path(ticket_id)):
            if since_ts is not None and str(m.get("ts", "")) <= since_ts:
                continue
            if since_seq is not None and int(m.get("seq", -1)) <= since_seq:
                continue
            out.append(m)
        return out
