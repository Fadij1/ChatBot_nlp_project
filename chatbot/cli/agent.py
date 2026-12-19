"""The customer care executive console (``scripts/agent.py``): pick up handoff tickets and chat live.

Course topic: Chatbots — human-in-the-loop handoff: the agent receives the
bot's structured ticket summary (extractive and, on the GPU profile,
abstractive), reads the transcript and continues the conversation with the
customer. Spec §7.15 ``scripts/agent.py`` (supporting code, stdlib only).

Commands (:meth:`AgentConsole.handle_command`):

* ``list`` — tickets that are not closed, sorted by priority (high > medium >
  low) then age; ``list all`` includes closed ones. Each row gets a number.
* ``open <ticket>`` — by id (``T-20261214-0042``), by its last digits
  (``0042``) or by its row number in the last list (``1``, ``2``, ...). An ``open`` ticket is
  assigned to this agent (the customer sees "Omar joined the conversation.").
  Prints the full ticket summary (spec §7.12), then the last
  ``handoff.transcript_lines`` (20) lines of the conversation, then streams
  the customer's new messages.
* ``reply <text>`` — or just type while a ticket is open.
* ``close <note>`` — closes the ticket with a resolution note (the customer
  CLI prints it and hands the customer back to the bot).
* ``back`` — leave the ticket (it stays assigned); ``help``; ``quit``.

A background thread (:class:`~chatbot.cli.console.Poller`, every
``handoff.poll_interval_sec``) prints the new customer / system messages of
the open ticket and announces new live tickets while none is open. Queued
tickets (outside support hours or non-urgent) have no live chat: they can be
read and closed, not replied to.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import Any, Callable

from chatbot.cli.console import Console, Poller
from chatbot.handoff.tickets import TICKET_ID_RE, TicketStore, sort_for_agent

logger = logging.getLogger(__name__)

HELP = """Commands:
  list [all]          tickets by priority, then age (all: closed ones too)
  open <ticket>       id, its last 4 digits, or row number from the list
  reply <text>        send a message (or just type while a ticket is open)
  close <note>        close the open ticket with a resolution note
  back                leave the ticket (it stays assigned to you)
  help | quit"""
LIVE_STATUSES = ("open", "assigned")


def _age(created_at: str | None, now: datetime) -> str:
    try:
        created = datetime.fromisoformat(str(created_at))
        if created.tzinfo is None and now.tzinfo is not None:
            created = created.replace(tzinfo=now.tzinfo)
        sec = max(0, int((now - created).total_seconds()))
    except (TypeError, ValueError):
        return "?"
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m"
    if sec < 86400:
        return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"
    return f"{sec // 86400}d"


class AgentConsole:
    """One agent's console over a :class:`TicketStore` (see module docstring)."""

    def __init__(self, name: str, tickets: TicketStore, console: Console | None = None,
                 poll_interval: float = 1.0, transcript_lines: int = 20, bot_name: str = "Nova",
                 clock: Callable[[], datetime] | None = None) -> None:
        self.name = name
        self.tickets = tickets
        self.console = console or Console(prompt=f"{name}> ")
        self.transcript_lines = int(transcript_lines)
        self.bot_name = bot_name
        self.clock = clock or (lambda: datetime.now().astimezone())
        self.lock = threading.RLock()
        self.current: str | None = None             # the open ticket
        self.last_seq = -1                          # last channel message shown for it
        self.last_list: list[str] = []
        self.known: set[str] = {t["ticket_id"] for t in tickets.list_tickets()}
        self.poller = Poller(self.poll_once, poll_interval, name="agent-poller", on_error=self._poll_error)

    def _poll_error(self, exc: BaseException) -> None:
        logger.warning("Agent polling failed: %s", exc)

    @staticmethod
    def _customer_name(ticket: dict[str, Any]) -> str:
        c = ticket.get("customer") or {}
        return str(c.get("customer_name") or "customer")

    def _first_name(self, ticket: dict[str, Any]) -> str:
        return self._customer_name(ticket).split()[0]

    # --- commands ----------------------------------------------------------------------------------------
    def handle_command(self, line: str) -> bool:
        """Run one console line; False on ``quit``."""
        line = line.strip()
        if not line:
            return True
        cmd, _, arg = line.partition(" ")
        cmd, arg = cmd.lower(), arg.strip()
        with self.lock:
            if cmd in ("quit", "exit"):
                return False
            if cmd in ("help", "?"):
                self.console.print(HELP)
            elif cmd == "list":
                self.cmd_list(show_all=arg.lower() == "all")
            elif cmd == "open":
                self.cmd_open(arg)
            elif cmd == "reply":
                self.cmd_reply(arg)
            elif cmd == "close":
                self.cmd_close(arg)
            elif cmd == "back":
                self.cmd_back()
            elif self.current is not None:
                self.cmd_reply(line)                            # plain text = a reply to the open ticket
            else:
                self.console.print(f"Unknown command {cmd!r}. Type 'help'.")
        return True

    def cmd_list(self, show_all: bool = False) -> list[dict[str, Any]]:
        rows = [t for t in self.tickets.list_tickets() if show_all or t.get("status") != "closed"]
        rows = sort_for_agent(rows)
        self.last_list = [t["ticket_id"] for t in rows]
        self.known |= set(self.last_list)
        if not rows:
            self.console.print("No tickets." if show_all else "No open tickets. ('list all' shows closed ones)")
            return rows
        now = self.clock()
        out = [f"{'#':>3}  {'ticket':<16} {'priority':<8} {'status':<18} {'age':>6}  {'intent':<22} customer / reason"]
        for i, t in enumerate(rows, 1):
            status = str(t.get("status"))
            if status == "assigned" and t.get("agent"):
                status = f"assigned:{t['agent']}"
            out.append(f"{i:>3}  {t['ticket_id']:<16} {str(t.get('priority', '-')).upper():<8} {status:<18} "
                       f"{_age(t.get('created_at'), now):>6}  {str(t.get('intent') or '-'):<22} "
                       f"{self._customer_name(t)} / {t.get('reason') or '-'}")
        self.console.print(*out)
        return rows

    def _resolve(self, arg: str) -> str | None:
        arg = arg.strip()
        if not arg:
            return self.current
        if TICKET_ID_RE.match(arg.upper()):
            return arg.upper()
        if arg.isdigit():
            ids = [t["ticket_id"] for t in self.tickets.list_tickets()]
            matches = [i for i in ids if i.endswith(f"-{int(arg):04d}")]
            if len(arg) <= 3 and 1 <= int(arg) <= len(self.last_list):
                return self.last_list[int(arg) - 1]               # a row number of the last list wins
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                self.console.print(f"Several tickets end with {arg}: {', '.join(matches)} - use the full id.")
                return None
        self.console.print(f"No ticket {arg!r}. Type 'list'.")
        return None

    def transcript_view(self, ticket: dict[str, Any]) -> tuple[list[str], int]:
        """The conversation (bot transcript + live channel) as lines, and the channel's last sequence number."""
        first = self._first_name(ticket)
        lines: list[str] = []
        for turn in ticket.get("transcript") or []:
            role, text = turn.get("role"), turn.get("text", "")
            label = {"user": first, "bot": self.bot_name}.get(str(role), "Agent" if role == "agent" else "system")
            lines.append(f"  {label}: {text}")
        last_seq = -1
        for m in self.tickets.read_messages(ticket["ticket_id"]):
            last_seq = max(last_seq, int(m.get("seq", last_seq)))
            lines.append(f"  {self._message_line(m, ticket)}")
        return lines, last_seq

    def _message_line(self, msg: dict[str, Any], ticket: dict[str, Any]) -> str:
        sender = msg.get("sender")
        if sender == "user":
            return f"[{self._first_name(ticket)}]: {msg.get('text', '')}"
        if sender == "agent":
            return f"[Agent {ticket.get('agent') or self.name}]: {msg.get('text', '')}"
        return f"[system] {msg.get('text', '')}"

    def cmd_open(self, arg: str) -> dict[str, Any] | None:
        tid = self._resolve(arg) if arg else None
        if not arg:
            self.console.print("Usage: open <ticket>")
            return None
        ticket = self.tickets.get(tid) if tid else None
        if ticket is None:
            if tid:
                self.console.print(f"No ticket {tid}.")
            return None
        status = ticket.get("status")
        if status == "open":
            ticket = self.tickets.assign(tid, self.name)
        elif status == "assigned" and ticket.get("agent") not in (None, self.name):
            self.console.print(f"(taking over from {ticket.get('agent')})")
            ticket = self.tickets.assign(tid, self.name)
        self.current = tid
        lines, self.last_seq = self.transcript_view(ticket)
        head = (f"=== {tid} | {str(ticket.get('priority', '-')).upper()} | {ticket.get('status')} | "
                f"opened {_age(ticket.get('created_at'), self.clock())} ago ===")
        out = [head, str(ticket.get("summary") or "(no summary)"), "",
               f"--- last {min(self.transcript_lines, len(lines))} of {len(lines)} lines ---"]
        out += lines[-self.transcript_lines:] if self.transcript_lines > 0 else []
        if ticket.get("status") == "closed":
            out.append(f"--- closed: {ticket.get('resolution') or '-'} (read only) ---")
        elif ticket.get("status") == "queued_noncritical":
            out.append("--- queued ticket: no live chat (the customer is not waiting); 'close <note>' when handled ---")
        else:
            out.append(f"--- live chat with {self._customer_name(ticket)}: type to reply, 'close <note>', 'back' ---")
        self.console.print(*out)
        return ticket

    def cmd_reply(self, text: str) -> dict[str, Any] | None:
        if self.current is None:
            self.console.print("No ticket open. Use 'open <ticket>' first.")
            return None
        if not text:
            self.console.print("Usage: reply <text>")
            return None
        ticket = self.tickets.get(self.current) or {}
        if ticket.get("status") not in LIVE_STATUSES:
            self.console.print(f"{self.current} is {ticket.get('status')}: no live chat, nothing sent.")
            return None
        msg = self.tickets.post_message(self.current, "agent", text)
        self.last_seq = max(self.last_seq, int(msg["seq"]))          # our own message is not echoed back
        return msg

    def cmd_close(self, note: str) -> dict[str, Any] | None:
        if self.current is None:
            self.console.print("No ticket open. Use 'open <ticket>' first.")
            return None
        ticket = self.tickets.get(self.current) or {}
        if ticket.get("status") == "closed":
            self.console.print(f"{self.current} is already closed.")
            return None
        note = note or "Resolved by the customer care team."
        row = self.tickets.close(self.current, note)
        self.console.print(f"{self.current} closed: {note}")
        self.current, self.last_seq = None, -1
        return row

    def cmd_back(self) -> None:
        if self.current is not None:
            self.console.print(f"Left {self.current} (still assigned to you).")
        self.current, self.last_seq = None, -1

    # --- background polling --------------------------------------------------------------------------------
    def poll_once(self) -> list[str]:
        """New customer / system messages of the open ticket, or new live tickets; printed and returned."""
        with self.lock:
            lines: list[str] = []
            if self.current is not None:
                ticket = self.tickets.get(self.current) or {"ticket_id": self.current}
                for m in self.tickets.read_messages(self.current, since_seq=self.last_seq):
                    self.last_seq = max(self.last_seq, int(m.get("seq", self.last_seq)))
                    if m.get("sender") == "agent":
                        continue                                    # typed here (or by a colleague)
                    lines.append(self._message_line(m, ticket))
            else:
                for t in sort_for_agent(self.tickets.list_tickets()):
                    if t["ticket_id"] in self.known:
                        continue
                    self.known.add(t["ticket_id"])
                    if t.get("status") == "open":
                        lines.append(f"* New ticket {t['ticket_id']} | {str(t.get('priority')).upper()} | "
                                     f"{t.get('intent') or '-'} | {self._customer_name(t)} - 'open {t['ticket_id']}'")
            self.console.async_print(*lines)
            return lines

    def run(self, input_fn: Callable[[str], str] = input, start_poller: bool = True) -> int:
        """The command loop until ``quit``, Ctrl+C or end of input."""
        self.console.print(f"NovaTech agent console - signed in as {self.name}. Type 'help' for commands.")
        self.cmd_list()
        if start_poller:
            self.poller.start()
        try:
            while True:
                self.console.prompt = f"{self.name}{'@' + self.current if self.current else ''}> "
                if not self.handle_command(self.console.read(input_fn)):
                    break
        except (KeyboardInterrupt, EOFError):
            self.console.print("")
        finally:
            self.poller.stop()
        self.console.print("Signed out.")
        return 0


def build_agent_console(name: str, console: Console | None = None, handoff_dir: str | None = None,
                        cfg: dict[str, Any] | None = None) -> AgentConsole:
    """An :class:`AgentConsole` over the configured ticket folder (``--handoff-dir`` overrides it)."""
    from chatbot.config import load_company_info, load_config

    cfg = cfg if cfg is not None else load_config()
    tickets = TicketStore(handoff_dir, cfg=cfg) if handoff_dir else TicketStore(cfg=cfg)
    hc = cfg.get("handoff", {})
    try:
        bot_name = str(load_company_info().get("bot_name", "Nova"))
    except Exception:  # noqa: BLE001
        bot_name = "Nova"
    return AgentConsole(name, tickets, console, poll_interval=float(hc.get("poll_interval_sec", 1.0)),
                        transcript_lines=int(hc.get("transcript_lines", 20)), bot_name=bot_name)
