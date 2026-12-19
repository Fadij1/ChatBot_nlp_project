"""The customer chat CLI (``scripts/chat.py``): Nova in a terminal, with a live human handoff.

Course topic: Chatbots — a complete dialogue system front end: each customer
line goes through the NLU pipeline (pre-processing, intent classification
with out-of-scope detection, entities, sentiment) and the dialogue manager;
during a handoff the conversation is relayed to a human agent. Spec §7.15
``scripts/chat.py`` and §7.12 "Handoff user experience".

* :class:`CustomerChat` — the loop. It prints the bot's welcome, sends every
  line to :meth:`DialogueManager.handle` and prints the replies as
  ``Nova: ...``. ``--debug`` adds, after each message, the intent with its
  confidence, the top 3, the entities, the sentiment and the latency.
* Handoff mode: when the state enters phase HANDOFF a background thread
  (:class:`~chatbot.cli.console.Poller`) calls
  :meth:`DialogueManager.poll_handoff` every ``handoff.poll_interval_sec``
  and prints ``[Agent Omar]: ...``; the customer's lines are posted to the
  ticket channel by the manager. When the agent closes the ticket the CLI
  prints the closing note and "Nova is back. Anything else?". One lock
  serialises the main thread and the poller around the dialogue state.
* Ctrl+C (or end of input) saves the state and exits cleanly; in a live
  handoff the agent is told that the customer disconnected. ``--session <id>``
  resumes a saved conversation (or starts one with that id).
* :func:`build_chat` loads the NLU behind a "Loading models..." spinner
  (``--no-transformers``: the CPU profile without Transformer NLU models; the
  rest of the bot then follows the CPU profile too), then runs the warm-up
  turns of the NLU and of the KB QA / retriever (P-G5), so the first message
  is as fast as the next ones. ``--debug`` prints :func:`runtime_report`:
  the device of every model and the VRAM in use (spec §18.10).
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

from chatbot.cli.console import Console, Poller, Spinner

logger = logging.getLogger(__name__)

PROMPT = "You: "


def _fmt_entities(entities: dict[str, Any]) -> str:
    if not entities:
        return "-"
    return ", ".join(f"{k}={getattr(v, 'normalized', v)}" for k, v in entities.items())


def debug_lines(nlu: Any, turn_ms: float, state: Any) -> list[str]:
    """The ``--debug`` view of one parsed message (spec §7.15)."""
    top = ", ".join(f"{i} {float(c):.2f}" for i, c in list(getattr(nlu, "top_k", []) or [])[:3]) or "-"
    intent = getattr(nlu, "intent", "?")
    clf = getattr(nlu, "classifier_intent", "") or intent
    shown = f"{intent} (classifier: {clf})" if getattr(nlu, "overridden", False) else str(intent)
    s = getattr(nlu, "sentiment", None)
    sent = "-"
    if s is not None:
        sent = (f"frustration {float(getattr(s, 'frustration', 0.0)):.2f} | P(neg) {float(getattr(s, 'neg_prob', 0.0)):.2f}"
                f" | lexicon {float(getattr(s, 'lexicon', 0.0)):.2f} | caps {float(getattr(s, 'caps_ratio', 0.0)):.2f}"
                f" | exclaim {float(getattr(s, 'exclaim', 0.0)):.2f} [{getattr(s, 'source', '?')}]")
    invalid = getattr(nlu, "invalid_entities", {}) or {}
    lines = [
        f"  [debug] intent: {shown}  conf {float(getattr(nlu, 'confidence', 0.0)):.3f}"
        f"{'  (out of scope)' if getattr(nlu, 'is_oos', False) else ''}",
        f"  [debug] top-3: {top}",
        f"  [debug] entities: {_fmt_entities(getattr(nlu, 'entities', {}) or {})}"
        + (f" | invalid: {invalid}" if invalid else ""),
        f"  [debug] sentiment: {sent}",
        f"  [debug] latency: NLU {float(getattr(nlu, 'latency_ms', 0.0)):.0f} ms, turn {turn_ms:.0f} ms"
        f" | phase {state.phase}" + (f", waiting for {state.pending_slot}" if state.pending_slot else ""),
    ]
    errors = getattr(nlu, "errors", None)
    if errors:
        lines.append(f"  [debug] NLU errors: {errors}")
    return lines


class CustomerChat:
    """The customer side of the conversation (see module docstring)."""

    def __init__(self, manager: Any, console: Console | None = None, nlu: Any = None, debug: bool = False,
                 poll_interval: float | None = None, bot_name: str | None = None, start_poller: bool = True) -> None:
        self.mgr = manager
        self.nlu = nlu if nlu is not None else getattr(manager, "nlu", None)
        self.console = console or Console(prompt=PROMPT)
        self.debug = debug
        cfg = getattr(manager, "cfg", {}) or {}
        self.poll_interval = float(poll_interval if poll_interval is not None
                                   else cfg.get("handoff", {}).get("poll_interval_sec", 1.0))
        company = getattr(manager, "company", {}) or {}
        self.bot_name = bot_name or str(company.get("bot_name") or "Nova")
        self.start_poller = start_poller
        self.lock = threading.RLock()
        self.state: Any = None
        self.poller = Poller(self.poll_once, self.poll_interval, name="handoff-poller", on_error=self._poll_error)

    # --- output ----------------------------------------------------------------------------------------
    def _bot(self, replies: list[str]) -> list[str]:
        return [f"{self.bot_name}: {r}" for r in replies]

    def _format(self, item: dict[str, Any]) -> str:
        sender, text = item.get("sender"), item.get("text", "")
        if sender == "agent":
            return f"[Agent {item.get('agent') or 'NovaTech'}]: {text}"
        if sender == "system":
            return f"[NovaTech] {text}"
        return f"{self.bot_name}: {text}"

    def _poll_error(self, exc: BaseException) -> None:
        logger.warning("Handoff polling failed: %s", exc)

    # --- session ---------------------------------------------------------------------------------------
    def start(self, session_id: str | None = None) -> Any:
        """Resume ``session_id`` when it was saved, else start a new conversation; print the opening."""
        from chatbot.dialogue.state import DialogueState

        sessions_dir = getattr(self.mgr, "sessions_dir", None)
        saved = Path(sessions_dir) / f"{session_id}.json" if session_id and sessions_dir is not None else None
        if saved is not None and saved.exists():
            self.state = DialogueState.load(str(session_id), sessions_dir)
            if self.state.phase == "CLOSED":                     # a finished chat starts again from IDLE
                self.state.phase = "IDLE" if self.state.onboarded else "ONBOARDING"
            self.console.print(f"(resuming session {self.state.session_id})")
            last = [t for t in self.state.transcript if t.get("role") in ("user", "bot", "agent")][-4:]
            for turn in last:
                who = {"user": "You", "bot": self.bot_name, "agent": f"[Agent {turn.get('agent') or 'NovaTech'}]"}
                self.console.print(f"{who[turn['role']]}: {turn['text']}")
        else:
            self.state, opening = self.mgr.new_session(session_id)
            self.console.print(*self._bot(opening))
        self._sync_poller()
        return self.state

    def _sync_poller(self) -> None:
        if not self.start_poller:
            return
        if self.state is not None and self.state.phase == "HANDOFF":
            self.poller.start()
        elif self.poller.running:
            self.poller.stop(join=False)

    # --- one turn / one poll ----------------------------------------------------------------------------
    def handle_line(self, text: str) -> bool:
        """Send one customer line to the bot and print the replies; False once the chat is closed."""
        text = text.strip()
        if not text:
            return True
        with self.lock:
            t0 = time.perf_counter()
            state = self.state
            if self.nlu is not None:
                try:
                    nlu = self.nlu.parse(text, expected_slot=self.mgr.expected_slot(state),
                                         active_intent=state.active_intent)
                except Exception:  # noqa: BLE001 - R6: the turn still gets a reply
                    logger.exception("NLU failed")
                    from chatbot.dialogue.manager import _empty_nlu

                    nlu = _empty_nlu(text)
            else:
                from chatbot.dialogue.manager import _empty_nlu

                nlu = _empty_nlu(text)
            replies = self.mgr.handle(nlu, state)
            turn_ms = (time.perf_counter() - t0) * 1000.0
            lines = self._bot(replies)
            if self.debug:
                lines = debug_lines(nlu, turn_ms, state) + lines
            self.console.print(*lines)
            self._sync_poller()
            return state.phase != "CLOSED"

    def poll_once(self) -> list[str]:
        """One poll of the handoff channel (the background thread); prints and returns the new lines."""
        with self.lock:
            if self.state is None or self.state.phase != "HANDOFF":
                return []
            lines = [self._format(item) for item in self.mgr.poll_handoff(self.state)]
            self.console.async_print(*lines)
            if self.state.phase != "HANDOFF":
                self.poller.stop(join=False)                     # the agent closed the ticket
            return lines

    def shutdown(self, interrupted: bool = False) -> None:
        """Stop the poller and save the state (Ctrl+C: tell the agent the customer left)."""
        self.poller.stop()
        with self.lock:
            if self.state is None:
                return
            if interrupted:
                self.mgr.customer_disconnected(self.state)
            elif getattr(self.mgr, "sessions_dir", None) is not None:
                try:
                    self.state.save(self.mgr.sessions_dir)
                except Exception as exc:  # noqa: BLE001
                    logger.error("Could not save the session (%s)", exc)

    def run(self, input_fn: Callable[[str], str] = input, session_id: str | None = None) -> int:
        """The read-reply loop until goodbye, ``/quit``, Ctrl+C or end of input. Returns the exit code."""
        if self.state is None:
            self.start(session_id)
        interrupted = False
        try:
            while True:
                line = self.console.read(input_fn)
                if not self.handle_line(line):
                    break
        except KeyboardInterrupt:
            interrupted = True
            self.console.print("")
        except EOFError:
            interrupted = self.state is not None and self.state.phase == "HANDOFF"
        finally:
            self.shutdown(interrupted)
        saved = getattr(self.mgr, "sessions_dir", None) is not None
        self.console.print(f"(session {self.state.session_id} {'saved' if saved else 'ended'}"
                           f"{' - resume with --session ' + self.state.session_id if saved and self.state.phase != 'CLOSED' else ''})")
        return 0


# --- construction (scripts/chat.py) -------------------------------------------------------------------------

def chat_config(cfg: dict[str, Any], ignore_hours: bool = False, handoff_dir: str | None = None,
                sessions_dir: str | None = None) -> dict[str, Any]:
    """A copy of ``cfg`` with the CLI overrides applied."""
    cfg = copy.deepcopy(cfg)
    if ignore_hours:
        cfg.setdefault("handoff", {})["ignore_support_hours"] = True
    if handoff_dir:
        cfg.setdefault("paths", {})["handoff"] = str(Path(handoff_dir).resolve())
    if sessions_dir:
        cfg.setdefault("paths", {})["sessions"] = str(Path(sessions_dir).resolve())
    return cfg


def runtime_report(nlu: Any, mgr: Any) -> list[str]:
    """The ``--debug`` startup report of spec §18.10: where each model runs and the VRAM in use."""
    from chatbot import hw
    from chatbot.nlu.pipeline import component_device

    devices = dict(nlu.devices()) if hasattr(nlu, "devices") else {}
    devices["kb_qa"] = component_device(getattr(mgr, "kbqa", None))
    devices["response"] = component_device(getattr(mgr, "engine", None))
    lines = [f"  [debug] devices: {devices} (generator and abstractive summarizer load on first use)"]
    if hw.cuda_disabled():
        lines.append(f"  [debug] CUDA disabled after a failure: {hw.cuda_disabled()}")
    elif hw.cuda_available():
        r = hw.vram_report("chat start")
        lines.append(f"  [debug] VRAM on {r['device']}: allocated {r['allocated_gb']:.2f} GB, reserved "
                     f"{r['reserved_gb']:.2f} GB, peak {r['max_allocated_gb']:.2f} GB of {r['total_gb']:.1f} GB")
    else:
        lines.append("  [debug] VRAM: - (no CUDA device: everything runs on the CPU)")
    return lines


def build_chat(console: Console, debug: bool = False, no_transformers: bool = False, profile: str | None = None,
               ignore_hours: bool = False, handoff_dir: str | None = None,
               sessions_dir: str | None = None) -> CustomerChat:
    """Load the NLU (behind the spinner) and the dialogue manager; warm the KB QA up."""
    from chatbot.config import load_config
    from chatbot.dialogue.manager import DialogueManager
    from chatbot.nlu.pipeline import NLU

    with Spinner(console, "Loading models..."):
        cfg = chat_config(load_config(), ignore_hours, handoff_dir, sessions_dir)
        nlu = NLU.load(cfg=cfg, profile=profile, no_transformers=no_transformers)
        mgr = DialogueManager(nlu, chat_config(nlu.cfg, ignore_hours, handoff_dir, sessions_dir))
        _ = mgr.kbqa                                              # the KB index loads now, not on the first question
        nlu.warm_up()                                             # P-G5: the first real message is fast too
        kb_warm_ms = mgr.warm_up()
    loaded = dict(nlu.loaded)
    loaded["kb_qa"] = getattr(mgr.kbqa, "mode", "unavailable") if mgr.kbqa is not None else "unavailable"
    loaded["kb_warm_up_ms"] = f"{kb_warm_ms:.0f}"
    if debug:
        console.print(f"  [debug] loaded: {loaded}", *runtime_report(nlu, mgr))
    if not mgr._support_open():
        hours = mgr.company.get("support", {}).get("hours", {}).get("display", "")
        console.print(f"(outside support hours{': ' + hours if hours else ''} - a handoff creates a queued ticket;"
                      " use --ignore-hours for a live demo)")
    return CustomerChat(mgr, console, nlu=nlu, debug=debug)
