"""A small desktop window for chatting with Nova (``scripts/gui.py``).

Course topic: Chatbots — a graphical front end of the task-oriented dialogue
system: the same turn logic as the terminal chat (:class:`CustomerChat`: NLU
pipeline, dialogue manager, live human handoff), shown as a chat window with
message bubbles and an optional "NLU analysis" panel (intent, confidence,
top 3, entities, sentiment, latency of the last message). Supporting code:
tkinter from the standard library, no NLP technique of its own.

* :func:`classify_line` — every line the chat prints (``Nova: ...``,
  ``[Agent Omar]: ...``, ``[NovaTech] ...``, ``[debug] ...``) becomes a
  :class:`Line` with a kind, so the window can draw it as a bubble, a system
  note or an analysis row.
* :class:`QueueConsole` — a :class:`~chatbot.cli.console.Console` whose
  messages go into a queue (a multi-line message stays one bubble; the
  "Source:" line of a knowledge-base answer is drawn as a caption under it). The chat may print from any thread (the model-loading
  thread, a turn thread, the handoff poller); only the Tk thread touches the
  widgets, when it drains the queue every ``POLL_MS``.
* :class:`ChatWindow` — the window. Models load in a background thread; each
  message is handled in a background thread too, so the window never freezes
  (a turn with the generator can take about 2.5 s). Buttons: *Talk to a
  person* (``/agent``), *New chat*, and *Show NLU analysis*. Closing the
  window saves the session, or tells the agent that the customer left when a
  handoff is live, exactly like Ctrl+C in the terminal chat.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk
from typing import Any, Callable

from chatbot.cli.console import Console

logger = logging.getLogger(__name__)

POLL_MS = 50
TITLE = "Nova - NovaTech customer support"

COLORS = {
    "brand": "#257de0", "brand_text": "#ffffff", "page": "#ffffff", "panel": "#f6f8fa",
    "user_bg": "#257de0", "user_fg": "#ffffff", "bot_bg": "#eef1f5", "bot_fg": "#1b1f24",
    "agent_bg": "#fdebd9", "agent_fg": "#5a2d00", "agent_name": "#c45a00",
    "name": "#6b7280", "system": "#6b7280", "error": "#b42318",
}

AGENT_RE = re.compile(r"^\[Agent ([^\]]*)\]:\s?(.*)$", re.DOTALL)


@dataclass(frozen=True)
class Line:
    """One printed line, sorted by kind: user, bot, agent, system, note, debug or status."""

    kind: str
    who: str
    text: str


def classify_line(line: str, bot_name: str = "Nova") -> Line:
    """Sort a line printed by :class:`CustomerChat` into a :class:`Line`."""
    raw = str(line).rstrip("\r\n")
    s = raw.strip()
    if s.startswith("[debug]"):
        return Line("debug", "", s[len("[debug]"):].strip())
    m = AGENT_RE.match(s)
    if m:
        return Line("agent", f"Agent {m.group(1)}", m.group(2))
    if s.startswith("[NovaTech]"):
        return Line("system", "NovaTech", s[len("[NovaTech]"):].strip())
    if raw.startswith(f"{bot_name}: "):
        return Line("bot", bot_name, raw[len(bot_name) + 2:])
    if raw.startswith("You: "):
        return Line("user", "You", raw[len("You: "):])
    if s.startswith("Loading models"):
        return Line("status", "", s)
    return Line("note", "", s)


class QueueConsole(Console):
    """A console that puts every printed line into ``sink`` as ``("line", text)`` (thread-safe)."""

    def __init__(self, sink: "queue.Queue[tuple[str, Any]]") -> None:
        super().__init__(stream=None, prompt="", interactive=False)
        self.sink = sink

    def _write(self, text: str) -> None:
        for chunk in text.split("\r"):                     # one printed message stays one chunk
            chunk = chunk.strip("\n")
            if chunk.strip():
                self.sink.put(("line", chunk))


class ChatWindow:
    """The chat window around one :class:`~chatbot.cli.customer.CustomerChat` (see module docstring).

    ``loader(console)`` builds the chat (it runs in a background thread unless ``threaded`` is False,
    which the tests use together with explicit :meth:`pump` calls).
    """

    def __init__(self, root: tk.Tk, loader: Callable[[Console], Any], show_analysis: bool = False,
                 session_id: str | None = None, threaded: bool = True, auto_pump: bool = True) -> None:
        self.root = root
        self.loader = loader
        self.session_id = session_id
        self.threaded = threaded
        self.events: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self.console = QueueConsole(self.events)
        self.chat: Any = None
        self.bot_name = "Nova"
        self.busy = False
        self.ended = False
        self.history: list[Line] = []
        self.bubbles: list[tk.Label] = []
        self.analysis: list[str] = []
        self.last_turn_ms: float | None = None
        self._new_turn = True
        self._pump_id: str | None = None
        self.scale = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
        self._build(show_analysis)
        self._set_input(False)
        self.status.set("Loading models...")
        self._background(self._load)
        if auto_pump:
            self._pump_id = root.after(POLL_MS, self._tick)

    # --- layout ----------------------------------------------------------------------------------------
    def _px(self, n: float) -> int:
        return int(round(n * self.scale))

    def _build(self, show_analysis: bool) -> None:
        root, c = self.root, COLORS
        root.title(TITLE)
        root.configure(bg=c["page"])
        root.minsize(self._px(520), self._px(420))
        root.protocol("WM_DELETE_WINDOW", self.close)

        header = tk.Frame(root, bg=c["brand"], padx=self._px(14), pady=self._px(8))
        header.pack(side="top", fill="x")
        tk.Label(header, text="Nova", font=("Segoe UI", 15, "bold"), bg=c["brand"], fg=c["brand_text"]).pack(side="left")
        tk.Label(header, text="  NovaTech customer support", font=("Segoe UI", 10), bg=c["brand"],
                 fg=c["brand_text"]).pack(side="left", pady=(self._px(4), 0))
        self.device = tk.StringVar(value="")
        tk.Label(header, textvariable=self.device, font=("Segoe UI", 9), bg=c["brand"],
                 fg=c["brand_text"]).pack(side="right")

        self.status = tk.StringVar(value="")
        tk.Label(root, textvariable=self.status, anchor="w", font=("Segoe UI", 9), bg=c["panel"], fg=c["name"],
                 padx=self._px(10), pady=self._px(3)).pack(side="bottom", fill="x")

        bar = tk.Frame(root, bg=c["page"], padx=self._px(10), pady=self._px(8))
        bar.pack(side="bottom", fill="x")
        self.entry = ttk.Entry(bar, font=("Segoe UI", 11))
        self.entry.pack(side="left", fill="x", expand=True, ipady=self._px(4))
        self.entry.bind("<Return>", lambda _e: self.send())
        self.send_btn = ttk.Button(bar, text="Send", command=self.send)
        self.send_btn.pack(side="left", padx=(self._px(6), 0))

        tools = tk.Frame(root, bg=c["page"], padx=self._px(10))
        tools.pack(side="bottom", fill="x")
        self.agent_btn = ttk.Button(tools, text="Talk to a person", command=lambda: self.send("/agent"))
        self.agent_btn.pack(side="left")
        self.new_btn = ttk.Button(tools, text="New chat", command=self.new_chat)
        self.new_btn.pack(side="left", padx=(self._px(6), 0))
        self.show_analysis = tk.BooleanVar(value=show_analysis)
        ttk.Checkbutton(tools, text="Show NLU analysis", variable=self.show_analysis,
                        command=self._toggle_analysis).pack(side="right")

        self.body = tk.Frame(root, bg=c["page"])
        self.body.pack(side="top", fill="both", expand=True)
        self.side = tk.Frame(self.body, bg=c["panel"], width=self._px(300))
        self.side.pack_propagate(False)
        tk.Label(self.side, text="NLU analysis (last message)", font=("Segoe UI", 10, "bold"), bg=c["panel"],
                 anchor="w", padx=self._px(10), pady=self._px(6)).pack(side="top", fill="x")
        self.panel = tk.Text(self.side, wrap="word", font=("Consolas", 9), bg=c["panel"], relief="flat",
                             padx=self._px(10), pady=self._px(4), state="disabled", cursor="arrow")
        self.panel.pack(side="top", fill="both", expand=True)
        self.panel.tag_configure("key", font=("Consolas", 9, "bold"), foreground=c["brand"])

        main = tk.Frame(self.body, bg=c["page"])
        main.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(main, orient="vertical")
        self.text = tk.Text(main, wrap="word", font=("Segoe UI", 11), bg=c["page"], relief="flat",
                            padx=self._px(6), pady=self._px(6), state="disabled", cursor="arrow",
                            yscrollcommand=scroll.set)
        scroll.configure(command=self.text.yview)
        scroll.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        self.text.bind("<Configure>", lambda _e: self._rewrap())
        self._toggle_analysis()

        near = self._px(12)
        t = self.text
        t.tag_configure("name_user", font=("Segoe UI", 8), foreground=c["name"], justify="right",
                        spacing1=self._px(8), rmargin=near)
        t.tag_configure("name_bot", font=("Segoe UI", 8), foreground=c["name"], spacing1=self._px(8),
                        lmargin1=near, lmargin2=near)
        t.tag_configure("name_agent", font=("Segoe UI", 8, "bold"), foreground=c["agent_name"],
                        spacing1=self._px(8), lmargin1=near, lmargin2=near)
        t.tag_configure("row_user", justify="right", rmargin=near, spacing3=self._px(2))
        t.tag_configure("row_left", lmargin1=near, lmargin2=near, spacing3=self._px(2))
        t.tag_configure("system", font=("Segoe UI", 9, "italic"), foreground=c["system"], justify="center",
                        spacing1=self._px(8), spacing3=self._px(2), lmargin1=near, lmargin2=near, rmargin=near)
        t.tag_configure("source", font=("Segoe UI", 8, "italic"), foreground=c["system"], lmargin1=near,
                        lmargin2=near, spacing3=self._px(2))
        t.tag_configure("error", font=("Segoe UI", 9, "bold"), foreground=c["error"], justify="center",
                        spacing1=self._px(8))

    def _toggle_analysis(self) -> None:
        if self.show_analysis.get():
            self.side.pack(side="right", fill="y")
        else:
            self.side.pack_forget()

    def _wrap(self) -> int:
        """Bubble width: about 62% of the conversation area."""
        width = self.text.winfo_width()
        return max(self._px(220), int((width if width > 50 else self._px(640)) * 0.62))

    def _rewrap(self) -> None:
        wrap = self._wrap()
        for bubble in self.bubbles:
            bubble.configure(wraplength=wrap)

    def _set_input(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for widget in (self.entry, self.send_btn, self.agent_btn):
            widget.configure(state=state)
        self.new_btn.configure(state="normal" if self.chat is not None and not self.busy else "disabled")
        if enabled:
            self.entry.focus_set()

    # --- drawing -----------------------------------------------------------------------------------------
    def show(self, line: Line) -> None:
        """Draw one line (the Tk thread only)."""
        if line.kind == "debug":
            self._analysis_row(line.text)
            return
        if line.kind == "status":
            self.status.set(line.text)
            return
        self.history.append(line)
        t = self.text
        t.configure(state="normal")
        if line.kind in ("user", "bot", "agent"):
            c = COLORS
            bg, fg = {"user": (c["user_bg"], c["user_fg"]), "bot": (c["bot_bg"], c["bot_fg"]),
                      "agent": (c["agent_bg"], c["agent_fg"])}[line.kind]
            body, source = line.text, ""
            head, sep, last = body.rpartition("\n")
            if sep and last.startswith("Source:"):            # a KB answer: its source under the bubble
                body, source = head, last
            t.insert("end", f"{line.who}\n", f"name_{line.kind}")
            bubble = tk.Label(t, text=body, bg=bg, fg=fg, font=("Segoe UI", 11), justify="left", anchor="w",
                              wraplength=self._wrap(), padx=self._px(10), pady=self._px(5))
            self.bubbles.append(bubble)
            start = t.index("end-1c")
            t.window_create(start, window=bubble)
            t.insert("end", "\n")
            t.tag_add(f"row_{'user' if line.kind == 'user' else 'left'}", start, "end-1c")
            if source:
                t.insert("end", f"{source}\n", "source")
        else:
            t.insert("end", f"{line.text}\n", "error" if line.kind == "error" else "system")
        t.configure(state="disabled")
        t.see("end")

    def _analysis_row(self, text: str) -> None:
        if text.startswith("intent:") and self._new_turn:          # the first row of a new message
            self.analysis = []
            self._new_turn = False
        self.analysis.append(text)
        p = self.panel
        p.configure(state="normal")
        p.delete("1.0", "end")
        for row in self.analysis:
            key, sep, value = row.partition(": ")
            if sep:
                p.insert("end", f"{key}\n", "key")
                p.insert("end", f"{value}\n\n")
            else:
                p.insert("end", f"{row}\n\n")
        p.configure(state="disabled")

    def transcript_text(self) -> str:
        """The visible conversation as plain text (tests and logs)."""
        return "\n".join(f"{ln.who + ': ' if ln.who else ''}{ln.text}" for ln in self.history)

    # --- events from the background threads -------------------------------------------------------------
    def _background(self, fn: Callable[[], None]) -> None:
        if self.threaded:
            threading.Thread(target=fn, name="gui-worker", daemon=True).start()
        else:
            fn()

    def _load(self) -> None:
        try:
            chat = self.loader(self.console)
        except Exception as exc:  # noqa: BLE001 - a message in the window instead of a traceback (spec §11)
            logger.exception("Could not load the bot")
            self.events.put(("error", f"Could not load the models: {exc}. Train them first "
                                      "(python scripts/train_all.py) or start with --no-transformers."))
            return
        self.events.put(("ready", chat))

    def _turn(self, text: str) -> None:
        t0 = time.perf_counter()
        try:
            alive = bool(self.chat.handle_line(text))
        except Exception:  # noqa: BLE001 - R6: the window stays usable
            logger.exception("Turn failed")
            self.events.put(("line", f"{self.bot_name}: Sorry, something went wrong on my side. "
                                     "Please try again, or press Talk to a person."))
            alive = True
        self.events.put(("done", (alive, (time.perf_counter() - t0) * 1000.0)))

    def pump(self) -> int:
        """Handle every queued event on the Tk thread; returns how many there were."""
        n = 0
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                if n and self.chat is not None and not self.busy:
                    self._update_status()                  # e.g. the agent closed the ticket
                return n
            n += 1
            if kind == "line":
                self.show(classify_line(payload, self.bot_name))
            elif kind == "ready":
                self._on_ready(payload)
            elif kind == "done":
                self._on_done(*payload)
            elif kind == "error":
                self.show(Line("error", "", payload))
                self.status.set("Could not load the models")

    def _tick(self) -> None:
        self.pump()
        self._pump_id = self.root.after(POLL_MS, self._tick)

    def _on_ready(self, chat: Any) -> None:
        self.chat = chat
        chat.debug = True                                   # the analysis panel shows the [debug] rows
        self.bot_name = str(getattr(chat, "bot_name", "Nova"))
        self.device.set(self._device_label())
        chat.start(self.session_id)
        self.pump()
        self._set_input(True)
        self._update_status()

    def _on_done(self, alive: bool, ms: float) -> None:
        self.busy = False
        self.last_turn_ms = ms
        self.pump()
        if not alive:
            self.ended = True
            self.show(Line("note", "", "The chat has ended. Press New chat to start again."))
        self._set_input(not self.ended)
        self._update_status()

    def _device_label(self) -> str:
        nlu = getattr(self.chat, "nlu", None)
        try:
            devices = [str(d) for d in nlu.devices().values()] if hasattr(nlu, "devices") else []
        except Exception:  # noqa: BLE001
            devices = []
        return "GPU profile" if any(d.startswith("cuda") for d in devices) else "CPU profile"

    def _update_status(self) -> None:
        state = getattr(self.chat, "state", None)
        parts = [f"phase {state.phase}"] if state is not None else []
        if state is not None and getattr(state, "ticket_id", None):
            parts.append(f"ticket {state.ticket_id}")
        if self.last_turn_ms is not None:
            parts.append(f"last reply {self.last_turn_ms:.0f} ms")
        self.status.set("  |  ".join(parts) or "Ready")

    # --- user actions ------------------------------------------------------------------------------------
    def send(self, text: str | None = None) -> bool:
        """Send the typed line (or ``text``); False when nothing was sent."""
        if text is None:
            text = self.entry.get()
        text = text.strip()
        if not text or self.busy or self.chat is None or self.ended:
            return False
        self.entry.delete(0, "end")
        self.show(Line("user", "You", text))
        self.busy = True
        self._new_turn = True
        self._set_input(False)
        self.status.set(f"{self.bot_name} is typing...")
        self._background(lambda: self._turn(text))
        return True

    def new_chat(self) -> None:
        """Save the current conversation and start a fresh one."""
        if self.chat is None or self.busy:
            return
        self.chat.shutdown(interrupted=getattr(self.chat.state, "phase", "") == "HANDOFF")
        self.chat.state = None
        self.history.clear()
        for bubble in self.bubbles:
            bubble.destroy()
        self.bubbles.clear()
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
        self.ended = False
        self.last_turn_ms = None
        self.chat.start(None)
        self.pump()
        self._set_input(True)
        self._update_status()

    def close(self) -> None:
        """Save (or tell the agent that the customer left) and close the window."""
        if self._pump_id is not None:
            try:
                self.root.after_cancel(self._pump_id)
            except tk.TclError:
                pass
            self._pump_id = None
        if self.chat is not None:
            try:
                self.chat.shutdown(interrupted=getattr(self.chat.state, "phase", "") == "HANDOFF")
            except Exception:  # noqa: BLE001
                logger.exception("Could not save the session")
        try:
            self.root.destroy()
        except tk.TclError:
            pass
