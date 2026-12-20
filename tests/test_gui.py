"""Tests of the desktop chat window (``scripts/gui.py``, :mod:`chatbot.cli.gui`).

Course topic: Chatbots — the graphical user interface of the dialogue system:
the same turns as the terminal chat, drawn as message bubbles, with the NLU
analysis panel and the live human handoff.

The fast tests build the window over the scripted NLU and fake clock of
``test_dialogue_flows`` (inside support hours) with ``threaded=False``: the
loading and the turns run in the calling thread and :meth:`ChatWindow.pump`
draws the queued lines, so no timing is involved. The window is withdrawn
(never shown). The ``slow`` test runs the system test cases of
:data:`SYSTEM_CASES` through the window with the real models; the same cases,
with their measured results, are Table "System test cases" of the report.
"""

from __future__ import annotations

import copy
import queue
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

from chatbot.cli.agent import AgentConsole
from chatbot.cli.console import Console, Spinner
from chatbot.cli.customer import CustomerChat
from chatbot.cli.gui import ChatWindow, Line, QueueConsole, classify_line
from test_dialogue_flows import MONDAY_11, bot_factory, extractor  # noqa: F401 - fixtures

ROOT = Path(__file__).resolve().parent.parent
D4_FIRST = "I was charged TWICE for my order this is ridiculous!!!"


@pytest.fixture(scope="module")
def tk_app() -> Any:
    """One Tk interpreter for the module (creating many in one process is not reliable on Windows)."""
    import tkinter as tk

    try:
        app = tk.Tk()
    except tk.TclError as exc:                       # no display (e.g. a headless CI machine)
        pytest.skip(f"no display for Tk: {exc}")
    app.withdraw()
    yield app
    try:
        app.destroy()
    except tk.TclError:
        pass


@pytest.fixture()
def root(tk_app: Any) -> Any:
    """A fresh, hidden top-level window for one test."""
    import tkinter as tk

    r = tk.Toplevel(tk_app)
    r.withdraw()
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass


@pytest.fixture()
def window(root: Any, bot_factory: Any) -> Any:  # noqa: F811 - pytest fixture from test_dialogue_flows
    """``make(script, frustration, show_analysis)`` -> (window, bot); the chat is loaded and started."""
    def make(script: dict[str, tuple[str, float]] | None = None, frustration: dict[str, float] | None = None,
             show_analysis: bool = True) -> tuple[ChatWindow, Any]:
        bot = bot_factory(script, frustration, start=MONDAY_11)
        win = ChatWindow(root, lambda console: CustomerChat(bot.mgr, console, start_poller=False),
                         show_analysis=show_analysis, threaded=False, auto_pump=False)
        win.pump()
        return win, bot

    return make


def say(win: ChatWindow, text: str) -> list[Line]:
    """Type ``text``, press Send and return the lines drawn after the customer's own bubble."""
    n = len(win.history)
    win.entry.delete(0, "end")
    win.entry.insert(0, text)
    assert win.send()
    win.pump()
    return win.history[n + 1:]


def onboard(win: ChatWindow) -> None:
    for line in ["Sara Ali", "sara.ali@gmail.com", "skip"]:
        say(win, line)
    assert win.chat.state.phase == "IDLE"


# === line sorting and the queue console =====================================================================

@pytest.mark.parametrize("raw, kind, who, text", [
    ("Nova: Hi! I'm Nova.", "bot", "Nova", "Hi! I'm Nova."),
    ("[Agent Omar]: Hi Sara", "agent", "Agent Omar", "Hi Sara"),
    ("[NovaTech] Omar joined the conversation.", "system", "NovaTech", "Omar joined the conversation."),
    ("  [debug] intent: track_order  conf 0.970", "debug", "", "intent: track_order  conf 0.970"),
    ("You: where is my order", "user", "You", "where is my order"),
    ("Loading models... done (3.1 s)", "status", "", "Loading models... done (3.1 s)"),
    ("(outside support hours)", "note", "", "(outside support hours)"),
])
def test_classify_line(raw: str, kind: str, who: str, text: str) -> None:
    assert classify_line(raw) == Line(kind, who, text)


def test_classify_line_uses_the_bot_name() -> None:
    assert classify_line("Max: hello", bot_name="Max") == Line("bot", "Max", "hello")
    assert classify_line("Max: hello").kind == "note"


def test_queue_console_collects_lines_from_print_async_print_and_spinner() -> None:
    sink: queue.Queue = queue.Queue()
    console = QueueConsole(sink)
    console.print("Nova: one", "Nova: two\nNova: three")
    console.async_print("[Agent Omar]: hi")
    with Spinner(console, "Loading models..."):
        pass
    got = []
    while not sink.empty():
        got.append(sink.get())
    texts = [t for kind, t in got if kind == "line"]
    assert texts[:3] == ["Nova: one", "Nova: two\nNova: three", "[Agent Omar]: hi"]     # one message, one chunk
    assert texts[3] == "Loading models..." and texts[4].startswith("Loading models... done")
    assert isinstance(console, Console)


# === the window with the scripted bot =======================================================================

def test_window_loads_and_shows_the_welcome(window: Any) -> None:
    win, _ = window()
    assert win.chat is not None and win.chat.debug is True
    assert win.history[0].kind == "bot" and "name" in win.history[0].text.lower()
    assert str(win.entry.cget("state")) == "normal" and win.chat.state.phase == "ONBOARDING"
    assert "phase ONBOARDING" in win.status.get()


def test_send_draws_the_customer_and_the_bot_bubbles(window: Any) -> None:
    win, _ = window()
    replies = say(win, "Sara Ali")
    assert win.history[-len(replies) - 1] == Line("user", "You", "Sara Ali")
    assert replies and all(r.kind == "bot" for r in replies) and "email" in replies[-1].text.lower()
    assert win.entry.get() == "" and not win.busy and "last reply" in win.status.get()
    assert "You" in win.text.get("1.0", "end")                             # the sender label
    assert win.bubbles[-len(replies) - 1].cget("text") == "Sara Ali"         # the customer's bubble


def test_empty_message_and_busy_window_send_nothing(window: Any) -> None:
    win, _ = window()
    n = len(win.history)
    assert not win.send("   ")
    win.busy = True
    assert not win.send("hello")
    assert len(win.history) == n


def test_analysis_panel_shows_the_last_message(window: Any) -> None:
    win, _ = window({"where is my package": ("track_order", 0.97)})
    onboard(win)
    say(win, "where is my package")
    panel = win.panel.get("1.0", "end")
    assert win.analysis[0].startswith("intent: track_order") and "conf 0.970" in panel
    for key in ("top-3", "entities", "sentiment", "latency"):
        assert key in panel, key
    say(win, "100023")
    assert win.analysis[0].startswith("intent: inform") and "ORD-100023" in win.panel.get("1.0", "end")
    assert sum(r.startswith("intent:") for r in win.analysis) == 1          # only the last message


def test_kb_answer_keeps_one_bubble_with_the_source_below(window: Any) -> None:
    win, _ = window()
    win.console.print("Nova: You can return most products within 14 days.\nSource: Return Policy")
    win.pump()
    assert win.history[-1] == Line("bot", "Nova", "You can return most products within 14 days.\nSource: Return Policy")
    assert win.bubbles[-1].cget("text") == "You can return most products within 14 days."
    assert "Source: Return Policy" in win.text.get("1.0", "end")


def test_analysis_panel_toggle(window: Any) -> None:
    win, _ = window(show_analysis=False)
    assert not win.side.winfo_manager()
    win.show_analysis.set(True)
    win._toggle_analysis()
    assert win.side.winfo_manager() == "pack"


def test_d1_goodbye_ends_the_chat_and_new_chat_restarts(window: Any) -> None:
    win, _ = window({"where is my package": ("track_order", 0.97)})
    onboard(win)
    say(win, "where is my package")
    assert "ORD-100023" in " ".join(r.text for r in say(win, "100023"))
    say(win, "no thanks bye")
    if not win.ended:                                   # "anything else?" once, then goodbye
        say(win, "bye")
    assert win.ended and win.chat.state.phase == "CLOSED"
    assert str(win.entry.cget("state")) == "disabled" and not win.send("hello again")
    assert "New chat" in win.history[-1].text
    old = win.chat.state.session_id
    win.new_chat()
    assert not win.ended and win.chat.state.session_id != old and win.chat.state.phase == "ONBOARDING"
    assert len(win.history) == 1 and win.history[0].kind == "bot" and len(win.bubbles) == 1


def test_d4_live_handoff_in_the_window(window: Any) -> None:
    win, bot = window({D4_FIRST: ("payment_issue", 0.93)}, {D4_FIRST: 0.95})
    onboard(win)
    for line in [D4_FIRST, "ORD-100045", "visa card"]:
        say(win, line)
    state = win.chat.state
    assert state.phase == "HANDOFF" and state.ticket_id in win.transcript_text()
    assert f"ticket {state.ticket_id}" in win.status.get()

    ac = Console(__import__("io").StringIO(), prompt="Omar> ", interactive=False)
    agent = AgentConsole("Omar", bot.tickets, ac, poll_interval=0.05, clock=bot.clock)
    agent.poll_once()
    agent.handle_command("open 1")
    agent.handle_command("Hi Sara, I can see the double charge on ORD-100045.")
    win.chat.poll_once()                                 # the poller thread's job (start_poller=False here)
    win.pump()
    assert Line("system", "NovaTech", "Omar joined the conversation.") in win.history
    assert win.history[-1] == Line("agent", "Agent Omar", "Hi Sara, I can see the double charge on ORD-100045.")

    assert say(win, "thank you, how long will it take?") == []            # the bot stays silent
    assert agent.poll_once() == ["[Sara]: thank you, how long will it take?"]
    agent.handle_command("close Duplicate charge reversed, 3-5 business days.")
    win.chat.poll_once()
    win.pump()
    assert any(ln.kind == "system" and ln.text.startswith("Ticket closed") for ln in win.history)
    assert win.chat.state.phase == "IDLE" and "phase IDLE" in win.status.get()


def test_talk_to_a_person_button_sends_agent(window: Any) -> None:
    win, _ = window()
    onboard(win)
    win.agent_btn.invoke()
    win.pump()
    assert any(ln == Line("user", "You", "/agent") for ln in win.history)
    assert win.chat.state.phase == "HANDOFF"


def test_a_failing_turn_keeps_the_window_usable(window: Any) -> None:
    win, _ = window()

    def boom(text: str) -> bool:
        raise RuntimeError("boom")

    win.chat.handle_line = boom
    replies = say(win, "hello")
    assert replies[-1].kind == "bot" and "something went wrong" in replies[-1].text
    assert str(win.entry.cget("state")) == "normal" and not win.busy


def test_load_error_is_shown_and_input_stays_off(root: Any) -> None:
    def broken(console: Console) -> Any:
        raise FileNotFoundError("models/intent_roberta")

    win = ChatWindow(root, broken, threaded=False, auto_pump=False)
    win.pump()
    assert win.chat is None and win.history[-1].kind == "error" and "train_all.py" in win.history[-1].text
    assert str(win.entry.cget("state")) == "disabled" and str(win.new_btn.cget("state")) == "disabled"


def test_close_saves_the_session(window: Any) -> None:
    win, bot = window()
    say(win, "Sara Ali")
    sid = win.chat.state.session_id
    win.close()
    assert (Path(bot.mgr.sessions_dir) / f"{sid}.json").exists()


def test_close_during_a_handoff_tells_the_agent(window: Any) -> None:
    win, bot = window()
    onboard(win)
    say(win, "/agent")
    tid = win.chat.state.ticket_id
    win.close()
    msgs = bot.tickets.read_messages(tid)
    assert msgs[-1]["sender"] == "system" and "disconnected" in msgs[-1]["text"]


def test_threaded_window_loads_in_the_background(root: Any, bot_factory: Any) -> None:  # noqa: F811
    import time

    bot = bot_factory(None, None, start=MONDAY_11)
    win = ChatWindow(root, lambda c: CustomerChat(bot.mgr, c, start_poller=False), threaded=True, auto_pump=False)
    deadline = time.time() + 10
    while win.chat is None and time.time() < deadline:
        win.pump()
        time.sleep(0.02)
    assert win.chat is not None
    win.send("Sara Ali")
    while win.busy and time.time() < deadline:
        win.pump()
        time.sleep(0.02)
    assert not win.busy and "email" in win.history[-1].text.lower()


def test_gui_script_shows_help() -> None:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gui.py"), "--help"], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0 and "usage:" in r.stdout and "--analysis" in r.stdout, r.stderr


# === system test cases (slow, real models) ==================================================================
# Each case: a fresh chat, onboarding as Sara Ali (unless "onboard" is False), then the customer turns.
# "expect": intent = the NLU intent of the first case turn (after the override rules of the pipeline);
# reply / not_reply = a phrase that is / is not in the bot's replies to the case; phase / outcome / reason /
# action / active = the dialogue state afterwards. "known": a measured NLU limitation, reported as xfail.

ONBOARDING = ["Sara Ali", "sara.ali@gmail.com", "skip"]

SYSTEM_CASES: list[dict[str, Any]] = [
    {"id": "TC01", "title": "Onboarding rejects an invalid email, then accepts a valid one", "onboard": False,
     "turns": ["Sara Ali", "sara.ali@gmail", "sara.ali@gmail.com", "skip"],
     "expect": {"reply": "doesn't look valid", "phase": "IDLE"}},
    {"id": "TC02", "title": "Order tracking: the order number is asked for, then the status is given",
     "turns": ["where is my package", "100023"],
     "expect": {"reply": "ORD-100023", "action": "get_order_status"}},
    {"id": "TC03", "title": "A request with three misspelled words is still understood",
     "turns": ["how do i chnage my shiping adress"], "expect": {"intent": "change_shipping_address"}},
    {"id": "TC04", "title": "Policy question answered from the knowledge base with its source",
     "turns": ["how long do I have to send back a laptop I don't like?"],
     "expect": {"reply": "14 days", "outcome": "resolved_by_bot"}},
    {"id": "TC05", "title": "Cancellation with the order number in the request and a confirmation",
     "turns": ["I need to cancel order ORD-100031 please", "yes"],
     "expect": {"intent": "cancel_order", "action": "cancel_order"}},
    {"id": "TC06", "title": "Intent switch while a slot is being collected; the first task is kept",
     "turns": ["I want to change my shipping address", "actually first, what payment methods do you accept?"],
     "expect": {"intent": "change_shipping_address", "active": "change_shipping_address"}},
    {"id": "TC07", "title": "An out-of-scope request gets a polite fallback",
     "turns": ["tell me a joke"], "expect": {"intent": "out_of_scope", "not_reply": "Source:"}},
    {"id": "TC08", "title": "Payment problem: details collected, then a live handoff with a ticket",
     "turns": ["There is a problem with my payment, I was charged twice!!!", "ORD-100045", "visa card"],
     "expect": {"intent": "payment_issue", "phase": "HANDOFF", "reason": "always_escalate_intent"}},
    {"id": "TC09", "title": "The Talk to a person button hands the chat to a human",
     "turns": ["/agent"], "expect": {"phase": "HANDOFF"}},
    {"id": "TC10", "title": "Technical problem: KB tips first, then a ticket for a technician",
     "turns": ["my NovaBook Pro 14 keeps overheating", "no", "no"],
     "expect": {"intent": "technical_issue", "outcome": "ticket_created"}},
    {"id": "TC11", "title": "Another customer's order is not shown",
     "turns": ["where is my order ORD-100002?"], "expect": {"intent": "track_order", "not_reply": "shipped"}},
    {"id": "TC12", "title": "Goodbye closes the conversation",
     "turns": ["no thanks bye", "no"], "expect": {"intent": "goodbye", "phase": "CLOSED"}},
    # Known limitations, kept as cases and reported (never "fixed" by tuning on them, as in D-066):
    {"id": "TC13", "title": "A short request with heavy misspellings",
     "turns": ["wher is my oder?"], "expect": {"intent": "track_order"},
     "known": "the spelling corrector leaves 'wher' and 'oder' and the classifier says out_of_scope (0.76); "
              "Nova asks a clarifying question (1 technical issue, 2 an order, 3 your account)"},
    {"id": "TC14", "title": "Out-of-scope question that names a city the knowledge base mentions",
     "turns": ["what's the weather like in Cairo today?"], "expect": {"intent": "out_of_scope", "not_reply": "store"},
     "known": "out_of_scope (0.996) is right, but the unsure-question KB lookup returns the store-locations "
              "passage because of 'Cairo'"},
]

INTENT_RE = re.compile(r"^intent: (\S+)(?: \(classifier: (\S+)\))?\s+conf ([0-9.]+)")


def turn_analysis(win: ChatWindow) -> dict[str, Any]:
    """Intent (the classifier's when the policy overrode it), confidence and the other panel rows."""
    rows = {r.partition(": ")[0]: r.partition(": ")[2] for r in win.analysis}
    m = INTENT_RE.match(win.analysis[0]) if win.analysis else None
    return {"intent": m.group(1) if m else "?", "classifier": (m.group(2) or m.group(1)) if m else "?",
            "conf": float(m.group(3)) if m else 0.0,
            "entities": rows.get("entities", "-"), "sentiment": rows.get("sentiment", "-")}


def run_case(win: ChatWindow, case: dict[str, Any], wait: Callable[[], None] | None = None) -> dict[str, Any]:
    """Run one system test case in ``win`` (a fresh chat) and check it; returns the record of the run."""
    wait = wait or win.pump
    win.new_chat()
    wait()
    if case.get("onboard", True):
        for text in ONBOARDING:
            assert win.send(text)
            wait()
    turns = []
    for text in case["turns"]:
        n = len(win.history)
        assert win.send(text), text
        wait()
        replies = [ln for ln in win.history[n + 1:]]
        turns.append({"user": text, **turn_analysis(win),
                      "replies": [f"{ln.who}: {ln.text}" if ln.who else ln.text for ln in replies]})
    state = win.chat.state
    expect = case["expect"]
    said = " ".join(" ".join(t["replies"]) for t in turns)
    checks = {
        "intent": lambda v: turns[0]["intent"] == v,
        "reply": lambda v: v.lower() in said.lower(),
        "not_reply": lambda v: v.lower() not in said.lower(),
        "phase": lambda v: state.phase == v,
        "outcome": lambda v: state.outcome() == v,
        "reason": lambda v: state.escalation_reason == v,
        "action": lambda v: v in [e.get("action") for e in state.events],
        "active": lambda v: state.active_intent == v,
    }
    failed = [f"{k}={v}" for k, v in expect.items() if not checks[k](v)]
    return {"id": case["id"], "title": case["title"], "known": case.get("known"), "turns": turns, "phase": state.phase,
            "outcome": state.outcome(), "ticket": state.ticket_id, "failed": failed, "passed": not failed}


@pytest.fixture(scope="module")
def real_window(tk_app: Any, tmp_path_factory: Any) -> Any:
    import tkinter as tk

    from chatbot.backend.mock_api import MockBackend
    from chatbot.cli.customer import build_chat

    r = tk.Toplevel(tk_app)
    r.withdraw()
    tmp = tmp_path_factory.mktemp("gui_real")

    def loader(console: Console) -> CustomerChat:
        chat = build_chat(console, debug=True, ignore_hours=True, handoff_dir=str(tmp / "handoff"),
                          sessions_dir=str(tmp / "sessions"))
        chat.start_poller = False
        chat.mgr.backend = MockBackend(chat.mgr.cfg, persist=False)       # the fixtures stay unchanged
        return chat

    try:
        win = ChatWindow(r, loader, threaded=False, auto_pump=False)
        win.pump()
    except Exception as exc:  # noqa: BLE001
        r.destroy()
        pytest.skip(f"trained models missing ({exc})")
    if win.chat is None:
        r.destroy()
        pytest.skip("trained models missing")
    yield win
    win.close()


@pytest.mark.slow
@pytest.mark.parametrize("case", SYSTEM_CASES, ids=[c["id"] for c in SYSTEM_CASES])
def test_system_cases_in_the_window_with_the_real_models(real_window: ChatWindow, case: dict[str, Any]) -> None:
    record = run_case(real_window, copy.deepcopy(case))
    if not record["passed"] and case.get("known"):
        pytest.xfail(case["known"])
    assert record["passed"], record
