"""Tests of the two CLIs: the customer chat and the agent console (spec §7.15, P9).

Course topic: Chatbots — the user interfaces of a dialogue system with a live
human handoff. Spec §12 (interfaces) and the P9 acceptance (D1 and D4 with a
live agent console).

The fast tests drive :class:`CustomerChat` and :class:`AgentConsole` in one
process over the same temporary ticket folder, with the scripted NLU and the
fake clock of ``test_dialogue_flows`` (Monday 11:00 Cairo, inside support
hours); the polling threads are replaced by explicit ``poll_once()`` calls,
except in the test of the threads themselves. The ``slow`` test runs
``scripts/chat.py --no-transformers`` and ``scripts/agent.py`` as two real
processes and replays D4 with a live agent.
"""

from __future__ import annotations

import copy
import io
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from chatbot.cli.agent import AgentConsole, _age, build_agent_console
from chatbot.cli.console import Console, Poller, Spinner
from chatbot.cli.customer import CustomerChat, chat_config, debug_lines
from chatbot.config import load_config
from chatbot.dialogue.state import DialogueState
from chatbot.handoff.escalation import EscalationDecision
from chatbot.handoff.tickets import TicketStore
from test_dialogue_flows import FRIDAY_11, MONDAY_11, bot_factory, extractor  # noqa: F401 - fixtures

ROOT = Path(__file__).resolve().parent.parent
D4_FIRST = "I was charged TWICE for my order this is ridiculous!!!"
# The real classifiers miss the verbatim D4 opening (DECISIONS D-066 / D-067); the live test uses a plainer
# payment complaint that both profiles classify as payment_issue, so the scripted D4 path is exercised.
D4_LIVE_FIRST = "There is a problem with my payment, I was charged twice!!!"


def out_console(prompt: str = "> ") -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(buf, prompt=prompt, interactive=False), buf


def lines_of(buf: io.StringIO) -> str:
    return buf.getvalue()


@pytest.fixture()
def pair(bot_factory: Any) -> Any:                 # noqa: F811 - pytest fixture from test_dialogue_flows
    """A customer chat and an agent console sharing one ticket store and one clock."""
    def make(script: dict[str, tuple[str, float]] | None = None, frustration: dict[str, float] | None = None,
             start: Any = MONDAY_11, debug: bool = False) -> tuple[CustomerChat, io.StringIO, AgentConsole, io.StringIO, Any]:
        bot = bot_factory(script, frustration, start=start)
        cc, cbuf = out_console("You: ")
        chat = CustomerChat(bot.mgr, cc, debug=debug, start_poller=False)
        ac, abuf = out_console("Omar> ")
        agent = AgentConsole("Omar", bot.tickets, ac, poll_interval=0.05, clock=bot.clock)
        return chat, cbuf, agent, abuf, bot

    return make


def onboard(chat: CustomerChat) -> None:
    chat.start()
    for line in ["Sara Ali", "sara.ali@gmail.com", "skip"]:
        assert chat.handle_line(line)
    assert chat.state.phase == "IDLE"


# === the customer chat ======================================================================================

def test_chat_prints_the_welcome_and_bot_replies(pair: Any) -> None:
    chat, cbuf, *_ = pair()
    state = chat.start()
    assert state.phase == "ONBOARDING"
    assert lines_of(cbuf).startswith("Nova: ") and "name" in lines_of(cbuf).lower()
    assert chat.handle_line("   ") and len(state.transcript) == 1          # an empty line is not a turn
    chat.handle_line("Sara Ali")
    assert "Nova: " in lines_of(cbuf).splitlines()[-1] and "email" in lines_of(cbuf).lower()


def test_debug_shows_intent_top3_entities_sentiment_latency(pair: Any) -> None:
    chat, cbuf, *_ = pair({"where is my package": ("track_order", 0.97)}, debug=True)
    onboard(chat)
    chat.handle_line("where is my package")
    out = lines_of(cbuf)
    for needle in ("[debug] intent: track_order", "conf 0.970", "[debug] top-3: track_order 0.97",
                   "[debug] entities:", "[debug] sentiment: frustration", "[debug] latency: NLU", "turn"):
        assert needle in out, needle
    chat.handle_line("100023")
    assert "order_number=ORD-100023" in lines_of(cbuf) and "inform (classifier:" in lines_of(cbuf)


def test_debug_lines_of_a_bare_result() -> None:
    from types import SimpleNamespace

    state = DialogueState(phase="COLLECTING", pending_slot="email")
    nlu = SimpleNamespace(intent="out_of_scope", confidence=0.2, top_k=[], is_oos=True, entities={},
                          invalid_entities={"email": "bad"}, sentiment=None, latency_ms=3.0, errors=["intent: x"])
    text = "\n".join(debug_lines(nlu, 5.0, state))
    assert "(out of scope)" in text and "invalid" in text and "waiting for email" in text and "NLU errors" in text


def test_d1_ends_the_chat_after_goodbye(pair: Any) -> None:
    chat, cbuf, *_ = pair({"where is my package": ("track_order", 0.97)})
    lines = iter(["hey, I'm Sara Ali", "sara.ali@gmail.com", "01012345678", "where is my package", "100023",
                  "no thanks bye", "this line is never read"])
    assert chat.run(lambda prompt: next(lines)) == 0
    out = lines_of(cbuf)
    assert "NovaBuds 2" in out and "shipped" in out and chat.state.phase == "CLOSED"
    assert next(lines) == "this line is never read"
    assert f"session {chat.state.session_id} saved" in out and "resume with" not in out


def test_d4_live_handoff_both_ways_then_nova_is_back(pair: Any) -> None:
    chat, cbuf, agent, abuf, bot = pair({D4_FIRST: ("payment_issue", 0.93)}, {D4_FIRST: 0.95})
    onboard(chat)
    for line in [D4_FIRST, "ORD-100045", "visa card"]:
        chat.handle_line(line)
    state = chat.state
    assert state.phase == "HANDOFF" and state.ticket_id in lines_of(cbuf)
    tid = state.ticket_id

    # the agent sees the new ticket, lists it, opens it (summary + transcript) and is assigned
    assert any(tid in line for line in agent.poll_once())
    agent.handle_command("list")
    assert tid in lines_of(abuf) and "HIGH" in lines_of(abuf) and "payment_issue" in lines_of(abuf)
    agent.handle_command("open 1")
    out = lines_of(abuf)
    assert "Sara Ali <sara.ali@gmail.com>" in out and "order_number=ORD-100045" in out
    assert f"Sara: {D4_FIRST}" in out and "Nova: " in out and "live chat with Sara Ali" in out
    assert bot.tickets.get(tid)["status"] == "assigned" and bot.tickets.get(tid)["agent"] == "Omar"

    # agent -> customer
    agent.handle_command("Hi Sara, I can see the double charge on ORD-100045.")
    polled = chat.poll_once()
    assert "[NovaTech] Omar joined the conversation." in polled
    assert "[Agent Omar]: Hi Sara, I can see the double charge on ORD-100045." in polled
    assert chat.poll_once() == []                                          # each message once
    assert [t["role"] for t in state.transcript[-2:]] == ["system", "agent"]
    assert state.transcript[-1]["agent"] == "Omar"

    # customer -> agent (the bot stays silent)
    n = len(lines_of(cbuf))
    chat.handle_line("thank you, how long will it take?")
    assert lines_of(cbuf)[n:] == ""
    assert agent.poll_once() == ["[Sara]: thank you, how long will it take?"]
    assert agent.poll_once() == []

    # the agent closes: the customer sees the note and Nova is back
    agent.handle_command("close Duplicate charge reversed, 3-5 business days.")
    assert bot.tickets.get(tid)["status"] == "closed" and agent.current is None
    polled = chat.poll_once()
    assert polled[0] == "[NovaTech] Ticket closed: Duplicate charge reversed, 3-5 business days."
    assert "Nova is back" in polled[-1] or "back with Nova" in polled[-1]
    assert state.phase == "IDLE" and state.outcome() == "handed_off"
    assert [e["type"] for e in state.events][-1] == "handoff_closed"
    assert chat.handle_line("thanks") and "[Agent" not in lines_of(cbuf).splitlines()[-1]


def test_wait_notice_comes_from_the_poller_once(pair: Any) -> None:
    chat, cbuf, agent, abuf, bot = pair()
    onboard(chat)
    chat.handle_line("/agent")
    assert chat.state.phase == "HANDOFF"
    assert chat.poll_once() == []
    bot.clock.advance(61)
    polled = chat.poll_once()
    assert len(polled) == 1 and polled[0].startswith("Nova: ") and "shortly" in polled[0]
    bot.clock.advance(60)
    assert chat.poll_once() == []
    assert chat.state.wait_notice_sent and chat.state.transcript[-1]["role"] == "bot"


def test_no_wait_notice_once_an_agent_joined(pair: Any) -> None:
    chat, cbuf, agent, abuf, bot = pair()
    onboard(chat)
    chat.handle_line("/agent")
    agent.handle_command(f"open {chat.state.ticket_id}")
    bot.clock.advance(120)
    assert chat.poll_once() == ["[NovaTech] Omar joined the conversation."]


def test_ctrl_c_saves_the_state_and_tells_the_agent(pair: Any) -> None:
    chat, cbuf, agent, abuf, bot = pair()
    onboard(chat)
    chat.handle_line("/agent")

    def interrupt(prompt: str) -> str:
        raise KeyboardInterrupt

    assert chat.run(interrupt) == 0
    sid = chat.state.session_id
    saved = DialogueState.load(sid, bot.mgr.sessions_dir)
    assert saved.phase == "HANDOFF" and saved.ticket_id == chat.state.ticket_id
    msgs = bot.tickets.read_messages(chat.state.ticket_id)
    assert msgs[-1]["sender"] == "system" and "disconnected" in msgs[-1]["text"]
    assert f"resume with --session {sid}" in lines_of(cbuf)


def test_session_resume_continues_the_handoff_without_replaying(pair: Any, bot_factory: Any) -> None:  # noqa: F811
    chat, cbuf, agent, abuf, bot = pair()
    onboard(chat)
    chat.handle_line("/agent")
    agent.handle_command(f"open {chat.state.ticket_id}")
    agent.handle_command("Hello from Omar")
    chat.poll_once()
    chat.shutdown()
    sid = chat.state.session_id

    cc, cbuf2 = out_console("You: ")
    again = CustomerChat(bot.mgr, cc, start_poller=False)
    state = again.start(sid)
    assert state.phase == "HANDOFF" and state.session_id == sid
    assert f"(resuming session {sid})" in lines_of(cbuf2) and "[Agent Omar]: Hello from Omar" in lines_of(cbuf2)
    assert again.poll_once() == []                                          # nothing replayed
    agent.handle_command("Still there?")
    assert again.poll_once() == ["[Agent Omar]: Still there?"]

    cc3, cbuf3 = out_console()
    fresh = CustomerChat(bot.mgr, cc3, start_poller=False)
    assert fresh.start("brand-new-id").session_id == "brand-new-id" and fresh.state.phase == "ONBOARDING"


def test_resumed_closed_session_reopens(pair: Any) -> None:
    chat, cbuf, agent, abuf, bot = pair()
    onboard(chat)
    chat.handle_line("/quit")
    assert chat.state.phase == "CLOSED"
    cc, _ = out_console()
    again = CustomerChat(bot.mgr, cc, start_poller=False)
    assert again.start(chat.state.session_id).phase == "IDLE"


def test_off_hours_handoff_has_no_live_chat_and_the_agent_cannot_reply(pair: Any) -> None:
    chat, cbuf, agent, abuf, bot = pair(start=FRIDAY_11)
    onboard(chat)
    chat.handle_line("/agent")
    assert chat.state.phase == "IDLE" and "Sunday to Thursday" in lines_of(cbuf)
    tid = chat.state.ticket_id
    assert agent.poll_once() == []                                          # queued tickets are not announced
    agent.handle_command(f"open {tid}")
    assert "queued ticket: no live chat" in lines_of(abuf)
    assert agent.handle_command("reply hello") and bot.tickets.read_messages(tid) == []
    assert "no live chat, nothing sent" in lines_of(abuf)
    agent.handle_command("close Called the customer back")
    assert bot.tickets.get(tid)["status"] == "closed"


def test_ignore_support_hours_makes_the_handoff_live(bot_factory: Any, tmp_path: Any) -> None:  # noqa: F811
    bot = bot_factory(start=FRIDAY_11)
    bot.mgr.ignore_support_hours = True
    state = bot.onboarded()
    bot.say(state, "/agent")
    assert state.phase == "HANDOFF" and bot.tickets.get(state.ticket_id)["status"] == "open"
    cfg = chat_config(load_config(), ignore_hours=True, handoff_dir=str(tmp_path / "h"),
                      sessions_dir=str(tmp_path / "s"))
    assert cfg["handoff"]["ignore_support_hours"] is True
    assert Path(cfg["paths"]["handoff"]) == (tmp_path / "h").resolve()
    assert load_config()["handoff"]["ignore_support_hours"] is False         # the cached config is untouched


def test_polling_thread_prints_agent_messages(pair: Any) -> None:
    chat, cbuf, agent, abuf, bot = pair()
    chat.start_poller = True
    chat.poll_interval = 0.05
    chat.poller = Poller(chat.poll_once, 0.05, name="test-poller")
    onboard(chat)
    chat.handle_line("/agent")
    assert chat.poller.running
    bot.tickets.post_message(chat.state.ticket_id, "agent", "threaded hello")
    deadline = time.time() + 5
    while "threaded hello" not in lines_of(cbuf) and time.time() < deadline:
        time.sleep(0.05)
    assert "[Agent NovaTech]: threaded hello" in lines_of(cbuf)
    bot.tickets.close(chat.state.ticket_id, "done")
    while chat.state.phase == "HANDOFF" and time.time() < deadline:
        time.sleep(0.05)
    assert chat.state.phase == "IDLE"
    chat.shutdown()
    assert not chat.poller.running


# === the agent console =====================================================================================

def _ticket(store: TicketStore, clock: Any, name: str, priority: str, live: bool = True) -> str:
    state = DialogueState(customer={"customer_name": name, "email": f"{name.lower()}@x.com", "phone": None,
                                    "verified": False}, active_intent="complaint")
    state.transcript = [{"role": "user", "text": f"line {i}", "ts": "t"} for i in range(30)]
    tid = store.create_ticket(state, EscalationDecision(True, "frustration", priority), live=live,
                              summary=f"Customer: {name}")
    clock.advance(60)
    return tid


def test_list_sorts_by_priority_then_age_and_hides_closed(bot_factory: Any) -> None:  # noqa: F811
    bot = bot_factory()
    a = _ticket(bot.tickets, bot.clock, "Amr", "low")
    b = _ticket(bot.tickets, bot.clock, "Badr", "high")
    c = _ticket(bot.tickets, bot.clock, "Carla", "medium")
    d = _ticket(bot.tickets, bot.clock, "Dina", "high")
    e = _ticket(bot.tickets, bot.clock, "Ezz", "medium")
    bot.tickets.close(e, "dup")
    ac, abuf = out_console()
    agent = AgentConsole("Omar", bot.tickets, ac, clock=bot.clock)
    assert [t["ticket_id"] for t in agent.cmd_list()] == [b, d, c, a]
    assert e not in lines_of(abuf) and "4m" in lines_of(abuf)                # Badr's ticket is 4 minutes old
    assert [t["ticket_id"] for t in agent.cmd_list(show_all=True)][-1] in (e, a)
    assert e in [t["ticket_id"] for t in agent.cmd_list(show_all=True)]


def test_open_by_id_suffix_or_row_and_last_20_lines(bot_factory: Any) -> None:  # noqa: F811
    bot = bot_factory()
    t1 = _ticket(bot.tickets, bot.clock, "Amr", "low")
    t2 = _ticket(bot.tickets, bot.clock, "Badr", "high")
    ac, abuf = out_console()
    agent = AgentConsole("Omar", bot.tickets, ac, clock=bot.clock)
    agent.handle_command("list")
    agent.handle_command("open 2")                                           # row 2 = the low-priority one
    assert agent.current == t1
    out = lines_of(abuf)
    assert "Customer: Amr" in out and "--- last 20 of 31 lines ---" in out
    assert "Amr: line 29" in out and "Amr: line 11" in out and "Amr: line 10\n" not in out
    agent.handle_command("back")
    assert agent.current is None and bot.tickets.get(t1)["agent"] == "Omar"
    agent.handle_command(f"open {t2.lower()}")
    assert agent.current == t2
    agent.handle_command("back")
    agent.handle_command(f"open {t2[-4:]}")                                 # by its last 4 digits
    assert agent.current == t2
    agent.handle_command("open T-19990101-0001")
    assert "No ticket" in lines_of(abuf).splitlines()[-1] and agent.current == t2


def test_commands_without_an_open_ticket_and_help(bot_factory: Any) -> None:  # noqa: F811
    bot = bot_factory()
    ac, abuf = out_console()
    agent = AgentConsole("Omar", bot.tickets, ac, clock=bot.clock)
    assert agent.handle_command("hello there")
    assert "Unknown command" in lines_of(abuf)
    agent.handle_command("reply hi")
    agent.handle_command("close fixed")
    assert lines_of(abuf).count("No ticket open") == 2
    agent.handle_command("help")
    assert "open <ticket>" in lines_of(abuf)
    agent.handle_command("open")
    assert "Usage: open" in lines_of(abuf)
    agent.handle_command("list")
    assert "No open tickets" in lines_of(abuf)
    assert agent.handle_command("quit") is False


def test_taking_over_and_closed_tickets_are_read_only(bot_factory: Any) -> None:  # noqa: F811
    bot = bot_factory()
    tid = _ticket(bot.tickets, bot.clock, "Amr", "high")
    bot.tickets.assign(tid, "Laila")
    ac, abuf = out_console()
    agent = AgentConsole("Omar", bot.tickets, ac, clock=bot.clock)
    agent.handle_command(f"open {tid}")
    assert "taking over from Laila" in lines_of(abuf) and bot.tickets.get(tid)["agent"] == "Omar"
    agent.handle_command("close solved")
    agent.handle_command(f"open {tid}")
    assert "closed: solved (read only)" in lines_of(abuf)
    agent.handle_command("reply hi")
    assert "no live chat" in lines_of(abuf).splitlines()[-1]
    agent.handle_command("close again")
    assert "already closed" in lines_of(abuf).splitlines()[-1]


def test_agent_run_loop_and_build(tmp_path: Any) -> None:
    ac, abuf = out_console()
    agent = build_agent_console("Omar", ac, handoff_dir=str(tmp_path))
    assert agent.tickets.root == tmp_path and agent.transcript_lines == 20 and agent.bot_name == "Nova"
    cmds = iter(["help", "list all", "quit", "never"])
    assert agent.run(lambda p: next(cmds), start_poller=False) == 0
    assert "signed in as Omar" in lines_of(abuf) and "Signed out." in lines_of(abuf)

    def eof(prompt: str) -> str:
        raise EOFError

    assert AgentConsole("Omar", agent.tickets, out_console()[0]).run(eof) == 0


def test_age_formatting() -> None:
    from datetime import datetime, timedelta

    now = datetime(2026, 12, 14, 12, 0)
    assert _age((now - timedelta(seconds=5)).isoformat(), now) == "5s"
    assert _age((now - timedelta(minutes=7)).isoformat(), now) == "7m"
    assert _age((now - timedelta(hours=2, minutes=5)).isoformat(), now) == "2h05m"
    assert _age((now - timedelta(days=3)).isoformat(), now) == "3d"
    assert _age("garbage", now) == "?"


# === console helpers =======================================================================================

def test_console_async_print_reprints_the_prompt() -> None:
    con, buf = out_console("You: ")
    con.async_print()
    assert buf.getvalue() == ""
    con.reading = True
    con.async_print("[Agent Omar]: hi")
    assert buf.getvalue() == "\n[Agent Omar]: hi\nYou: "
    seen = []
    assert con.read(lambda p: seen.append(p) or "typed") == "typed" and seen == ["You: "] and not con.reading


def test_spinner_and_poller() -> None:
    con, buf = out_console()
    with Spinner(con, "Loading models...") as sp:
        pass
    assert buf.getvalue().startswith("Loading models...\nLoading models... done (") and sp.seconds >= 0
    tty = Console(io.StringIO(), interactive=True)
    with Spinner(tty, "Loading", interval=0.01):
        time.sleep(0.05)
    assert "Loading done" in tty.stream.getvalue() and "\r" in tty.stream.getvalue()

    calls, errors = [], []

    def tick() -> None:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")

    p = Poller(tick, 0.01, on_error=errors.append)
    p.start()
    p.start()                                                                # idempotent
    deadline = time.time() + 5
    while len(calls) < 4 and time.time() < deadline:
        time.sleep(0.01)
    p.stop()
    assert len(calls) >= 4 and len(errors) == 1 and not p.running
    n = len(calls)
    time.sleep(0.05)
    assert len(calls) == n


def test_close_posts_the_note_before_the_status_changes(tmp_path: Any) -> None:
    store = TicketStore(tmp_path, cfg=copy.deepcopy(load_config()))
    tid = store.create_ticket(DialogueState(), EscalationDecision(True, "explicit_request", "high"))
    store.close(tid, "done")
    events = [e["event"] for e in store._events()]
    assert events == ["created", "closed"] and store.read_messages(tid)[-1]["text"] == "Ticket closed: done"
    with pytest.raises(KeyError):
        store.close("T-20000101-0001", "x")
    assert not (tmp_path / "messages" / "T-20000101-0001.jsonl").exists()


def test_scripts_show_help() -> None:
    for script in ("chat.py", "agent.py"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--help"], capture_output=True,
                           text=True, timeout=120)
        assert r.returncode == 0 and "usage:" in r.stdout, r.stderr


# === slow: two real processes, D4 with a live agent =========================================================

def _read_until(proc: subprocess.Popen, needle: str, timeout: float, seen: list[str]) -> str:
    import queue
    import threading

    if not hasattr(proc, "_q"):
        q: "queue.Queue[str]" = queue.Queue()

        def pump() -> None:
            for line in proc.stdout:                                       # type: ignore[union-attr]
                q.put(line)

        threading.Thread(target=pump, daemon=True).start()
        proc._q = q                                                        # type: ignore[attr-defined]
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            line = proc._q.get(timeout=0.2)                                 # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - queue.Empty
            continue
        seen.append(line)
        if needle.lower() in line.lower():           # template variants differ in case
            return line
    raise AssertionError(f"{needle!r} not seen in {timeout}s; output so far:\n{''.join(seen)}")


def _cuda() -> bool:
    try:
        from chatbot import hw

        return bool(hw.cuda_available())
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.slow
@pytest.mark.parametrize("profile_args", [["--no-transformers"], ["--profile", "gpu"]], ids=["no_transformers", "gpu"])
def test_two_processes_d4_live_handoff(tmp_path: Any, profile_args: list[str]) -> None:
    if "gpu" in profile_args and not _cuda():
        pytest.skip("needs CUDA")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    handoff, sessions = str(tmp_path / "handoff"), str(tmp_path / "sessions")
    chat = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "chat.py"), *profile_args, "--ignore-hours",
                             "--handoff-dir", handoff, "--sessions-dir", sessions, "--session", "p9-d4"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", env=env, cwd=ROOT)
    agent = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "agent.py"), "--name", "Omar",
                              "--handoff-dir", handoff],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", env=env, cwd=ROOT)
    cseen: list[str] = []
    aseen: list[str] = []

    def say(proc: subprocess.Popen, text: str) -> None:
        proc.stdin.write(text + "\n")                                      # type: ignore[union-attr]
        proc.stdin.flush()                                                 # type: ignore[union-attr]

    try:
        _read_until(chat, "may I have your name", 300, cseen)
        _read_until(agent, "signed in as Omar", 60, aseen)
        for line, expect in [("Sara Ali", "email"), ("sara.ali@gmail.com", "phone"), ("skip", "today"),
                             (D4_LIVE_FIRST, "order number"), ("ORD-100045", "pay"), ("visa card", "Ticket")]:
            say(chat, line)
            _read_until(chat, expect, 120, cseen)
        ticket_line = "".join(cseen[-3:])
        import re

        tid = re.search(r"T-\d{8}-\d{4}", ticket_line).group(0)            # type: ignore[union-attr]
        _read_until(agent, f"New ticket {tid}", 30, aseen)
        say(agent, f"open {tid}")
        _read_until(agent, "live chat with Sara Ali", 30, aseen)
        assert "order_number=ORD-100045" in "".join(aseen)
        _read_until(chat, "Omar joined the conversation", 30, cseen)
        say(agent, "Hi Sara, I can see the double charge on ORD-100045.")
        _read_until(chat, "[Agent Omar]: Hi Sara, I can see the double charge", 30, cseen)
        say(chat, "great, thanks!")
        _read_until(agent, "[Sara]: great, thanks!", 30, aseen)
        say(agent, "close Duplicate charge reversed.")
        _read_until(chat, "Ticket closed: Duplicate charge reversed.", 30, cseen)
        _read_until(chat, "Nova", 30, cseen)
        say(chat, "/quit")
        _read_until(chat, "session p9-d4", 60, cseen)
        say(agent, "quit")
        _read_until(agent, "Signed out.", 30, aseen)
        assert chat.wait(60) == 0 and agent.wait(60) == 0
    finally:
        for proc in (chat, agent):
            if proc.poll() is None:
                proc.kill()
    out = "".join(cseen)
    assert "Loading weights" not in out and "it/s]" not in out                 # no progress bars in the chat
    saved = DialogueState.load("p9-d4", sessions)
    assert saved.outcome() == "handed_off" and any(t["role"] == "agent" for t in saved.transcript)
    assert saved.slots == {} and saved.phase == "CLOSED"
    handoff_event = [e for e in saved.events if e["type"] == "handoff"][-1]
    assert handoff_event["intent"] == "payment_issue" and handoff_event["reason"] == "always_escalate_intent"
