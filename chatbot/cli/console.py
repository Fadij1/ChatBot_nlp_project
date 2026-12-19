"""Thread-safe terminal output shared by the customer chat and the agent console.

Course topic: Chatbots — the text user interface of a dialogue system: a
foreground input loop plus a background polling thread that prints messages
from the other side of the handoff (supporting code, stdlib only, no NLP
technique). Spec §7.12 / §7.15.

* :class:`Console` — one lock around every write, so a line from the polling
  thread never cuts a line of the main thread in two. While the main thread
  waits in ``input()``, :meth:`Console.async_print` starts on a fresh line and
  shows the prompt again afterwards.
* :class:`Spinner` — the "Loading models..." line with a small spinner (a
  plain line when the output is not a terminal, e.g. in tests or pipes).
* :func:`configure_stdio` — never crash on a character the console code page
  cannot show (Windows), and keep Hugging Face progress bars out of the chat.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Callable, TextIO

SPINNER_FRAMES = "|/-\\"


def configure_stdio() -> None:
    """Replace unprintable characters instead of raising, and quieten library progress output."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class Console:
    """Line-oriented output with a lock; knows when the main thread shows the input prompt."""

    def __init__(self, stream: TextIO | None = None, prompt: str = "> ", interactive: bool | None = None) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.prompt = prompt
        if interactive is None:
            isatty = getattr(self.stream, "isatty", None)
            interactive = bool(isatty and isatty())
        self.interactive = interactive
        self.lock = threading.RLock()
        self.reading = False

    def _write(self, text: str) -> None:
        self.stream.write(text)
        self.stream.flush()

    def print(self, *lines: str) -> None:
        """Print each line (the main thread)."""
        with self.lock:
            for line in lines:
                self._write(f"{line}\n")

    def async_print(self, *lines: str) -> None:
        """Print from a background thread: a fresh line first and the prompt again if ``input()`` waits."""
        if not lines:
            return
        with self.lock:
            if self.reading:
                self._write("\r" if self.interactive else "\n")
            for line in lines:
                self._write(f"{line}\n")
            if self.reading:
                self._write(self.prompt)

    def read(self, input_fn: Callable[[str], str] = input) -> str:
        """One line from the user (``KeyboardInterrupt`` / ``EOFError`` propagate)."""
        self.reading = True
        try:
            return input_fn(self.prompt)
        finally:
            self.reading = False


class Spinner:
    """``with Spinner(console, "Loading models..."):`` — a spinner on a terminal, one line elsewhere."""

    def __init__(self, console: Console, text: str, interval: float = 0.12) -> None:
        self.console = console
        self.text = text
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.seconds = 0.0

    def _spin(self) -> None:
        i = 0
        while not self._stop.wait(self.interval):
            with self.console.lock:
                self.console._write(f"\r{self.text} {SPINNER_FRAMES[i % len(SPINNER_FRAMES)]}")
            i += 1

    def __enter__(self) -> "Spinner":
        self._t0 = time.perf_counter()
        if self.console.interactive:
            with self.console.lock:
                self.console._write(self.text)
            self._thread = threading.Thread(target=self._spin, name="spinner", daemon=True)
            self._thread.start()
        else:
            self.console.print(self.text)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.seconds = time.perf_counter() - self._t0
        status = "done" if exc_type is None else "failed"
        line = f"{self.text} {status} ({self.seconds:.1f} s)"
        with self.console.lock:
            self.console._write(f"\r{line}\n" if self.console.interactive else f"{line}\n")


class Poller:
    """A daemon thread calling ``fn()`` every ``interval`` seconds until :meth:`stop` (errors are logged)."""

    def __init__(self, fn: Callable[[], Any], interval: float, name: str = "poller",
                 on_error: Callable[[BaseException], None] | None = None) -> None:
        self.fn = fn
        self.interval = max(0.05, float(interval))
        self.name = name
        self.on_error = on_error
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop = threading.Event()             # a fresh event: a thread stopped earlier never restarts
        self._thread = threading.Thread(target=self._loop, args=(self._stop,), name=self.name, daemon=True)
        self._thread.start()

    def _loop(self, stop: threading.Event) -> None:
        while not stop.wait(self.interval):
            try:
                self.fn()
            except Exception as exc:  # noqa: BLE001 - a polling error must not kill the thread
                if self.on_error is not None:
                    self.on_error(exc)

    def stop(self, join: bool = True) -> None:
        self._stop.set()
        if join and self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=max(1.0, 3 * self.interval))
        self._thread = None
