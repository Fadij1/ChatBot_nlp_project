"""Chat with Nova in a desktop window (a graphical alternative to ``scripts/chat.py``).

Course topic: Chatbots — a graphical front end of the dialogue system (logic in
:mod:`chatbot.cli.gui`; the turns go through the same NLU pipeline and
dialogue manager as the terminal chat, including the live human handoff).

Usage:
    python scripts/gui.py [--analysis] [--session <id>] [--no-transformers]
                          [--profile gpu|cpu] [--ignore-hours]
                          [--handoff-dir DIR] [--sessions-dir DIR]

--analysis         open with the "NLU analysis" panel (intent, confidence, top 3,
                   entities, sentiment, latency of the last message)
--session ID       resume a saved conversation (data/sessions/ID.json) or start one with that id
--no-transformers  CPU profile without Transformer NLU models
--profile          override hardware.profile of config/config.json
--ignore-hours     treat the support team as available (live handoff outside support hours)
--handoff-dir      ticket folder (default data/handoff; give the agent console the same one)
--sessions-dir     session folder (default data/sessions)

The human side of a handoff is the terminal agent console: python scripts/agent.py --name Omar
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with Nova, the NovaTech support bot, in a window.")
    p.add_argument("--analysis", action="store_true", help="show the NLU analysis panel from the start")
    p.add_argument("--session", metavar="ID", help="resume (or start) the session with this id")
    p.add_argument("--no-transformers", action="store_true", help="CPU NLU without Transformer models")
    p.add_argument("--profile", choices=("gpu", "cpu"), help="override hardware.profile")
    p.add_argument("--ignore-hours", action="store_true", help="live handoff even outside support hours")
    p.add_argument("--handoff-dir", metavar="DIR", help="ticket folder (default: data/handoff)")
    p.add_argument("--sessions-dir", metavar="DIR", help="session folder (default: data/sessions)")
    return p.parse_args(argv)


def dpi_aware() -> None:
    """Sharp text on high-DPI Windows screens (no effect elsewhere)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from chatbot.cli.console import configure_stdio

    configure_stdio()
    import tkinter as tk

    from chatbot.cli.customer import build_chat
    from chatbot.cli.gui import ChatWindow
    from chatbot.config import load_config, set_global_seed
    from chatbot.utils.logging_setup import setup_logging

    setup_logging(console_level=logging.ERROR, cfg=load_config())
    set_global_seed()
    dpi_aware()

    def loader(console):  # noqa: ANN001, ANN202 - runs in the window's loading thread
        return build_chat(console, debug=True, no_transformers=args.no_transformers, profile=args.profile,
                          ignore_hours=args.ignore_hours, handoff_dir=args.handoff_dir,
                          sessions_dir=args.sessions_dir)

    root = tk.Tk()
    scale = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
    width = 980 if args.analysis else 700
    root.geometry(f"{int(width * scale)}x{int(680 * scale)}")
    ChatWindow(root, loader, show_analysis=args.analysis, session_id=args.session)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
