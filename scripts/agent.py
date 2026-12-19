"""The customer care executive console (spec §7.15; terminal 2 of the handoff demo).

Course topic: Chatbots — human handoff: the agent picks up the bot's tickets
(structured summary + transcript) and chats live with the customer (logic in
:mod:`chatbot.cli.agent`).

Usage:
    python scripts/agent.py --name Omar [--handoff-dir DIR]

Commands: list [all] | open <ticket> | reply <text> (or just type while a
ticket is open) | close <note> | back | help | quit
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot.cli.agent import build_agent_console  # noqa: E402
from chatbot.cli.console import Console, configure_stdio  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NovaTech customer care executive console.")
    p.add_argument("--name", default="Agent", help="your name, shown to the customer (e.g. Omar)")
    p.add_argument("--handoff-dir", metavar="DIR", help="ticket folder (default: data/handoff)")
    p.add_argument("--debug", action="store_true", help="DEBUG logs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_stdio()
    from chatbot.utils.logging_setup import setup_logging

    setup_logging(level="DEBUG" if args.debug else None,
                  console_level=logging.WARNING if args.debug else logging.ERROR)
    name = " ".join(args.name.split()) or "Agent"
    console = Console(prompt=f"{name}> ")
    agent = build_agent_console(name, console, handoff_dir=args.handoff_dir)
    return agent.run()


if __name__ == "__main__":
    sys.exit(main())
