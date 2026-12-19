"""Chat with Nova, the NovaTech support bot, in a terminal (spec §7.15; terminal 1 of the handoff demo).

Course topic: Chatbots — the customer front end of a task-oriented dialogue
system with a live human handoff (logic in :mod:`chatbot.cli.customer`).

Usage:
    python scripts/chat.py [--debug] [--session <id>] [--no-transformers]
                           [--profile gpu|cpu] [--ignore-hours]
                           [--handoff-dir DIR] [--sessions-dir DIR]

--debug            after each message: intent, confidence, top 3, entities, sentiment, latency
--session ID       resume a saved conversation (data/sessions/ID.json) or start one with that id
--no-transformers  CPU profile without Transformer NLU models (TF-IDF SVM, BiLSTM tagger, lexicon sentiment)
--profile          override hardware.profile of config/config.json
--ignore-hours     treat the support team as available (live handoff outside Sun-Thu 9:00-17:00 Cairo)
--handoff-dir      ticket folder (default data/handoff; give the agent console the same one)
--sessions-dir     session folder (default data/sessions)

Commands inside the chat: /agent (talk to a person), /restart, /quit. Ctrl+C saves and exits.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot.cli.console import Console, configure_stdio  # noqa: E402
from chatbot.cli.customer import PROMPT, build_chat  # noqa: E402

BANNER = r"""
 _   _
| \ | | _____   ____ _    NovaTech customer support
|  \| |/ _ \ \ / / _` |   Type your message and press Enter.
| |\  | (_) \ V / (_| |   /agent = talk to a person, /restart, /quit
|_| \_|\___/ \_/ \__,_|   Ctrl+C saves the conversation and exits.
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with Nova, the NovaTech support bot.")
    p.add_argument("--debug", action="store_true", help="show the NLU analysis of every message (and DEBUG logs)")
    p.add_argument("--session", metavar="ID", help="resume (or start) the session with this id")
    p.add_argument("--no-transformers", action="store_true", help="CPU NLU without Transformer models")
    p.add_argument("--profile", choices=("gpu", "cpu"), help="override hardware.profile")
    p.add_argument("--ignore-hours", action="store_true", help="live handoff even outside support hours")
    p.add_argument("--handoff-dir", metavar="DIR", help="ticket folder (default: data/handoff)")
    p.add_argument("--sessions-dir", metavar="DIR", help="session folder (default: data/sessions)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_stdio()
    from chatbot.config import load_config, set_global_seed
    from chatbot.utils.logging_setup import setup_logging

    setup_logging(level="DEBUG" if args.debug else None, console_level=logging.WARNING if args.debug else logging.ERROR,
                  cfg=load_config())
    set_global_seed()
    console = Console(prompt=PROMPT)
    console.print(BANNER)
    try:
        chat = build_chat(console, debug=args.debug, no_transformers=args.no_transformers, profile=args.profile,
                          ignore_hours=args.ignore_hours, handoff_dir=args.handoff_dir,
                          sessions_dir=args.sessions_dir)
    except KeyboardInterrupt:
        console.print("\nCancelled.")
        return 130
    except ImportError as exc:                # wrong interpreter: the packages live in the project's venv
        logging.getLogger("chat").warning("Could not load the bot: %s (python: %s)", exc, sys.executable)
        console.print(f"A required Python package is missing: {exc.name or exc}.",
                      f"This Python ({sys.executable}) is not the project's environment. Activate it first:",
                      "    .venv\\Scripts\\activate",
                      "or run the script with it directly:  .venv\\Scripts\\python.exe scripts\\chat.py")
        return 1
    except Exception as exc:  # noqa: BLE001 - a clear message instead of a traceback (spec §11)
        logging.getLogger("chat").exception("Could not load the bot")
        console.print(f"Could not load the models: {exc}",
                      "Train them first: python scripts/train_all.py (see README), or try --no-transformers.")
        return 1
    return chat.run(session_id=args.session)


if __name__ == "__main__":
    sys.exit(main())
