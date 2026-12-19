"""ELIZA-style reflection for clarification questions.

Course topic: Chatbots — ELIZA (Weizenbaum, 1966), the first pattern-matching
chatbot: a decomposition pattern matches the user's sentence, pronouns are
reflected ("my laptop" -> "your laptop") and a reassembly template echoes it
back. Spec §7.11 ``eliza.py``.

Used when the intent classifier finds no in-scope intent: instead of a blunt
"I didn't understand", the bot echoes what the customer said and offers three
numbered options::

    I'm not sure I understood. You said your laptop is broken — is this about
    1) a technical issue  2) an order  3) your account?

* :data:`REFLECTIONS` — the pronoun table (i -> you, my -> your, am -> are,
  me -> you, i'm -> you are, mine -> yours, myself -> yourself, ...).
* :data:`PATTERNS` — the decomposition -> reassembly rules, tried in order:
  5 keys (need / want / would like, "I am", "my X", "I can't", and a
  catch-all echo; "I'd like" is the same key as "would like").
* :func:`clarify` builds the question; :func:`match_option` reads the reply
  ("2", "the second one", "order" -> option 2).
"""

from __future__ import annotations

import re
from typing import Callable

REFLECTIONS: dict[str, str] = {
    "i": "you", "me": "you", "my": "your", "mine": "yours", "myself": "yourself", "am": "are",
    "i'm": "you are", "im": "you are", "i've": "you have", "i'll": "you will", "i'd": "you would",
    "was": "were", "we": "you", "us": "you", "our": "your", "ours": "yours",
}
_WORD_RE = re.compile(r"(?<![\w'-])[A-Za-z]+(?:'[A-Za-z]+)?(?![\w'-])")
_GREETING_RE = re.compile(r"^\s*(?:hi|hey|hello|ok(?:ay)?|so|well|um+|uh+)\b[\s,!.]*", re.IGNORECASE)

OPTIONS: tuple[str, ...] = ("a technical issue", "an order", "your account")
_OPTION_WORDS: dict[int, tuple[str, ...]] = {
    1: ("1", "first", "technical", "tech", "device"),
    2: ("2", "second", "order", "orders", "delivery", "package"),
    3: ("3", "third", "account", "login", "password"),
}


def reflect(text: str) -> str:
    """Swap first-person words for second-person ones ("my laptop" -> "your laptop"); the rest is kept as is."""
    return _WORD_RE.sub(lambda m: REFLECTIONS.get(m.group(0).lower(), m.group(0)), text)


def _rest(m: re.Match[str], group: int = 1) -> str:
    return reflect(m.group(group)).strip()


# decomposition pattern -> reassembly (ELIZA "keys"), tried in this order
PATTERNS: list[tuple[re.Pattern[str], Callable[[re.Match[str]], str]]] = [
    (re.compile(r"^(?:i|we)\s+(?:really\s+)?(need|want|would like)\b\s*(.*)$", re.IGNORECASE),
     lambda m: f"you {m.group(1).lower()} {_rest(m, 2)}".strip()),
    (re.compile(r"^(?:i'd|we'd)\s+like\b\s*(.*)$", re.IGNORECASE), lambda m: f"you would like {_rest(m)}".strip()),
    (re.compile(r"^(?:i'm|im|i am)\b\s*(.*)$", re.IGNORECASE), lambda m: f"you are {_rest(m)}".strip()),
    (re.compile(r"^my\b\s*(.*)$", re.IGNORECASE), lambda m: f"your {_rest(m)}".strip()),
    (re.compile(r"^(?:i\s+)?(?:can't|cannot|can not)\b\s*(.*)$", re.IGNORECASE),
     lambda m: f"you can't {_rest(m)}".strip()),
    (re.compile(r"^(.+)$", re.IGNORECASE | re.DOTALL), lambda m: _rest(m)),
]


def echo(text: str, max_words: int = 15) -> str:
    """The customer's message reflected by the first matching pattern (at most ``max_words`` words)."""
    text = _GREETING_RE.sub("", " ".join(str(text).split())).strip().rstrip(".!?…").strip()
    if not text:
        return ""
    for pattern, reassemble in PATTERNS:
        m = pattern.match(text)
        if m:
            out = reassemble(m)
            break
    words = out.split()
    if len(words) > max_words:
        out = " ".join(words[:max_words]) + "..."
    return out


def options_text() -> str:
    return "  ".join(f"{i}) {o}" for i, o in enumerate(OPTIONS, start=1))


def clarify(text: str, max_words: int = 15) -> str:
    """"I'm not sure I understood. You said <echo> — is this about 1) ... 2) ... 3) ...?\""""
    said = echo(text, max_words)
    lead = f"I'm not sure I understood. You said {said} —" if said else "I'm not sure I understood —"
    return f"{lead} is this about {options_text()}?"


def match_option(text: str) -> int | None:
    """Option number chosen by a reply ("2", "2)", "the second one", "an order"), or None."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    if not words or len(words) > 6:
        return None
    hits = {n for n, keys in _OPTION_WORDS.items() if any(w in keys for w in words)}
    return hits.pop() if len(hits) == 1 else None
