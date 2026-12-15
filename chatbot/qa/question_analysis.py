"""Question Analysis Module of the KB question-answering system.

Course topic: Question Answering — the first of the three QA modules
(question analysis -> passage retrieval -> answer extraction): question
classification by wh-word and patterns, expected answer type, focus and
keywords (POS-filtered lemmas, POS tagging from §7.3), plus the dialogue's
intent as a retrieval hint. Spec §7.8 ``question_analysis.py``.

Question classes. A question that STARTS with an auxiliary (can / is / do /
will ...) is YES_NO unless it is a "how ..." question, even when a wh-word
appears later ("Is it possible to change where my parcel goes?"). Otherwise
the patterns are checked in this order, first match wins:

==========  =======================================================  ============
class       patterns (lower-cased question)                          answer type
==========  =======================================================  ============
TIME        how long, when, how many days/weeks/hours, what time      DURATION
AMOUNT      how much, cost, fee, price                                MONEY
PROCEDURE   how do/can/should I ..., how to, steps to, what do I do   STEPS
LIST        which ..., what (payment|...) methods / options / ways    LIST
LOCATION    where, address                                            PLACE
DEFINITION  what is / what's / what are / define / meaning of         DESCRIPTION
YES_NO      is it possible                                            YES_NO
GENERAL     anything else                                             TEXT
==========  =======================================================  ============

``keywords`` = lemmas of NOUN / VERB / ADJ tokens minus stopwords;
``focus`` = the first noun chunk (ADJ* NOUN+) after the wh-word.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

QUESTION_CLASSES: tuple[str, ...] = ("TIME", "AMOUNT", "PROCEDURE", "LIST", "LOCATION", "DEFINITION", "YES_NO", "GENERAL")
ANSWER_TYPES: dict[str, str] = {
    "TIME": "DURATION", "AMOUNT": "MONEY", "PROCEDURE": "STEPS", "LIST": "LIST", "LOCATION": "PLACE",
    "DEFINITION": "DESCRIPTION", "YES_NO": "YES_NO", "GENERAL": "TEXT",
}
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("TIME", re.compile(r"\bhow long\b|\bwhen\b|\bhow many (?:business )?(?:days|weeks|hours|months|minutes)\b|"
                        r"\bwhat time\b|\bhow soon\b|\bhow quickly\b")),
    ("AMOUNT", re.compile(r"\bhow much\b|\bcosts?\b|\bfees?\b|\bprices?\b")),
    ("PROCEDURE", re.compile(r"\bhow (?:do|can|could|should|would|will|to)\b|\bsteps? to\b|\bwhat (?:do|should) i do\b|"
                             r"\bwhat'?s the (?:process|procedure)\b")),
    ("LIST", re.compile(r"^\W*which\b|\bwhat (?:\w+ ){0,2}(?:methods|options|ways|types|kinds|products|cards)\b")),
    ("LOCATION", re.compile(r"\bwhere\b|\baddress\b")),
    ("DEFINITION", re.compile(r"^\W*(?:what is|what's|what are|whats)\b|\bdefine\b|\bmeaning of\b|\bwhat does .* mean\b")),
    ("YES_NO", re.compile(r"\bis it possible\b")),
)
_AUX_START = re.compile(r"^\W*(?:can|could|may|might|is|are|am|do|does|did|will|would|should|have|has|was|were)\b")
WH_WORDS = frozenset({"what", "which", "when", "where", "why", "how", "who", "whom", "whose", "can", "could", "may",
                      "is", "are", "do", "does", "did", "will", "would", "should"})
KEYWORD_TAGS = frozenset({"NOUN", "VERB", "ADJ"})
# auxiliaries are VERB in the universal tagset but carry no topic
_AUX_LEMMAS = frozenset({"be", "do", "have", "can", "could", "may", "might", "will", "would", "shall", "should", "must",
                         "get", "want", "need", "like", "know", "tell", "let"})


@dataclass
class QuestionAnalysis:
    """Output of :func:`analyze`."""

    text: str
    qclass: str
    answer_type: str
    focus: str | None
    keywords: list[str]
    intent_hint: str | None = None
    pos: list[tuple[str, str]] = field(default_factory=list)


def classify_question(text: str) -> str:
    """Question class by wh-word / pattern (see module docstring)."""
    low = " ".join(text.lower().split())
    if _AUX_START.search(low) and not re.search(r"\bhow\b", low):
        return "YES_NO"
    for name, pattern in _PATTERNS:
        if pattern.search(low):
            return name
    return "GENERAL"


def _stopwords() -> frozenset[str]:
    from chatbot.similarity.text_similarity import _all_stopwords

    return _all_stopwords()


def keywords_and_focus(pos: list[tuple[str, str]], lemmas: list[str]) -> tuple[list[str], str | None]:
    """Keywords (NOUN/VERB/ADJ lemmas minus stopwords, in order, unique) and the focus noun chunk."""
    stop = _stopwords()
    keywords: list[str] = []
    for (_, tag), lem in zip(pos, lemmas):
        lem = lem.lower()
        if tag in KEYWORD_TAGS and lem.isalpha() and lem not in stop and lem not in _AUX_LEMMAS and lem not in keywords:
            keywords.append(lem)
    start = next((i + 1 for i, (tok, _) in enumerate(pos) if tok.lower() in WH_WORDS), 0)
    focus: list[str] = []
    for i in range(start, len(pos)):
        tok, tag = pos[i]
        lem = lemmas[i].lower() if i < len(lemmas) else tok.lower()
        if tag in ("ADJ", "NOUN") and lem.isalpha() and lem not in stop:
            focus.append(lem)
        elif focus:
            if any(pos[j][1] == "NOUN" for j in range(i - len(focus), i)):
                break
            focus = []
    if focus and not any(tag == "NOUN" for _, tag in pos[start:]):
        focus = []
    return keywords, (" ".join(focus) if focus else None)


def analyze(pre: Any, intent: str | None = None, preprocessor: Any = None) -> QuestionAnalysis:
    """Analyze a question (a :class:`PreprocessedText`, or a raw string that is preprocessed first)."""
    if isinstance(pre, str):
        if preprocessor is None:
            from chatbot.preprocessing.preprocessor import Preprocessor

            preprocessor = Preprocessor.from_config()
        pre = preprocessor.process(pre)
    text = getattr(pre, "cleaned", None) or getattr(pre, "raw", "")
    qclass = classify_question(text)
    keywords, focus = keywords_and_focus(list(pre.pos), list(pre.lemmas))
    return QuestionAnalysis(text=text, qclass=qclass, answer_type=ANSWER_TYPES[qclass], focus=focus,
                            keywords=keywords, intent_hint=intent, pos=list(pre.pos))
