"""High-precision entity extraction with regular expressions and dictionaries.

Course topic: Regular Expressions (``finditer``, look-arounds, alternation,
character classes) and character-based similarity (``nltk.edit_distance`` for
fuzzy product names). Spec §7.6 ``regex_entities.py`` — the first and most
trusted extractor (confidence 0.99).

:func:`extract_regex_entities` returns non-overlapping :class:`Entity` objects
in text order. Rules are applied in priority order and a later match may not
overlap an earlier one:

1. URLs are claimed (never returned) so an e-mail inside a link is skipped.
2. ``email`` (lower-cased), ``invoice_number`` (``INV-YYYY-NNNNN``),
   ``serial_number`` (``SN-XXXXXXXXXX``), explicit ``order_number``
   (``ORD-100234``, ``ord100234``, ``#100234`` -> ``ORD-100234``).
3. Numeric dates (``14/12/2026``, ``2026-12-14``) before phones, so a date is
   never read as a phone number.
4. ``refund_amount``: ``EGP 120``, ``$1,250.50``, ``300 pounds`` ->
   ``"<CODE> <amount>"``.
5. ``phone``: numbers with an international prefix (``+`` / ``00``, 2–6 digit
   groups), then the cleaner's PHONE pattern; 7–15 digits; Egyptian mobiles
   -> ``+20XXXXXXXXXX``.
6. A bare 6-digit number is an ``order_number`` only if the expected slot is
   ``order_number`` or the message says "order" / "purchase" / "#".
7. ``payment_method`` synonyms -> canonical name; ``device_model`` by fuzzy
   match (edit distance <= 2) of 1–4-token windows against the product list;
   word dates ("yesterday", "last week", "12 March") -> ``date``
   (informational only).

Normalization is shared with :mod:`chatbot.dialogue.validators`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from chatbot.dialogue import validators as V
from chatbot.preprocessing.regex_cleaner import (
    EMAIL_RE,
    INVOICE_RE,
    ORDER_BARE_RE,
    ORDER_EXPLICIT_RE,
    PHONE_RE,
    SERIAL_RE,
    URL_RE,
)

REGEX_CONFIDENCE = 0.99
PAYMENT_CONFIDENCE = 0.95
DATE_CONFIDENCE = 0.9

_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?"
MONEY_RE = re.compile(
    rf"(?<![\w$£€])(?:(?:EGP|USD|GBP|EUR|LE)\s?|[$£€]\s?){_NUM}(?![\d,])"
    rf"|(?<![\w.,]){_NUM}\s?(?:EGP|USD|GBP|EUR|LE|egyptian pounds?|pounds?|dollars?|euros?)\b",
    re.IGNORECASE)
NUMERIC_DATE_RE = re.compile(r"(?<![\w/.-])(?:\d{1,2}[/.-]\d{1,2}[/.-](?:\d{4}|\d{2})|\d{4}-\d{2}-\d{2})(?![\w/-])")
_MONTHS = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
           r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
WORD_DATE_RE = re.compile(
    rf"\b(?:yesterday|today|tomorrow|tonight|(?:last|this|next)\s+(?:week|month|year|night|"
    rf"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    rf"(?:on\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTHS})\b(?:,?\s+\d{{4}})?|"
    rf"(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?|"
    rf"\d+\s+(?:days?|weeks?|months?)\s+ago)\b",
    re.IGNORECASE)
# "+20 10 1234 5678", "0020 122 345 6789", "+33 6 12 34 56 78": an international prefix followed by
# 2–6 digit groups (the cleaner's PHONE pattern only covers up to three groups).
INTL_PHONE_RE = re.compile(r"(?<![\w+])(?:\+|00(?=[1-9]))\d{1,3}(?:[\s-]?\(?\d{1,4}\)?){2,6}(?![\w])")
ORDER_CUE_RE = re.compile(r"\b(?:order|orders|purchase|purchases)\b|#", re.IGNORECASE)
_WORD_SPAN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
MAX_PRODUCT_TOKENS = 4


@dataclass
class Entity:
    """One extracted slot value with its character span in the message."""

    slot: str
    value: str                 # surface text
    normalized: str            # canonical form (validators)
    start: int | None          # character offsets in the (cleaned) message; None for whole-message values
    end: int | None
    source: str                # regex | expected | tagger:<name> | ner | heuristic | dictionary
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def overlaps(self, other: "Entity") -> bool:
        if None in (self.start, self.end, other.start, other.end):
            return False
        return self.start < other.end and other.start < self.end  # type: ignore[operator]


class _Spans:
    """Accepted character spans; a new candidate must not overlap any of them."""

    def __init__(self) -> None:
        self.spans: list[tuple[int, int]] = []

    def free(self, start: int, end: int) -> bool:
        return all(end <= s or start >= e for s, e in self.spans)

    def take(self, start: int, end: int) -> None:
        self.spans.append((start, end))


def _trim(text: str, start: int, end: int, chars: str = " -.,;:") -> tuple[int, int]:
    while end > start and text[end - 1] in chars:
        end -= 1
    return start, end


def _product_matches(text: str, spans: _Spans) -> list[Entity]:
    """Fuzzy product names over 1–4-word windows (best distance first, then longest)."""
    words = [(m.start(), m.end()) for m in _WORD_SPAN_RE.finditer(text)]
    if not V.products() or not words:
        return []
    candidates: list[tuple[int, int, int, int, str]] = []   # (distance, -length, start, end, name)
    for n in range(MAX_PRODUCT_TOKENS, 0, -1):
        for i in range(len(words) - n + 1):
            start, end = words[i][0], words[i + n - 1][1]
            if not text[start:start + 2].lower() == "no" and not text[start:start + 1].lower() == "n":
                continue                                    # every product name starts with "Nova"
            hit = V.fuzzy_product(text[start:end])
            if hit:
                candidates.append((hit[1], -(end - start), start, end, hit[0]))
    out: list[Entity] = []
    for dist, _, start, end, name in sorted(candidates):
        if spans.free(start, end):
            spans.take(start, end)
            out.append(Entity("device_model", text[start:end], name, start, end, "regex",
                              round(REGEX_CONFIDENCE - 0.03 * dist, 3)))
    return out


def _payment_matches(text: str, spans: _Spans) -> list[Entity]:
    out: list[Entity] = []
    low = text.lower()
    for syn in sorted(V.payment_synonyms(), key=len, reverse=True):
        for m in re.finditer(rf"(?<![\w-]){re.escape(syn)}(?![\w-])", low):
            if spans.free(m.start(), m.end()):
                spans.take(m.start(), m.end())
                out.append(Entity("payment_method", text[m.start():m.end()], V.payment_synonyms()[syn],
                                  m.start(), m.end(), "regex", PAYMENT_CONFIDENCE))
    return out


def extract_regex_entities(text: str, expected_slot: str | None = None) -> list[Entity]:
    """All regex / dictionary entities in ``text`` (non-overlapping, in text order)."""
    spans = _Spans()
    out: list[Entity] = []

    def add(slot: str, start: int, end: int, normalized: str | None, conf: float = REGEX_CONFIDENCE) -> None:
        if normalized is not None and end > start and spans.free(start, end):
            spans.take(start, end)
            out.append(Entity(slot, text[start:end], normalized, start, end, "regex", conf))

    for m in URL_RE.finditer(text):
        spans.take(*_trim(text, m.start(), m.end(), ".,;:!?)"))
    for m in EMAIL_RE.finditer(text):
        add("email", m.start(), m.end(), V.normalize_email(m.group(0)))
    for m in INVOICE_RE.finditer(text):
        add("invoice_number", m.start(), m.end(), V.normalize_invoice(m.group(0)))
    for m in SERIAL_RE.finditer(text):
        add("serial_number", m.start(), m.end(), V.normalize_serial(m.group(0)))
    for m in ORDER_EXPLICIT_RE.finditer(text):
        add("order_number", m.start(), m.end(), V.normalize_order(m.group(0).replace(" ", "")))
    for m in NUMERIC_DATE_RE.finditer(text):
        add("date", m.start(), m.end(), m.group(0), DATE_CONFIDENCE)
    for m in MONEY_RE.finditer(text):
        add("refund_amount", m.start(), m.end(), V.normalize_money(m.group(0)))
    for m in INTL_PHONE_RE.finditer(text):
        start, end = _trim(text, m.start(), m.end())
        add("phone", start, end, V.normalize_phone(text[start:end]))
    for m in PHONE_RE.finditer(text):
        start, end = _trim(text, m.start(), m.end())
        if V.digits_of(text[start:end]) and len(V.digits_of(text[start:end])) == 6:
            continue                                        # a 6-digit number is an order candidate, not a phone
        add("phone", start, end, V.normalize_phone(text[start:end]))
    if expected_slot == "order_number" or ORDER_CUE_RE.search(text):
        for m in ORDER_BARE_RE.finditer(text):
            add("order_number", m.start(), m.end(), V.normalize_order(m.group(0)))
    out.extend(_payment_matches(text, spans))
    out.extend(_product_matches(text, spans))
    for m in WORD_DATE_RE.finditer(text):
        add("date", m.start(), m.end(), " ".join(m.group(0).lower().split()), DATE_CONFIDENCE)
    return sorted(out, key=lambda e: (e.start or 0, e.end or 0))
