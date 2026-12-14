"""Regex cleaning and entity masking applied before tokenization.

Course topic: Regular Expressions (``re.findall`` / ``search`` / ``split`` /
``sub``) — Text Pre-Processing.

:func:`clean` normalizes the raw message (quotes, control characters,
whitespace, repeated punctuation, emoji). :func:`mask_entities` replaces
e-mails, URLs, phone numbers, order / invoice / serial numbers with stable
placeholder tokens (``__EMAIL__`` ...) so the tokenizer cannot break them and
the intent models see one token per entity type. The mapping keeps the
original strings for the entity extractor (P5).

Masking resolves overlaps by priority (DECISIONS D-027): URL > EMAIL >
INVOICE > SERIAL > explicit ORDER ("ORD-100234", "#100234") > PHONE
(7–15 digits) > bare 6-digit ORDER. So "+44 7700 900123" is one phone, not a
phone fragment plus an order number. The word "order" in "order 100234" is
kept ("order __ORDER__") because it is an intent signal.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --- patterns (spec §7.2; compiled module-level constants) ------------------------

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Spec pattern, wrapped in look-arounds so a match never starts or ends inside
# a longer number / word (and never starts just after a "+").
PHONE_RE = re.compile(
    r"(?<![\w+])(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3,4}[\s-]?\d{3,4}(?!\w)"
)
# Spec ORDER pattern (prefix optional, captures the 6 digits).
ORDER_RE = re.compile(r"\b(?:ord(?:er)?[\s#:-]*)?#?(\d{6})\b", re.IGNORECASE)
ORDER_EXPLICIT_RE = re.compile(r"\bORD-?\d{6}\b|#\s?\d{6}\b", re.IGNORECASE)
ORDER_BARE_RE = re.compile(r"(?<![\w#-])\d{6}(?![\w-])")
INVOICE_RE = re.compile(r"\bINV-?\d{4}-?\d{5}\b", re.IGNORECASE)
# Spec: r"\bSN-?[A-Z0-9]{8,12}\b". Case-insensitive only with the hyphen, so
# lowercase words such as "snowboarding" are not serials.
SERIAL_RE = re.compile(r"\b(?:[Ss][Nn]-[A-Za-z0-9]{8,12}|SN[A-Z0-9]{8,12})\b")
MULTISPACE_RE = re.compile(r"\s+")
REPEATED_PUNCT_RE = re.compile(r"([!?.])\1{2,}")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
    "\U0001FA00-\U0001FAFF"
    "☀-⛿"          # misc symbols
    "✀-➿"          # dingbats
    "️"                 # variation selector
    "‍"                 # zero-width joiner
    "]+"
)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

PATTERNS: dict[str, re.Pattern[str]] = {
    "URL": URL_RE,
    "EMAIL": EMAIL_RE,
    "PHONE": PHONE_RE,
    "ORDER": ORDER_RE,
    "ORDER_EXPLICIT": ORDER_EXPLICIT_RE,
    "INVOICE": INVOICE_RE,
    "SERIAL": SERIAL_RE,
    "MULTISPACE": MULTISPACE_RE,
    "REPEATED_PUNCT": REPEATED_PUNCT_RE,
    "EMOJI": EMOJI_RE,
}

# --- placeholders -------------------------------------------------------------------

PLACEHOLDERS: dict[str, str] = {
    "URL": "__URL__",
    "EMAIL": "__EMAIL__",
    "PHONE": "__PHONE__",
    "ORDER": "__ORDER__",
    "INVOICE": "__INVOICE__",
    "SERIAL": "__SERIAL__",
}
PLACEHOLDER_TOKENS: frozenset[str] = frozenset(PLACEHOLDERS.values())
PLACEHOLDER_RE = re.compile("|".join(re.escape(p) for p in sorted(PLACEHOLDER_TOKENS)))

PHONE_MIN_DIGITS = 7
PHONE_MAX_DIGITS = 15

_QUOTE_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "´": "'", "`": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "–": "-", "—": "-", "−": "-",
    " ": " ", " ": " ", "​": "",
})


@dataclass(frozen=True)
class MaskedSpan:
    """One masked entity in the cleaned text (character offsets, end exclusive)."""

    kind: str      # "EMAIL", "PHONE", ...
    start: int
    end: int
    text: str

    @property
    def placeholder(self) -> str:
        return PLACEHOLDERS[self.kind]


def is_placeholder(token: str) -> bool:
    """True for the mask tokens ``__EMAIL__``, ``__ORDER__`` ..."""
    return token in PLACEHOLDER_TOKENS


def remove_emoji(text: str) -> str:
    """Delete emoji characters (``re.sub``)."""
    return EMOJI_RE.sub(" ", text)


def clean(text: str, strip_emoji: bool = True) -> str:
    """Normalize a raw message.

    Strips, applies Unicode NFKC, maps curly quotes / dashes to ASCII, removes
    control characters (and emoji unless ``strip_emoji`` is False), squashes
    runs of 3+ identical ``! ? .`` to two, and collapses whitespace. "?" is
    kept: it is a question signal.
    """
    if not text:
        return ""
    out = unicodedata.normalize("NFKC", text).translate(_QUOTE_MAP)
    out = CONTROL_RE.sub(" ", out)
    if strip_emoji:
        out = remove_emoji(out)
    out = REPEATED_PUNCT_RE.sub(r"\1\1", out)
    return MULTISPACE_RE.sub(" ", out).strip()


def _digit_count(s: str) -> int:
    return sum(ch.isdigit() for ch in s)


def find_entities(text: str) -> list[MaskedSpan]:
    """All maskable entities in ``text``, non-overlapping, in text order.

    Matches are taken in priority order (see module docstring); a match that
    overlaps an already accepted one is dropped.
    """
    candidates: list[tuple[str, re.Pattern[str]]] = [
        ("URL", URL_RE),
        ("EMAIL", EMAIL_RE),
        ("INVOICE", INVOICE_RE),
        ("SERIAL", SERIAL_RE),
        ("ORDER", ORDER_EXPLICIT_RE),
        ("PHONE", PHONE_RE),
        ("ORDER", ORDER_BARE_RE),
    ]
    taken: list[MaskedSpan] = []

    def free(start: int, end: int) -> bool:
        return all(end <= s.start or start >= s.end for s in taken)

    for kind, pattern in candidates:
        for m in pattern.finditer(text):
            start, end = m.span()
            if kind == "PHONE":
                # strip trailing separators the pattern may include
                span_text = m.group(0).rstrip(" -")
                end = start + len(span_text)
                if not PHONE_MIN_DIGITS <= _digit_count(span_text) <= PHONE_MAX_DIGITS:
                    continue
            if kind == "URL":
                # do not swallow sentence-final punctuation
                stripped = m.group(0).rstrip(".,;:!?)")
                end = start + len(stripped)
            if end > start and free(start, end):
                taken.append(MaskedSpan(kind, start, end, text[start:end]))
    return sorted(taken, key=lambda s: s.start)


def mask_entities(text: str) -> tuple[str, dict[str, list[str]]]:
    """Replace entities by placeholder tokens.

    Returns:
        ``(masked_text, mapping)`` where ``mapping`` maps each placeholder
        (e.g. ``"__EMAIL__"``) to the original strings in order of appearance.
        Placeholders are padded with spaces so they always stand alone
        ("ord100234," -> "__ORDER__ ,").
    """
    spans = find_entities(text)
    mapping: dict[str, list[str]] = {}
    pieces: list[str] = []
    pos = 0
    for span in spans:
        pieces.append(text[pos:span.start])
        pieces.append(f" {span.placeholder} ")
        mapping.setdefault(span.placeholder, []).append(span.text)
        pos = span.end
    pieces.append(text[pos:])
    masked = MULTISPACE_RE.sub(" ", "".join(pieces)).strip()
    return masked, mapping
