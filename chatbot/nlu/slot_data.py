"""Slot-tagging data: placeholder -> slot mapping, template filling, BIO tags.

Course topic: Regular Expressions + Tokenization (regexp tokenizer with
character spans) and RNN slot filling — building the BIO (Begin / Inside /
Outside) training data for the slot taggers (spec §6.2, §6.4).

How a BIO example is built:
  1. A template contains Bitext placeholders ``{{Order Number}}`` or synthetic
     markers ``{device_model}``.
  2. :func:`fill_template` replaces each one with a sampled value and records
     the character span of the inserted value (adjacent spans of the same
     slot, e.g. ``{{Currency Symbol}}{{Refund Amount}}``, are merged).
  3. :func:`tokenize_with_spans` splits the text with an NLTK
     ``RegexpTokenizer`` that keeps e-mails, ``ORD-100234``, ``SN-...`` and
     ``INV-2026-00123`` as single tokens and returns character offsets.
  4. :func:`spans_to_bio` tags each token by span overlap: the first token of
     a value is ``B-<slot>``, the following ones ``I-<slot>``, the rest ``O``.

``PLACEHOLDER_TO_SLOT`` maps the Bitext placeholder names to the canonical
slot names of ``config/intents_schema.json``. Unknown placeholders map to
``"other"`` and are logged once.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from nltk.tokenize import RegexpTokenizer

logger = logging.getLogger(__name__)

OTHER_SLOT = "other"
OUTSIDE = "O"

# Spec §6.2: every Bitext placeholder.
PLACEHOLDER_RE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")
# Bitext placeholder OR synthetic marker such as {device_model}.
MARKER_RE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}|\{([a-z_]+)\}")

# Tokens: "+44" (phone prefix), words joined by - . @ ' / + (keeps e-mails,
# ORD-100234, INV-2026-00123, SN-..., "don't" whole), or one punctuation mark.
SLOT_TOKEN_PATTERN = r"\+\d+|\w+(?:[-.@'/+]\w+)*|[^\w\s]"
_TOKENIZER = RegexpTokenizer(SLOT_TOKEN_PATTERN)

# Bitext placeholders that are slot mentions (instructions) or slot echoes
# (responses). Company facts such as {{Customer Support Phone Number}} are not
# slots; they are filled from company_info.json by the response engine.
PLACEHOLDER_TO_SLOT: dict[str, str] = {
    "Order Number": "order_number",
    "order number": "order_number",
    "Invoice Number": "invoice_number",
    "Person Name": "customer_name",
    "Client Name": "customer_name",
    "Client First Name": "customer_name",
    "Client Last Name": "customer_name",
    "Client Full Name": "customer_name",
    "Account Type": "account_type",
    "Account Category": "account_type",
    "Delivery City": "city",
    "Delivery Country": "country",
    "Refund Amount": "refund_amount",
    "Money Amount": "refund_amount",
    # "$" in "{{Currency Symbol}}{{Refund Amount}}" is part of the amount span.
    "Currency Symbol": "refund_amount",
}

# Placeholders filled from a value pool other than their slot's own pool:
# Bitext writes the currency and the number as two placeholders, so each gets
# its part; the merged span is the whole amount.
PLACEHOLDER_TO_POOL: dict[str, str] = {
    "Currency Symbol": "currency_symbol",
    "Refund Amount": "amount_number",
    "Money Amount": "amount_number",
}

_warned_unmapped: set[str] = set()


def placeholder_to_slot(name: str) -> str:
    """Canonical slot of a Bitext placeholder name (unmapped -> ``"other"``, logged once)."""
    name = name.strip()
    slot = PLACEHOLDER_TO_SLOT.get(name)
    if slot is None:
        if name not in _warned_unmapped:
            _warned_unmapped.add(name)
            logger.info("Unmapped placeholder {{%s}} -> slot %r", name, OTHER_SLOT)
        return OTHER_SLOT
    return slot


def find_placeholders(text: str) -> list[str]:
    """Placeholder names in ``text`` (spec regex ``\\{\\{\\s*([^}]+?)\\s*\\}\\}``)."""
    return PLACEHOLDER_RE.findall(text)


def canonical_template(template: str) -> str:
    """Template with every placeholder replaced by ``{slot}`` (lower-case, single spaces).

    "{{Account Type}}" and "{{Account Category}}" both become "{account_type}",
    so two Bitext templates that differ only in such a synonym count as one
    source utterance (de-duplication and leakage checks).
    """

    def repl(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "{" + (PLACEHOLDER_TO_SLOT.get(name.strip(), name.strip()) if m.group(1) else name) + "}"

    return " ".join(MARKER_RE.sub(repl, template).lower().split())


@dataclass(frozen=True)
class Span:
    """Character span ``[start, end)`` of a slot value in a text."""

    start: int
    end: int
    slot: str


@dataclass(frozen=True)
class Marker:
    """One placeholder / marker found in a template."""

    name: str        # "Order Number" or "device_model"
    slot: str        # canonical slot
    pool: str        # value pool key in slot_values.json
    bitext: bool     # True for {{...}}, False for {...}


def parse_marker(match: re.Match[str], known_slots: Iterable[str] | None = None) -> Marker:
    """Turn a :data:`MARKER_RE` match into a :class:`Marker`."""
    if match.group(1) is not None:
        name = match.group(1).strip()
        slot = placeholder_to_slot(name)
        return Marker(name, slot, PLACEHOLDER_TO_POOL.get(name, slot), True)
    name = match.group(2)
    if known_slots is not None and name not in set(known_slots):
        logger.info("Unknown synthetic marker {%s} -> slot %r", name, OTHER_SLOT)
        return Marker(name, OTHER_SLOT, name, False)
    return Marker(name, name, name, False)


Sampler = Callable[[Marker], str]


def fill_template(template: str, sample: Sampler, known_slots: Iterable[str] | None = None) -> tuple[str, list[Span]]:
    """Replace every placeholder / marker with ``sample(marker)`` and track spans.

    A space is inserted when a value would otherwise be glued to a letter or
    digit of the template ("invoice{{Invoice Number}}" -> "invoice INV-...").
    Adjacent spans of the same slot (only whitespace between them) are merged.
    """
    out: list[str] = []
    spans: list[Span] = []
    pos = 0
    length = 0
    known = list(known_slots) if known_slots is not None else None
    for m in MARKER_RE.finditer(template):
        literal = template[pos:m.start()]
        out.append(literal)
        length += len(literal)
        marker = parse_marker(m, known)
        value = sample(marker).strip()
        prev_char = "".join(out)[-1:] if length else ""
        if value and prev_char.isalnum() and value[0].isalnum():
            out.append(" ")
            length += 1
        start = length
        out.append(value)
        length += len(value)
        next_char = template[m.end():m.end() + 1]
        if value and next_char.isalnum() and value[-1].isalnum():
            out.append(" ")
            length += 1
        if value:
            spans.append(Span(start, start + len(value), marker.slot))
        pos = m.end()
    out.append(template[pos:])
    text = "".join(out)
    return text, merge_adjacent_spans(text, spans)


def merge_adjacent_spans(text: str, spans: Sequence[Span]) -> list[Span]:
    """Merge consecutive spans of the same slot separated only by whitespace."""
    merged: list[Span] = []
    for span in sorted(spans, key=lambda s: s.start):
        if merged and merged[-1].slot == span.slot and not text[merged[-1].end:span.start].strip():
            merged[-1] = Span(merged[-1].start, span.end, span.slot)
        else:
            merged.append(span)
    return merged


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    """``[(token, start, end), ...]`` using the slot regexp tokenizer."""
    return [(text[s:e], s, e) for s, e in _TOKENIZER.span_tokenize(text)]


def slot_tokens(text: str) -> list[str]:
    """Tokens only (same tokenizer as the BIO data; used to tokenize slot values)."""
    return _TOKENIZER.tokenize(text)


def spans_to_bio(text: str, spans: Sequence[Span]) -> tuple[list[str], list[str]]:
    """Tokenize ``text`` and tag each token B-/I-/O by overlap with ``spans``."""
    tokens: list[str] = []
    tags: list[str] = []
    ordered = sorted(spans, key=lambda s: s.start)
    for tok, start, end in tokenize_with_spans(text):
        tag = OUTSIDE
        for span in ordered:
            if start < span.end and end > span.start:
                inside = bool(tags) and tags[-1] in (f"B-{span.slot}", f"I-{span.slot}") and start > span.start
                tag = f"{'I' if inside else 'B'}-{span.slot}"
                break
        tokens.append(tok)
        tags.append(tag)
    return tokens, tags


def bio_spans(tokens: Sequence[str], tags: Sequence[str]) -> list[tuple[str, int, int]]:
    """Decode ``(slot, first_token, last_token_exclusive)`` spans from BIO tags."""
    out: list[tuple[str, int, int]] = []
    i = 0
    while i < len(tags):
        tag = tags[i]
        if tag.startswith("B-") or tag.startswith("I-"):
            slot = tag[2:]
            j = i + 1
            while j < len(tags) and tags[j] == f"I-{slot}":
                j += 1
            out.append((slot, i, j))
            i = j
        else:
            i += 1
    return out


def make_bio_example(
    template: str,
    sample: Sampler,
    known_slots: Iterable[str] | None = None,
) -> dict[str, object]:
    """Fill ``template`` and return ``{"text", "tokens", "tags", "spans"}``."""
    text, spans = fill_template(template, sample, known_slots)
    tokens, tags = spans_to_bio(text, spans)
    return {
        "text": text,
        "tokens": tokens,
        "tags": tags,
        "spans": [[s.start, s.end, s.slot] for s in spans],
    }
