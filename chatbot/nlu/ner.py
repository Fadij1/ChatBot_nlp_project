"""Named-entity recognition for slots: spaCy, NLTK ``ne_chunk`` fallback, name heuristics.

Course topic: Named Entity Recognition (spaCy as a practical tool; NLTK's
``ne_chunk`` over POS tags as the classical chunker) and Regular Expressions
for the customer-name patterns. Spec §7.6 ``ner.py``.

:func:`extract_ner` maps NER labels to slots:

* ``PERSON`` -> ``customer_name``
* ``GPE`` / ``LOC`` -> ``country`` if the name is a known country, else ``city``;
  ``FAC`` -> ``new_address`` (a part of an address, low confidence)
* ``MONEY`` -> ``refund_amount`` (only if the validators can parse it)
* ``PRODUCT`` / ``ORG`` -> ``device_model`` only if it fuzzy-matches the
  product dictionary
* ``DATE`` -> ``date`` (informational)

spaCy ``en_core_web_sm`` is loaded lazily once; without it, NLTK's
``ne_chunk(pos_tag(tokens))`` gives PERSON / GPE / ORGANIZATION.

:func:`name_heuristics` adds ``customer_name`` from "my name is X", "I am X",
"I'm X", "this is X", "call me X", and — when the bot just asked for the name
(``expected_slot == "customer_name"``) and the reply has at most 4 tokens —
from the reply's alphabetic non-stop-word tokens.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any

from chatbot.dialogue import validators as V
from chatbot.nlu.regex_entities import Entity

logger = logging.getLogger(__name__)

NER_CONFIDENCE = 0.7
HEURISTIC_CONFIDENCE = 0.9
EXPECTED_NAME_CONFIDENCE = 0.85
MAX_NAME_REPLY_TOKENS = 4

NAME_PATTERN_RE = re.compile(
    r"\b(?:my name is|my name's|name is|i am|i'm|im|this is|call me|it's|it is)\s+"
    r"(?P<name>[^\W\d_]+(?:[ '\-][^\W\d_]+){0,3})", re.IGNORECASE)
# words that follow "i am" / "i'm" without being a name ("i am having a problem")
NOT_NAME_WORDS = frozenset("""a an the not so very really still having trying looking writing calling contacting
unable able going getting waiting interested sorry happy sad angry upset frustrated disappointed annoyed fine good ok
okay here there back new from in on at with about done sure glad afraid confused worried tired just also never always
your you customer client asking wondering hoping planning""".split())


@lru_cache(maxsize=1)
def _stop_words() -> frozenset[str]:
    """NLTK's full English stop-word list (keep-words included: "i", "my" are never names)."""
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except LookupError:
        from chatbot.preprocessing.normalizer import STOPWORDS

        return frozenset(STOPWORDS) | {"i", "me", "my", "what", "how", "why", "who", "which", "when", "where"}


@lru_cache(maxsize=1)
def first_names() -> frozenset[str]:
    """Lower-case first names: NLTK ``names`` corpus + the first tokens of the ``customer_name`` pool."""
    names: set[str] = set()
    try:
        from nltk.corpus import names as nltk_names

        names.update(n.lower() for n in nltk_names.words())
    except LookupError:
        logger.warning("NLTK names corpus missing; lower-case name replies need the slot_values pool")
    names.update(str(n).split()[0].lower() for n in V._slot_values().get("customer_name", []) if str(n).split())
    return frozenset(names)


def _name_like(words: list[str]) -> bool:
    """A short reply looks like a name: title-cased words, or lower-case words starting with a known first name.

    ALL-CAPS words count as lower-case ones: shouting ("This is RIDICULOUS") is not a capitalised name,
    so they need a known first name too ("SARA ALI" still works).
    """
    shouting = any(len(w) >= 3 and w.isupper() for w in words)
    if not shouting and any(w[:1].isupper() for w in words):
        return all(w[:1].isupper() for w in words)
    return words[0].lower() in first_names()


@lru_cache(maxsize=1)
def _spacy() -> Any:
    """``en_core_web_sm`` or None (logged once)."""
    try:
        import spacy

        return spacy.load("en_core_web_sm", disable=["lemmatizer"])
    except Exception as exc:  # noqa: BLE001 - optional model (R6)
        logger.warning("spaCy en_core_web_sm unavailable (%s); NLTK ne_chunk fallback", exc)
        return None


def _map_label(label: str, text: str) -> tuple[str, str | None, float] | None:
    """``(slot, normalized, confidence)`` for one NER mention, or None to drop it."""
    label = label.upper()
    low = text.lower()
    if label in ("PERSON", "ORG", "ORGANIZATION") and (low in V.known_cities() or low in V.known_countries()):
        label = "GPE"                       # small NER models often tag "Giza" or "Tanta" as a person
    if label == "PERSON":
        norm = V.normalize_name(text)
        return ("customer_name", norm, NER_CONFIDENCE) if norm else None
    if label in ("GPE", "LOC", "LOCATION"):
        if low in V.known_countries():
            return "country", V.known_countries()[low], NER_CONFIDENCE
        return "city", V.known_cities().get(low, text), NER_CONFIDENCE
    if label in ("FAC", "FACILITY"):
        return "new_address", text, 0.5
    if label == "MONEY":
        norm = V.normalize_money(text)
        return ("refund_amount", norm, NER_CONFIDENCE) if norm else None
    if label in ("PRODUCT", "ORG", "ORGANIZATION"):
        hit = V.fuzzy_product(text)
        return ("device_model", hit[0], NER_CONFIDENCE) if hit else None
    if label == "DATE":
        # a bare number ("12345") is not a date: small NER models often tag it DATE
        return ("date", text, NER_CONFIDENCE) if re.search(r"[A-Za-z/]", text) else None
    return None


def _spacy_mentions(text: str) -> list[tuple[str, int, int]] | None:
    nlp = _spacy()
    if nlp is None:
        return None
    return [(ent.label_, ent.start_char, ent.end_char) for ent in nlp(text).ents]


def _nltk_mentions(text: str) -> list[tuple[str, int, int]]:
    """PERSON / GPE / ORGANIZATION chunks of ``nltk.ne_chunk`` with character offsets."""
    import nltk

    try:
        spans = list(nltk.tokenize.TreebankWordTokenizer().span_tokenize(text))
        tokens = [text[s:e] for s, e in spans]
        tree = nltk.ne_chunk(nltk.pos_tag(tokens))
    except LookupError as exc:
        logger.warning("NLTK NER resources missing (%s); no NER", exc)
        return []
    out: list[tuple[str, int, int]] = []
    i = 0
    for node in tree:
        if hasattr(node, "label"):
            n = len(node.leaves())
            out.append((node.label(), spans[i][0], spans[i + n - 1][1]))
            i += n
        else:
            i += 1
    return out


def name_heuristics(text: str, expected_slot: str | None = None) -> list[Entity]:
    """``customer_name`` from self-introduction patterns or a short reply to the name question."""
    stops = _stop_words()
    out: list[Entity] = []
    for m in NAME_PATTERN_RE.finditer(text):
        words = m.group("name").split()
        keep: list[str] = []
        for w in words:
            if w.lower() in NOT_NAME_WORDS or w.lower() in stops:
                break
            keep.append(w)
        if keep and keep[0][:1].isupper():          # "Hana Wahba please" -> the capitalized run only
            keep = [w for i, w in enumerate(keep) if all(x[:1].isupper() for x in keep[: i + 1])]
        if not keep or not _name_like(keep):
            continue
        start = m.start("name")
        end = start + len(" ".join(keep)) if text[start:].startswith(" ".join(keep)) else m.end("name")
        norm = V.normalize_name(text[start:end])
        if norm:
            out.append(Entity("customer_name", text[start:end], norm, start, end, "heuristic", HEURISTIC_CONFIDENCE))
    if not out and expected_slot == "customer_name":
        tokens = list(re.finditer(r"\S+", text))
        if 0 < len(tokens) <= MAX_NAME_REPLY_TOKENS:
            words = [t for t in tokens if t.group(0).strip(".,!").isalpha()
                     and t.group(0).strip(".,!").lower() not in stops
                     and t.group(0).strip(".,!").lower() not in NOT_NAME_WORDS]
            if words and _name_like([t.group(0).strip(".,!") for t in words]):
                start, end = words[0].start(), words[-1].end()
                value = text[start:end].strip(".,!")
                norm = V.normalize_name(value)
                if norm:
                    out.append(Entity("customer_name", value, norm, start, start + len(value), "heuristic",
                                      EXPECTED_NAME_CONFIDENCE))
    return out


def extract_ner(text: str, expected_slot: str | None = None, use_spacy: bool = True) -> list[Entity]:
    """NER mentions mapped to slots (spaCy, else NLTK) + customer-name heuristics."""
    mentions = _spacy_mentions(text) if use_spacy else None
    source = "ner:spacy"
    if mentions is None:
        mentions, source = _nltk_mentions(text), "ner:nltk"
    out: list[Entity] = []
    for label, start, end in mentions:
        mapped = _map_label(label, text[start:end])
        if mapped and mapped[1]:
            slot, norm, conf = mapped
            out.append(Entity(slot, text[start:end], norm, start, end, source, conf))
    out.extend(name_heuristics(text, expected_slot))
    return sorted(out, key=lambda e: (e.start or 0, e.end or 0))
