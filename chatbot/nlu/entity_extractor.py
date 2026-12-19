"""Merge every entity source into one validated slot dictionary.

Course topic: Information extraction — combining high-precision rules
(regular expressions, dictionaries), a statistical sequence tagger (HMM /
BiLSTM, or BERT / the joint model on the GPU profile), and NER, with
confidence-based conflict resolution and validation. Spec §7.6 ``entity_extractor.py``.

Sources, in priority order (spec):

1. ``regex``      :func:`chatbot.nlu.regex_entities.extract_regex_entities` (0.99)
2. ``expected``   the slot the bot just asked for: its dedicated extractor on the
                  whole message (bare 6-digit order numbers, short name / city
                  replies, enum keywords, amounts without a currency, and for
                  free-text slots the cleaned message itself if it has >= 2
                  content tokens and is not an affirm / deny / meta utterance) (0.95)
3. ``tagger``     the production slot tagger, confidence = mean token probability:
                  ``slots.production_tagger`` (BiLSTM) on the CPU profile; on the
                  GPU profile the BERT tagger or the joint model's slot head
                  (``slots.gpu_production_tagger``, ``auto`` = better val
                  entity-F1), falling back to the CPU tagger (spec §18.6)
4. ``ner``        spaCy / NLTK NER + customer-name heuristics
5. ``dictionary`` account types, cities, countries (and account fields when
                  the intent uses them) (0.6)

Every candidate goes through :func:`chatbot.dialogue.validators.validate`;
invalid values are dropped. Invalid values of the expected slot or from the
rule-based sources are reported (``invalid_entities``) so the dialogue manager
can say e.g. "That email doesn't look valid"; a tagger's or NER's rejected
guess is not worth a complaint. For each slot the candidate with the highest
confidence wins (ties -> earlier priority), and a winner may not overlap the
span of another slot's winner.

Learned sources are capped below the rules (``slots.extractor``:
tagger <= 0.90, NER <= 0.85), because a tagger's softmax is often ~1.0 and
would otherwise outrank the regex, which the spec ranks first.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from chatbot.dialogue import validators as V
from chatbot.nlu.regex_entities import Entity, extract_regex_entities

logger = logging.getLogger(__name__)

PRIORITY: dict[str, int] = {"regex": 0, "expected": 1, "tagger": 2, "ner": 3, "heuristic": 3, "dictionary": 4}
EXPECTED_CONFIDENCE = 0.95
DICTIONARY_CONFIDENCE = 0.6
DEFAULT_CEILINGS: dict[str, float] = {"tagger": 0.90, "ner": 0.85, "heuristic": 0.90}
RULE_SOURCES = frozenset({"regex", "expected"})
_TOKEN_SHAPES: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\S*@\S*"),
    "phone": re.compile(r"\+?[\d()][\d\s()-]{4,}\d"),
    "order_number": re.compile(r"#?\s?\b(?:ord-?)?\d{3,}\b", re.IGNORECASE),
    "invoice_number": re.compile(r"\binv\S*", re.IGNORECASE),
    "serial_number": re.compile(r"\bsn\S*", re.IGNORECASE),
}
INFORMATIONAL_SLOTS = frozenset({"date"})
META_INTENTS = frozenset({"greeting", "goodbye", "thanks", "affirm", "deny", "out_of_scope"})
SHORT_REPLY_TOKENS = 5
AFFIRM_DENY_RE = re.compile(r"^\W*(?:yes|yeah|yep|sure|ok(?:ay)?|no|nope|nah|not really|correct|right|exactly|"
                            r"that's right|thanks?|thank you|hi|hello|bye)\W*$", re.IGNORECASE)


@dataclass
class InvalidEntity:
    """A candidate that failed validation (reported to the dialogue manager)."""

    slot: str
    value: str
    source: str
    error: str


@dataclass
class ExtractionResult:
    entities: dict[str, Entity]
    invalid_entities: list[InvalidEntity] = field(default_factory=list)
    candidates: list[Entity] = field(default_factory=list)


def _source_rank(source: str) -> int:
    return PRIORITY.get(source.split(":")[0], len(PRIORITY))


def _intent_slots(intent: str | None) -> set[str]:
    if not intent:
        return set()
    try:
        from chatbot.config import load_intents_schema

        spec = load_intents_schema().get("intents", {}).get(intent, {})
        return set(spec.get("required_slots", [])) | set(spec.get("optional_slots", []))
    except Exception:  # noqa: BLE001 - schema is optional here
        return set()


def _word_matches(text: str, table: dict[str, str], slot: str) -> list[Entity]:
    out: list[Entity] = []
    low = text.lower()
    for key in sorted(table, key=len, reverse=True):
        for m in re.finditer(rf"(?<![\w-]){re.escape(key)}(?![\w-])", low):
            out.append(Entity(slot, text[m.start():m.end()], table[key], m.start(), m.end(), "dictionary",
                              DICTIONARY_CONFIDENCE))
    return out


class EntityExtractor:
    """Runs all extractors and resolves conflicts (see module docstring)."""

    def __init__(self, cfg: dict[str, Any] | None = None, tagger: Any = "auto", use_ner: bool = True) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self._tagger = tagger
        self.use_ner = use_ner
        self.ceilings = {**DEFAULT_CEILINGS, **cfg.get("slots", {}).get("extractor", {}).get("max_confidence", {})}

    @property
    def tagger(self) -> Any:
        """The production slot tagger (loaded once), or None when none can be loaded (rule R6).

        On the GPU profile a GPU tagger that fails to load falls back to the
        CPU profile's ``slots.production_tagger``.
        """
        if self._tagger == "auto":
            from chatbot.nlu.slot_base import TAGGER_ALIASES, load_slot_tagger, production_tagger_name

            cpu_name = self.cfg.get("slots", {}).get("production_tagger", "bilstm")
            cpu_name = TAGGER_ALIASES.get(cpu_name, cpu_name)
            self._tagger = None
            for name in dict.fromkeys([production_tagger_name(self.cfg), cpu_name]):
                try:
                    self._tagger = load_slot_tagger(name, cfg=self.cfg)
                    break
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Slot tagger %s unavailable (%s)", name, exc)
            if self._tagger is None:
                logger.warning("No slot tagger: regex / NER / dictionaries only")
            else:
                logger.info("Slot tagger: %s", self._tagger.name)
        return self._tagger

    # --- sources -------------------------------------------------------------------
    def _expected(self, text: str, expected_slot: str, intent: str | None) -> list[Entity]:
        """The dedicated extractor of the slot the bot just asked for."""
        tokens = re.findall(r"\S+", text)
        whole = " ".join(tokens)
        out: list[Entity] = []

        def add(value: str, start: int | None = None, end: int | None = None) -> None:
            out.append(Entity(expected_slot, value, value, start, end, "expected", EXPECTED_CONFIDENCE))

        if expected_slot in _TOKEN_SHAPES:
            # values the regexes reject (sara@gmail, 12345) still become candidates, so the
            # validator can report why they are wrong
            for m in _TOKEN_SHAPES[expected_slot].finditer(text):
                value = m.group(0).strip(" .,;:")
                if value:
                    add(value, m.start(), m.start() + len(value))
        elif expected_slot in V.FREE_TEXT_SLOTS or expected_slot == "new_address":
            if intent in META_INTENTS or AFFIRM_DENY_RE.match(whole):
                return []
            add(whole)
        elif expected_slot in ("city", "country", "refund_amount", "device_model") and len(tokens) <= SHORT_REPLY_TOKENS:
            add(whole.strip(".!?"))
        elif expected_slot == "account_type":
            out.extend(Entity(e.slot, e.value, e.normalized, e.start, e.end, "expected", EXPECTED_CONFIDENCE)
                       for e in _word_matches(text, V.ACCOUNT_TYPES, "account_type"))
        elif expected_slot == "account_field":
            out.extend(Entity(e.slot, e.value, e.normalized, e.start, e.end, "expected", EXPECTED_CONFIDENCE)
                       for e in _word_matches(text, V.ACCOUNT_FIELDS, "account_field"))
        elif expected_slot == "customer_name":
            from chatbot.nlu.ner import name_heuristics

            out.extend(Entity(e.slot, e.value, e.normalized, e.start, e.end, "expected", EXPECTED_CONFIDENCE)
                       for e in name_heuristics(text, expected_slot))
        return out

    def _dictionary(self, text: str, intent: str | None, expected_slot: str | None) -> list[Entity]:
        out = _word_matches(text, V.ACCOUNT_TYPES, "account_type") if re.search(r"\baccount|plan|subscription\b", text, re.I) else []
        out += _word_matches(text, {k: v for k, v in V.known_cities().items() if len(k) > 2}, "city")
        out += _word_matches(text, {k: v for k, v in V.known_countries().items() if len(k) > 2 or k in ("uk", "uae", "usa")},
                             "country")
        if "account_field" in _intent_slots(intent) or expected_slot == "account_field":
            out += _word_matches(text, V.ACCOUNT_FIELDS, "account_field")
        return out

    def candidates(self, text: str, expected_slot: str | None = None, intent: str | None = None) -> list[Entity]:
        """Every raw candidate from every source (not yet validated)."""
        cands = list(extract_regex_entities(text, expected_slot))
        if expected_slot:
            cands += self._expected(text, expected_slot, intent)
        tagger = self.tagger
        if tagger is not None:
            try:
                from chatbot.hw import with_cpu_fallback

                cands += with_cpu_fallback(tagger.tag_text, text)
            except Exception as exc:  # noqa: BLE001 - a broken tagger must not break the turn (R6)
                logger.warning("Slot tagger failed (%s); skipped for this message", exc)
        if self.use_ner:
            try:
                from chatbot.nlu.ner import extract_ner

                cands += extract_ner(text, expected_slot)
            except Exception as exc:  # noqa: BLE001
                logger.warning("NER failed (%s); skipped for this message", exc)
        cands += self._dictionary(text, intent, expected_slot)
        return cands

    # --- merge -----------------------------------------------------------------------
    def extract_full(self, raw_text: str, pre: Any = None, expected_slot: str | None = None,
                     intent: str | None = None) -> ExtractionResult:
        from chatbot.preprocessing.regex_cleaner import clean

        text = getattr(pre, "cleaned", None) or clean(raw_text or "")
        cands = self.candidates(text, expected_slot, intent)
        valid: list[Entity] = []
        invalid: list[InvalidEntity] = []
        for c in cands:
            ceiling = self.ceilings.get(c.source.split(":")[0])
            if ceiling is not None:
                c.confidence = min(c.confidence, float(ceiling))
            if c.slot in INFORMATIONAL_SLOTS:
                valid.append(c)
                continue
            ok, norm, err = V.validate(c.slot, c.normalized if c.source == "regex" else c.value)
            if ok and c.slot == "customer_name" and c.source.split(":")[0] in ("tagger", "ner") \
                    and (c.value.islower() or (c.value.isupper() and len(c.value) >= 3)):
                from chatbot.nlu.ner import first_names

                # learned sources tag unknown lower-case words ("canxeling") and shouted words
                # ("RIDICULOUS") as names: such a name must start with a known first name
                ok = c.value.split()[0].lower() in first_names()
                err = V.ERRORS["customer_name"]
            if ok:
                c.normalized = norm
                valid.append(c)
            elif c.slot == expected_slot or c.source in RULE_SOURCES:
                invalid.append(InvalidEntity(c.slot, c.value, c.source, err or "invalid value"))

        chosen: dict[str, Entity] = {}
        for c in sorted(valid, key=lambda e: (-e.confidence, _source_rank(e.source))):
            if c.slot in chosen:
                continue
            if any(c.overlaps(o) and o.slot != c.slot for o in chosen.values()):
                continue
            chosen[c.slot] = c
        reported = [i for i in invalid if i.slot not in chosen]
        seen: set[str] = set()
        unique_invalid = [i for i in reported if not (i.slot in seen or seen.add(i.slot))]   # type: ignore[func-returns-value]
        return ExtractionResult(chosen, unique_invalid, cands)

    def extract(self, raw_text: str, pre: Any = None, expected_slot: str | None = None,
                intent: str | None = None) -> dict[str, Entity]:
        """``slot -> Entity`` (validated, normalized)."""
        return self.extract_full(raw_text, pre, expected_slot, intent).entities
