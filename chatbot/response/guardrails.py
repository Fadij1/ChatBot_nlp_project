"""Guardrails for generated responses: the generator may only phrase what is known.

Course topic: Chatbots / NLG evaluation — controlling a neural generator in a
task-oriented bot with rule-based fact checks, a text-similarity check
(bi-encoder cosine, Sentence Embedding topic) and a text-classification
consistency check. Spec §18.8 "GUARDRAILS (all must pass, else use the
retrieved response)".

:meth:`Guardrails.check` runs every check on a generated reply (the
``{{Placeholders}}`` are filled with the engine first) and returns all the
reasons it failed, so E6 can count each one:

1. ``unknown_placeholder`` / ``malformed_placeholder`` / ``fill_error`` —
   every ``{{Placeholder}}`` must be known to :mod:`engine`: a slot
   placeholder (``slot_data.PLACEHOLDER_TO_SLOT``), a company placeholder
   (``placeholder_values`` / ``generic_placeholder_fallbacks``) or one of the
   placeholders of the TRAIN targets (the engine's naming rule was checked on
   those, D-052). An invented placeholder, a stray brace or a fill failure
   is rejected.
2. ``unsupported_number`` — every number in the reply (digits, ``24/7``,
   ``9:00``, ``54,999``, ``2.5``, money, percentages, and spelled-out numbers
   followed by a unit: "three business days") must appear in
   ``company_info.json``, the KB text or the current slots. A number with a
   unit must appear WITH that unit (minute / hour / day / week / month / year
   / percent / money): the KB mentions most small numbers somewhere, so
   "refunds take 3 days" must not pass because "3" occurs in another
   sentence. List markers ("1." at the start of a line) are not facts.
3. ``off_topic`` — bi-encoder cosine(generated, retrieved response) >=
   ``gpu.generator.min_similarity_to_retrieved`` (both filled the same way);
   ``no_encoder`` / ``no_reference`` when it cannot be measured.
4. ``sentence_count`` / ``foreign_url`` / ``foreign_email`` — 1 to 8
   sentences (a whole bulleted / numbered list counts as one); URLs and e-mails only of the
   company's own domains (or the customer's own e-mail from the slots).
5. ``category_mismatch`` — the intent classifier run on the generated text
   must not predict, with confidence >= ``intent.switch_intent_confidence``
   (0.80, the "confident change of subject" of the NLU), an in-scope intent
   of a DIFFERENT category than the active intent (an out-of-scope or meta
   prediction is no evidence of a topic change); ``classify(text)`` returns
   an intent or ``(intent, confidence)`` (a bare intent counts as certain);
   ``no_classifier`` when none is attached.
Also ``empty``. Missing tools FAIL the check (fail closed): the generator is
optional, the retrieved response is always there.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

MIN_SENTENCES = 1
MAX_SENTENCES = 8
META_CATEGORY = "META"
NO_CATEGORY_INTENTS = frozenset({"out_of_scope", "greeting", "goodbye", "thanks", "affirm", "deny", "inform"})

PLACEHOLDER_RE = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
LIST_MARKER_RE = re.compile(r"^\s*\d+[.)](?=\s)", re.MULTILINE)
# 24/7, 9:00, 54,999, 2.5, 100234 — one token each; digits glued to letters (ORD-100234, SN-AB12) count too
NUMBER_RE = re.compile(r"\d+(?:[.,:/]\d+)*")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>\"')\]]+|\b(?:[a-z0-9-]+\.)+(?:com|net|org|io|co|eg|info|biz|"
                    r"example|me|us|uk|app|dev|ly|gov|edu)\b(?:/[^\s<>\"')\]]*)?", re.IGNORECASE)
_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}
_UNITS = (r"(?:business\s+|working\s+|calendar\s+)?(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
          r"percent|per\s*cent|dollars?|pounds?|euros?|egp|times)")
WORD_NUMBER_RE = re.compile(r"\b((?:" + "|".join(_WORD_NUMBERS) + r")(?:[- ](?:" + "|".join(_WORD_NUMBERS)
                            + r"))?)\s+" + _UNITS + r"\b", re.IGNORECASE)


@dataclass
class GuardResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    filled: str = ""
    similarity: float | None = None
    predicted_intent: str | None = None
    numbers: list[str] = field(default_factory=list)      # the unsupported ones

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "reasons": self.reasons, "similarity": self.similarity,
                "predicted_intent": self.predicted_intent, "numbers": self.numbers}


# --- facts ------------------------------------------------------------------------------------------

def normalize_number(token: str) -> str:
    """``"54,999"`` -> ``"54999"``, ``"09:00"`` -> ``"9:00"``, ``"5.0"`` -> ``"5"``, ``"007"`` -> ``"7"``; ``24/7`` kept."""
    t = token.strip()
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", t):
        t = t.replace(",", "")
    if re.fullmatch(r"\d+\.0+", t):
        t = t.split(".")[0]
    head, sep, rest = re.match(r"(\d+)(\D?)(.*)", t).groups()
    return (head.lstrip("0") or "0") + sep + rest


def _word_number(phrase: str) -> int:
    total = 0
    for w in re.split(r"[- ]", phrase.lower()):
        n = _WORD_NUMBERS.get(w, 0)
        total = total * n if n == 100 and total else total + n
    return total


_UNIT_CLASSES = (("minute", r"minutes?"), ("hour", r"hours?|hrs?"), ("day", r"days?"), ("week", r"weeks?"),
                 ("month", r"months?"), ("year", r"years?"), ("percent", r"%|percent|per\s*cent"),
                 ("money", r"egp|le|pounds?|dollars?|euros?|usd|\$|€|£"))
_UNIT_RE = re.compile(r"\s*(?:(?:business|working|calendar)\s+)?(" + "|".join(f"(?P<{n}>{p})" for n, p in _UNIT_CLASSES)
                      + r")(?![A-Za-z])", re.IGNORECASE)
_RANGE_RE = re.compile(r"\s*(?:[–—-]|to|or|and)\s*(\d+(?:[.,]\d+)*)", re.IGNORECASE)
_CURRENCY_BEFORE_RE = re.compile(r"(?:egp|le|usd|\$|€|£)\s*$", re.IGNORECASE)


def _unit_after(text: str, pos: int) -> tuple[str | None, int]:
    m = _UNIT_RE.match(text, pos)
    if not m:
        return None, pos
    return next(n for n, _ in _UNIT_CLASSES if m.group(n)), m.end()


def quantities_in(text: str, skip_list_markers: bool = True) -> set[tuple[str, str | None]]:
    """``(number, unit)`` pairs: unit is minute / hour / day / week / month / year / percent / money or None.

    "5–7 business days" gives ("5", "day") and ("7", "day"); "EGP 500" gives
    ("500", "money"); "three business days" gives ("3", "day"); "24/7" and
    bare numbers give ``(n, None)``. List markers ("1." at the start of a
    line) are skipped.
    """
    body = LIST_MARKER_RE.sub(lambda m: " " * len(m.group(0)), text) if skip_list_markers else text
    out: set[tuple[str, str | None]] = set()
    for m in NUMBER_RE.finditer(body):
        nums = [m.group(0)]
        end = m.end()
        r = _RANGE_RE.match(body, end)
        if r:
            unit_r, _ = _unit_after(body, r.end())
            if unit_r:                        # "5–7 days": the first number shares the unit
                nums.append(r.group(1))
                end = r.end()
        unit, _ = _unit_after(body, end)
        if unit is None and _CURRENCY_BEFORE_RE.search(body[max(0, m.start() - 5):m.start()]):
            unit = "money"
        out.update((normalize_number(n), unit) for n in nums)
    for m in WORD_NUMBER_RE.finditer(body):
        unit, _ = _unit_after(body, m.end(1))
        out.add((str(_word_number(m.group(1))), unit))
    return out


def numbers_in(text: str, skip_list_markers: bool = True) -> set[str]:
    """Normalized numbers of ``text`` (digits + spelled-out numbers before a unit)."""
    return {n for n, _ in quantities_in(text, skip_list_markers)}


def _all_quantities(texts: Iterable[str]) -> set[tuple[str, str | None]]:
    """Every quantity of the fact texts; each number is also allowed bare, and its parts
    (``"9:00"`` also allows 9) bare too."""
    out: set[tuple[str, str | None]] = set()
    for t in texts:
        for n, unit in quantities_in(str(t), skip_list_markers=False):
            out.add((n, unit))
            out.add((n, None))
            out.update((p, None) for p in re.split(r"[.,:/]", n) if p)
    return out


def _walk_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_strings(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from _walk_strings(v)
    elif obj is not None:
        yield str(obj)


_KEY_UNITS = ((re.compile(r"price|fee|amount|cost", re.I), "EGP"), (re.compile(r"_days?$|days$", re.I), "days"),
              (re.compile(r"_hours?$", re.I), "hours"), (re.compile(r"_months?$", re.I), "months"),
              (re.compile(r"_weeks?$", re.I), "weeks"), (re.compile(r"_years?$", re.I), "years"))


def fact_texts(obj: Any, key: str = "") -> Iterable[str]:
    """Strings of a JSON object for the number check; a bare JSON number gets the unit its key
    names (``"price": 2999`` -> "2999 EGP", ``"refund_window_days": 14`` -> "14 days")."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            yield from fact_texts(v, str(k))
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from fact_texts(v, key)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        unit = next((u for rx, u in _KEY_UNITS if rx.search(key)), "")
        yield f"{obj:g} {unit}".strip()
    elif obj is not None:
        yield str(obj)


def company_domains(company: Mapping[str, Any]) -> set[str]:
    """Domains of the company's URLs and e-mails (``www.`` stripped)."""
    out = set()
    for s in _walk_strings(company):
        for m in EMAIL_RE.finditer(s):
            out.add(m.group(0).split("@", 1)[1].lower())
        for m in URL_RE.finditer(s):
            host = url_host(m.group(0))
            if "@" not in host:
                out.add(host)
    return out


def url_host(url: str) -> str:
    """Host of a matched URL; trailing sentence punctuation ("https://www.novatech.example.") is not part of it."""
    return re.sub(r"^https?://", "", url.lower()).split("/")[0].rstrip(".,;:!?").removeprefix("www.")


def _host_allowed(host: str, domains: set[str]) -> bool:
    host = host.lower().rstrip(".,;:!?").removeprefix("www.")
    return any(host == d or host.endswith("." + d) for d in domains)


def count_sentences(text: str) -> int:
    """Sentences of a reply: prose lines are sentence-split, a whole bulleted / numbered list counts as ONE.

    The engine never cuts a list (D-052), and counting every list line made
    30 of 300 correct VALIDATION replies (intro + list) exceed 8 (D-061).
    """
    from chatbot.qa.kb_docs import split_sentences

    n = 0
    in_list = False
    for line in text.splitlines():
        if not line.strip():
            continue
        if LIST_MARKER_RE.match(line) or re.match(r"^\s*[-*•]\s", line):
            n += 0 if in_list else 1
            in_list = True
            continue
        in_list = False
        n += len(split_sentences(line.strip()))
    return n


def intent_categories(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    """Intent -> category (``intent_train.csv``; meta intents -> META)."""
    import pandas as pd

    from chatbot.config import get_path

    df = pd.read_csv(get_path("processed", cfg) / "intent_train.csv", usecols=["intent", "category"])
    out = dict(df.drop_duplicates("intent")[["intent", "category"]].itertuples(index=False, name=None))
    for meta in NO_CATEGORY_INTENTS:
        out.setdefault(meta, META_CATEGORY)
    return out


# --- the checks -------------------------------------------------------------------------------------

class Guardrails:
    """The 5 checks of spec §18.8 (see module docstring)."""

    def __init__(self, cfg: dict[str, Any] | None = None, engine: Any = None, encoder: Any = None,
                 classify: Callable[[str], str] | None = None, company: Mapping[str, Any] | None = None,
                 kb_texts: Sequence[str] | None = None, training_placeholders: Iterable[str] = (),
                 categories: Mapping[str, str] | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        if engine is None:
            from chatbot.response.engine import ResponseEngine

            engine = ResponseEngine(cfg, retriever=None)
        self.engine = engine
        self.company = company if company is not None else engine.company
        self.encoder = encoder
        self.classify = classify
        self.min_category_confidence = float(cfg.get("intent", {}).get("switch_intent_confidence", 0.8))
        self.min_similarity = float(cfg.get("gpu", {}).get("generator", {}).get("min_similarity_to_retrieved", 0.5))
        if kb_texts is None:
            kb_texts = self._load_kb_texts()
        from chatbot.nlu.slot_data import PLACEHOLDER_TO_SLOT

        self.known_placeholders = ({*PLACEHOLDER_TO_SLOT, *self.company.get("placeholder_values", {}),
                                    *self.company.get("generic_placeholder_fallbacks", {})} - {"_default"}) \
            | set(training_placeholders)
        self.fact_quantities = _all_quantities([*fact_texts(self.company), *kb_texts])
        self.domains = company_domains(self.company)
        self.company_emails = {m.group(0).lower() for s in _walk_strings(self.company) for m in EMAIL_RE.finditer(s)}
        self._categories = dict(categories) if categories is not None else None

    def _load_kb_texts(self) -> list[str]:
        try:
            from chatbot.config import get_path
            from chatbot.qa.kb_docs import load_kb

            return [d.text for d in load_kb(get_path("kb", self.cfg)).values()]
        except Exception as exc:  # noqa: BLE001 - fewer allowed numbers is the safe side
            logger.warning("KB text unavailable for the number check (%s)", exc)
            return []

    @property
    def categories(self) -> dict[str, str]:
        if self._categories is None:
            try:
                self._categories = intent_categories(self.cfg)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Intent categories unavailable (%s)", exc)
                self._categories = {}
        return self._categories

    # 1. placeholders
    def check_placeholders(self, text: str) -> list[str]:
        reasons = []
        if any(name not in self.known_placeholders for name in (m.group(1).strip() for m in PLACEHOLDER_RE.finditer(text))):
            reasons.append("unknown_placeholder")
        if re.search(r"[{}]", PLACEHOLDER_RE.sub("", text)):
            reasons.append("malformed_placeholder")
        return reasons

    # 2. numbers
    def unsupported_numbers(self, filled: str, slots: Mapping[str, Any] | None = None) -> list[str]:
        """Numbers of the reply without a matching fact: a number with a unit needs the same
        number AND unit in the facts ("14 days"), a bare number only the number."""
        allowed = self.fact_quantities | _all_quantities(str(v) for v in (slots or {}).values())
        bad = [(n, u) for n, u in quantities_in(filled) if (n, u) not in allowed]
        return sorted(f"{n} {u}" if u else n for n, u in bad)

    # 3. similarity
    def similarity(self, filled: str, retrieved_filled: str) -> float:
        from chatbot.qa.biencoder import readable_response

        emb = self.encoder.encode([readable_response(filled), readable_response(retrieved_filled)])
        return float(emb[0] @ emb[1])

    # 4. form
    def check_form(self, filled: str, slots: Mapping[str, Any] | None = None) -> list[str]:
        reasons = []
        n = count_sentences(filled)
        if not MIN_SENTENCES <= n <= MAX_SENTENCES:
            reasons.append("sentence_count")
        own = self.company_emails | {str(v).lower() for k, v in (slots or {}).items() if k == "email" and v}
        emails = {m.group(0).lower() for m in EMAIL_RE.finditer(filled)}
        if any(e not in own for e in emails):
            reasons.append("foreign_email")
        rest = EMAIL_RE.sub(" ", filled)
        for m in URL_RE.finditer(rest):
            if not _host_allowed(url_host(m.group(0)), self.domains):
                reasons.append("foreign_url")
                break
        return reasons

    # 5. intent category
    def category_of(self, intent: str | None) -> str | None:
        if not intent or intent in NO_CATEGORY_INTENTS:
            return None
        cat = self.categories.get(intent)
        return None if cat in (None, META_CATEGORY) else cat

    def check(self, generated: str, intent: str, retrieved: str | None = None,
              slots: Mapping[str, Any] | None = None) -> GuardResult:
        """All checks on one generated reply (raw, with placeholders); ``ok`` only if every check passes."""
        res = GuardResult(ok=False)
        text = (generated or "").strip()
        if not text:
            res.reasons.append("empty")
            return res
        res.reasons += self.check_placeholders(text)
        try:
            res.filled = self.engine.fill_placeholders(text, slots)
        except (AssertionError, Exception) as exc:  # noqa: BLE001 - a fill failure is a rejection
            logger.debug("Generated reply could not be filled: %s", exc)
            res.reasons.append("fill_error")
            res.filled = PLACEHOLDER_RE.sub(lambda m: m.group(1), text)
        res.numbers = self.unsupported_numbers(res.filled, slots)
        if res.numbers:
            res.reasons.append("unsupported_number")
        if self.encoder is None:
            res.reasons.append("no_encoder")
        elif not retrieved:
            res.reasons.append("no_reference")
        else:
            try:
                ref = self.engine.fill_placeholders(retrieved, slots)
            except AssertionError:
                ref = PLACEHOLDER_RE.sub(lambda m: m.group(1), retrieved)
            try:
                from chatbot.hw import with_cpu_fallback

                res.similarity = round(with_cpu_fallback(self.similarity, res.filled, ref), 4)
                if res.similarity < self.min_similarity:
                    res.reasons.append("off_topic")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Similarity check failed (%s)", exc)
                res.reasons.append("no_encoder")
        res.reasons += self.check_form(res.filled, slots)
        if self.classify is None:
            res.reasons.append("no_classifier")
        else:
            try:
                from chatbot.hw import with_cpu_fallback

                pred = with_cpu_fallback(self.classify, res.filled)
                label, conf = (pred[0], float(pred[1])) if isinstance(pred, (tuple, list)) else (pred, 1.0)
                res.predicted_intent = str(label)
                want, got = self.category_of(intent), self.category_of(res.predicted_intent)
                if want is not None and got is not None and got != want and conf >= self.min_category_confidence:
                    res.reasons.append("category_mismatch")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Category check failed (%s)", exc)
                res.reasons.append("no_classifier")
        res.ok = not res.reasons
        return res
