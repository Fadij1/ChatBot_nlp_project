"""Seeded generator for the synthetic intents and the answer-only slot examples.

Course topic: Text Pre-Processing — noisy text (prefixes, casing, typos) and
NLP with Deep Learning — data augmentation (spec §6.3, §6.4).

  * META intents (greeting, goodbye, thanks, affirm, deny, out_of_scope):
    hand-written seed phrases from ``templates_meta.json`` combined with
    optional prefixes / suffixes, casing changes and ~10% injected typos,
    de-duplicated, ~250 per intent.
  * TECH intents (technical_issue, warranty_claim): templates with ``{slot}``
    markers from ``templates_tech.json``, same variations, ~600 per intent.
    Markers are protected from casing and typo noise.
  * Answer-only examples (``templates_answers.json``): short replies to a bot
    question ("it's {order_number}"), used only for slot tagging.

Every generated utterance keeps a ``group`` key (intent + seed / template
index). Splits are made by group, so variants of one seed phrase never end up
in two splits.
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass
from typing import Any, Callable

from chatbot.nlu.slot_data import MARKER_RE
from chatbot.training.augment import force_one_typo

logger = logging.getLogger(__name__)

_NO_SPACE_BEFORE = tuple("!?.,")
_SENTINEL_RE = re.compile(r"\x00(\d+)\x00")
_WS_RE = re.compile(r"\s+")

META_CATEGORY = "META"
TECH_CATEGORY = "TECH_SUPPORT"


def normalize_key(text: str) -> str:
    """Key used for de-duplication and leakage checks (lower-case, single spaces)."""
    return _WS_RE.sub(" ", text.strip().lower())


@dataclass
class SyntheticUtterance:
    """One generated utterance (``template`` still has its ``{slot}`` markers)."""

    template: str
    intent: str
    category: str
    group: str


def join_affixes(prefix: str, core: str, suffix: str) -> str:
    """``prefix core suffix`` with punctuation suffixes attached ("hi" + "!" -> "hi!")."""
    text = f"{prefix} {core}".strip() if prefix else core
    if suffix:
        text = f"{text}{suffix}" if suffix.startswith(_NO_SPACE_BEFORE) else f"{text} {suffix}"
    return text


def protect_markers(template: str) -> tuple[str, list[str]]:
    """Swap ``{{X}}`` / ``{x}`` markers for letter-free sentinels so noise cannot touch them."""
    markers: list[str] = []

    def repl(m: re.Match[str]) -> str:
        markers.append(m.group(0))
        return f"\x00{len(markers) - 1}\x00"

    return MARKER_RE.sub(repl, template), markers


def restore_markers(text: str, markers: list[str]) -> str:
    return _SENTINEL_RE.sub(lambda m: markers[int(m.group(1))], text)


def apply_casing(text: str, rng: random.Random) -> str:
    """lower (30%), Title (5%), UPPER (3%) or unchanged."""
    r = rng.random()
    if r < 0.30:
        return text.lower()
    if r < 0.35:
        return " ".join(w[:1].upper() + w[1:].lower() for w in text.split(" "))
    if r < 0.38:
        return text.upper()
    return text


def vary(template: str, rng: random.Random, typo_rate: float) -> str:
    """Casing change + (with probability ``typo_rate``) one typo; markers untouched."""
    protected, markers = protect_markers(template)
    protected = apply_casing(protected, rng)
    if rng.random() < typo_rate:
        protected = force_one_typo(protected, rng)
    return restore_markers(protected, markers)


def _pick_affix(options: list[str], prob: float, rng: random.Random) -> str:
    return rng.choice(options) if options and rng.random() < prob else ""


def generate_intent_utterances(
    intent: str,
    spec: dict[str, Any],
    category: str,
    n_target: int,
    rng: random.Random,
    typo_rate: float,
    prefix_prob: float,
    suffix_prob: float,
    seen: set[str],
    render: Callable[[str], str] | None = None,
    max_tries_factor: int = 60,
) -> list[SyntheticUtterance]:
    """Generate up to ``n_target`` unique utterances for one intent.

    ``spec`` has ``seeds`` (or ``templates``), optional ``prefixes`` and
    ``suffixes``. ``render`` turns a template into the text used for
    de-duplication (e.g. a slot filling); by default the template itself.
    ``seen`` is shared across intents so no text appears under two labels.
    """
    cores: list[str] = list(spec.get("seeds") or spec.get("templates") or [])
    if not cores:
        raise ValueError(f"No seeds/templates for synthetic intent {intent!r}")
    prefixes, suffixes = list(spec.get("prefixes", [])), list(spec.get("suffixes", []))
    out: list[SyntheticUtterance] = []
    tries = 0
    # Every seed appears at least once (as written) before random variants.
    order = list(range(len(cores)))
    while len(out) < n_target and tries < n_target * max_tries_factor:
        idx = order[tries] if tries < len(order) else rng.randrange(len(cores))
        if tries < len(order):
            template = cores[idx]
        else:
            template = join_affixes(_pick_affix(prefixes, prefix_prob, rng), cores[idx],
                                    _pick_affix(suffixes, suffix_prob, rng))
            template = vary(template, rng, typo_rate)
        tries += 1
        key = normalize_key(render(template) if render else template)
        if key in seen:
            continue
        seen.add(key)
        out.append(SyntheticUtterance(template, intent, category, f"{intent}::{idx}"))
    if len(out) < n_target:
        logger.warning("Synthetic intent %s: only %d unique utterances (target %d)", intent, len(out), n_target)
    return out


def generate_meta(templates: dict[str, Any], cfg: dict[str, Any], rng: random.Random, seen: set[str]) -> list[SyntheticUtterance]:
    """META utterances for every intent in ``templates_meta.json``."""
    dp = cfg["data_prep"]
    out: list[SyntheticUtterance] = []
    for intent, spec in templates["intents"].items():
        out += generate_intent_utterances(
            intent, spec, META_CATEGORY, dp["meta_per_intent"], rng, dp["meta_typo_rate"],
            dp["meta_prefix_prob"], dp["meta_suffix_prob"], seen,
        )
    return out


def generate_tech(templates: dict[str, Any], cfg: dict[str, Any], rng: random.Random, seen: set[str]) -> list[SyntheticUtterance]:
    """TECH_SUPPORT utterances, de-duplicated on the template variant (before filling).

    Uniqueness therefore comes from wording (affixes, casing, typos), not
    from a different product name in the same sentence.
    """
    dp = cfg["data_prep"]
    out: list[SyntheticUtterance] = []
    for intent, spec in templates["intents"].items():
        out += generate_intent_utterances(
            intent, spec, TECH_CATEGORY, dp["tech_per_intent"], rng, dp["meta_typo_rate"],
            dp["meta_prefix_prob"], dp["meta_suffix_prob"], seen,
        )
    return out


def answer_only_templates(templates: dict[str, Any], n: int, rng: random.Random) -> list[tuple[str, str]]:
    """``n`` (template, group) pairs; slots are drawn by their ``weight``."""
    slots = list(templates["slots"].items())
    weights = [float(spec.get("weight", 1.0)) for _, spec in slots]
    out: list[tuple[str, str]] = []
    for _ in range(n):
        slot, spec = rng.choices(slots, weights)[0]
        idx = rng.randrange(len(spec["templates"]))
        out.append((spec["templates"][idx], f"answer::{slot}::{idx}"))
    return out
