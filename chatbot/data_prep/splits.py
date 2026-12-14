"""Intent splits, BIO slot data, noisy test set and leakage checks.

Course topic: NLP with ML — stratified train / validation / test splits
(sklearn ``train_test_split``); RNN slot filling — BIO data; Text
Pre-Processing — character-level noise for robustness testing (spec §6.4–6.6).

Leakage rules:
  * Splits are made over GROUPS, not rows. A group is one source utterance:
    a Bitext instruction (duplicates collapsed by normalized text), a META
    seed phrase or a TECH template. All variants and both BIO fillings of a
    group land in the same split.
  * The group split is stratified by intent (sklearn ``train_test_split``
    twice, ``random_state = seed``), as in spec §6.6.
  * The slot split follows the intent split, so the joint intent+slot model
    sees no test utterance during training.
  * :func:`assert_no_leakage` checks texts and groups are disjoint.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Callable, Iterable, Sequence

import pandas as pd
from sklearn.model_selection import train_test_split

from chatbot.data_prep.synthetic import SyntheticUtterance, normalize_key
from chatbot.nlu.slot_data import MARKER_RE, Marker, canonical_template, fill_template, make_bio_example
from chatbot.training.augment import is_noisable, noise_token

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
INTENT_COLUMNS = ["text", "intent", "category", "source", "template", "group"]

Sampler = Callable[[Marker], str]


def make_sampler(pools: dict[str, Any], rng: random.Random) -> Sampler:
    """Sampler that draws a value for a marker from its pool (``rng``-seeded)."""

    def sample(marker: Marker) -> str:
        pool = pools.get(marker.pool) or pools.get(marker.slot)
        if not isinstance(pool, list) or not pool:
            logger.debug("No value pool for %s; leaving placeholder name", marker)
            return marker.name
        return str(rng.choice(pool))

    return sample


# --- intent table ----------------------------------------------------------------------

def bitext_intent_rows(df: pd.DataFrame, sample: Sampler) -> pd.DataFrame:
    """One row per distinct Bitext instruction, placeholders filled with values.

    Instructions are de-duplicated by :func:`canonical_template`, which is also
    the group key of the split.
    """
    keys = df["instruction"].map(canonical_template)
    uniq = df.loc[~keys.duplicated()].copy()
    logger.info("Bitext: %d rows, %d distinct instructions", len(df), len(uniq))
    uniq["template"] = uniq["instruction"]
    uniq["text"] = [fill_template(t, sample)[0] for t in uniq["instruction"]]
    uniq["source"] = "bitext"
    uniq["group"] = "bitext::" + keys[uniq.index]
    return uniq[INTENT_COLUMNS].reset_index(drop=True)


def synthetic_intent_rows(utts: Sequence[SyntheticUtterance], sample: Sampler, known_slots: Iterable[str]) -> pd.DataFrame:
    known = list(known_slots)
    rows = [{
        "text": fill_template(u.template, sample, known)[0], "intent": u.intent, "category": u.category,
        "source": "synthetic", "template": u.template, "group": f"synthetic::{u.group}",
    } for u in utts]
    return pd.DataFrame(rows, columns=INTENT_COLUMNS)


def dedupe_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose normalized text already appeared (first one wins)."""
    keys = df["text"].map(normalize_key)
    dup = keys.duplicated()
    if dup.any():
        logger.info("Dropping %d duplicate texts after filling", int(dup.sum()))
    return df.loc[~dup].reset_index(drop=True)


# --- group split -----------------------------------------------------------------------

def _strata(labels: pd.Series, min_count: int) -> pd.Series | None:
    """Labels for stratification: classes smaller than ``min_count`` share one "rare" stratum.

    Returns None (no stratification) if even that stratum has a single member.
    """
    sizes = labels.map(labels.value_counts())
    strata = labels.where(sizes >= min_count, "__rare__")
    return None if strata.value_counts().min() < 2 else strata


def group_split(
    df: pd.DataFrame, ratios: dict[str, float], seed: int, group_col: str = "group", strat_col: str = "intent",
    min_groups_per_class: int = 10,
) -> dict[str, str]:
    """Assign each group to train/val/test, stratified by ``strat_col``.

    Classes with fewer than ``min_groups_per_class`` groups cannot be spread
    over three splits; they share one "rare" stratum instead.

    Returns ``{group: split}``.
    """
    groups = df.groupby(group_col, sort=True)[strat_col].first().reset_index()
    rest_ratio = ratios["val"] + ratios["test"]
    train_g, rest_g = train_test_split(
        groups, test_size=rest_ratio, stratify=_strata(groups[strat_col], min_groups_per_class), random_state=seed
    )
    val_g, test_g = train_test_split(
        rest_g, test_size=ratios["test"] / rest_ratio, stratify=_strata(rest_g[strat_col], 2), random_state=seed
    )
    assignment: dict[str, str] = {}
    for name, part in (("train", train_g), ("val", val_g), ("test", test_g)):
        assignment.update({g: name for g in part[group_col]})
    return assignment


def split_frame(df: pd.DataFrame, assignment: dict[str, str], group_col: str = "group") -> dict[str, pd.DataFrame]:
    split_of = df[group_col].map(assignment)
    if split_of.isna().any():
        raise ValueError("Some rows have no split assignment")
    return {s: df.loc[split_of == s].reset_index(drop=True) for s in SPLITS}


# --- BIO slot data ---------------------------------------------------------------------

def bio_records(
    template: str, intent: str, source: str, group: str, n_fillings: int, sample: Sampler,
    known_slots: Iterable[str] | None = None, max_tries: int = 10,
) -> list[dict[str, Any]]:
    """Up to ``n_fillings`` distinct BIO examples of one source utterance."""
    has_markers = bool(MARKER_RE.search(template))
    target = n_fillings if has_markers else 1
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    tries = 0
    while len(out) < target and tries < max_tries:
        tries += 1
        ex = make_bio_example(template, sample, known_slots)
        if ex["text"] in seen:
            continue
        seen.add(ex["text"])
        out.append({"id": f"{group}#{len(out)}", "src": group, "intent": intent, "source": source, **ex})
    return out


def build_bio_split(
    intent_split: pd.DataFrame, n_fillings: int, sample: Sampler, known_slots: Iterable[str],
) -> list[dict[str, Any]]:
    """BIO examples for one split: Bitext rows with placeholders + all TECH rows."""
    known = list(known_slots)
    records: list[dict[str, Any]] = []
    for row in intent_split.itertuples(index=False):
        is_bitext_slot = row.source == "bitext" and MARKER_RE.search(row.template)
        is_tech = row.source == "synthetic" and row.category == "TECH_SUPPORT"
        if is_bitext_slot or is_tech:
            records += bio_records(row.template, row.intent, row.source, row.group, n_fillings, sample, known)
    return records


def build_answer_only(
    pairs: Sequence[tuple[str, str]], sample: Sampler, known_slots: Iterable[str], limit: int | None = None,
) -> list[dict[str, Any]]:
    """Answer-only BIO examples (intent ``inform``), de-duplicated by text, at most ``limit``."""
    known = list(known_slots)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for template, group in pairs:
        if limit is not None and len(out) >= limit:
            break
        ex = make_bio_example(template, sample, known)
        key = normalize_key(ex["text"])
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": f"{group}#{len(out)}", "src": group, "intent": "inform", "source": "synthetic_answer", **ex})
    return out


def drop_cross_split_duplicates(slot_splits: dict[str, list[dict[str, Any]]]) -> int:
    """Remove val/test examples whose text already occurs in an earlier split.

    Different source utterances can still produce the same text (e.g. the
    answer-only template "shipping to {country}" and a Bitext instruction with
    the same words). Returns the number of dropped examples.
    """
    seen: set[str] = set()
    dropped = 0
    for split in SPLITS:
        rows = slot_splits[split]
        keep = [r for r in rows if normalize_key(r["text"]) not in seen]
        dropped += len(rows) - len(keep)
        slot_splits[split] = keep
        seen |= {normalize_key(r["text"]) for r in keep}
    if dropped:
        logger.info("Dropped %d slot examples whose text already occurs in an earlier split", dropped)
    return dropped


# --- noisy test set --------------------------------------------------------------------

def make_noisy(text: str, rng: random.Random, min_edits: int, max_edits: int, p_lower: float) -> str:
    """1–2 character edits on distinct words of length >= 4, then maybe lower-case."""
    parts = text.split(" ")
    eligible = [i for i, p in enumerate(parts) if p and is_noisable(p)]
    k = min(len(eligible), rng.randint(min_edits, max_edits))
    for i in rng.sample(eligible, k):
        parts[i] = noise_token(parts[i], rng)
    noisy = " ".join(parts)
    return noisy.lower() if rng.random() < p_lower else noisy


def build_noisy_test(test_df: pd.DataFrame, cfg: dict[str, Any], seed: int) -> pd.DataFrame:
    """Copy of the intent test split with seeded character noise (spec §6.5)."""
    dp = cfg["data_prep"]
    rng = random.Random(seed + int(dp["noisy_seed_offset"]))
    noisy = test_df.copy()
    noisy["clean_text"] = noisy["text"]
    noisy["text"] = [
        make_noisy(t, rng, dp["noisy_min_edits"], dp["noisy_max_edits"], dp["noisy_lowercase_prob"])
        for t in test_df["text"]
    ]
    return noisy


# --- leakage checks --------------------------------------------------------------------

def assert_disjoint(named_sets: dict[str, set[str]], what: str) -> None:
    """Raise AssertionError if any two of the sets share an element."""
    names = list(named_sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = named_sets[a] & named_sets[b]
            assert not common, f"Leakage: {len(common)} {what} in both {a} and {b}, e.g. {sorted(common)[:3]}"


def assert_no_leakage(intent_splits: dict[str, pd.DataFrame], slot_splits: dict[str, list[dict[str, Any]]]) -> None:
    """Texts and groups of the intent splits, and sources of the slot splits, are disjoint."""
    assert_disjoint({s: set(df["text"].map(normalize_key)) for s, df in intent_splits.items()}, "intent texts")
    assert_disjoint({s: set(df["group"]) for s, df in intent_splits.items()}, "intent groups")
    assert_disjoint({s: {r["src"] for r in rows} for s, rows in slot_splits.items()}, "slot source utterances")
    assert_disjoint({s: {normalize_key(r["text"]) for r in rows} for s, rows in slot_splits.items()}, "slot texts")
    for split, rows in slot_splits.items():
        other_groups = set().union(*(set(df["group"]) for s, df in intent_splits.items() if s != split))
        bad = {r["src"] for r in rows} & other_groups
        assert not bad, f"Leakage: slot {split} sources belong to another intent split, e.g. {sorted(bad)[:3]}"
