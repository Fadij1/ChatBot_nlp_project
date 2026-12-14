"""Bitext customer-support dataset: load, cache, check intents, placeholder inventory.

Course topic: Practical tools — Hugging Face ``datasets`` and pandas; Regular
Expressions — the placeholder inventory uses ``re.findall`` (spec §6.1, §6.2).

``load_bitext`` loads the dataset from the Hub and caches it to
``data/raw/bitext.csv``; offline, the cached CSV is used instead.
``check_intents`` compares the intents with ``intents_schema.json`` and
``placeholder_inventory`` counts every ``{{Placeholder}}`` separately in
instructions and responses.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import pandas as pd

from chatbot.config import resolve_path
from chatbot.nlu.slot_data import OTHER_SLOT, PLACEHOLDER_RE, PLACEHOLDER_TO_SLOT, placeholder_to_slot
from chatbot.utils.io import ensure_dir

logger = logging.getLogger(__name__)

BITEXT_COLUMNS = ["flags", "instruction", "category", "intent", "response"]


def load_bitext(cfg: dict[str, Any], refresh: bool = False) -> tuple[pd.DataFrame, str]:
    """Return ``(dataframe, source)`` where source is ``"hub"`` or ``"csv"``.

    With ``refresh=False`` an existing cached CSV is used without touching the
    network. Otherwise the Hub is tried first and the CSV is the fallback.
    """
    csv_path = resolve_path(cfg["dataset"]["local_csv_fallback"])
    if csv_path.exists() and not refresh:
        df = pd.read_csv(csv_path, keep_default_na=False)
        logger.info("Loaded Bitext from cache %s (%d rows)", csv_path, len(df))
        return _check_columns(df), "csv"
    try:
        from datasets import load_dataset

        ds = load_dataset(cfg["dataset"]["hf_name"], split="train")
        df = ds.to_pandas()
        ensure_dir(csv_path.parent)
        df.to_csv(csv_path, index=False)
        logger.info("Downloaded Bitext from the Hub (%d rows), cached to %s", len(df), csv_path)
        return _check_columns(df), "hub"
    except Exception as exc:
        if csv_path.exists():
            logger.warning("Hub download failed (%s); using cached CSV %s", exc, csv_path)
            return _check_columns(pd.read_csv(csv_path, keep_default_na=False)), "csv"
        raise RuntimeError(
            f"Cannot load {cfg['dataset']['hf_name']} from the Hub and no cached CSV at {csv_path}. "
            "Run scripts/download_resources.py --only dataset with network access."
        ) from exc


def _check_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in BITEXT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Bitext data is missing columns {missing}; got {list(df.columns)}")
    df = df[BITEXT_COLUMNS].copy()
    for col in BITEXT_COLUMNS:
        df[col] = df[col].fillna("").astype(str)
    return df


def intent_counts(df: pd.DataFrame) -> dict[str, int]:
    """Rows per intent, sorted by intent name."""
    return {k: int(v) for k, v in sorted(df["intent"].value_counts().items())}


def check_intents(df: pd.DataFrame, schema: dict[str, Any], expected_n: int) -> list[str]:
    """Assert the dataset has ``expected_n`` intents, all present in the schema.

    Returns the sorted intent list. A mismatch raises AssertionError with the
    difference, so a changed dataset is noticed (spec §6.1: adapt the schema
    and log it in DECISIONS.md).
    """
    intents = sorted(df["intent"].unique())
    schema_intents = set(schema["intents"])
    unknown = [i for i in intents if i not in schema_intents]
    assert len(intents) == expected_n, f"Expected {expected_n} Bitext intents, found {len(intents)}: {intents}"
    assert not unknown, f"Bitext intents missing from intents_schema.json: {unknown}"
    return intents


def placeholder_inventory(df: pd.DataFrame) -> dict[str, Any]:
    """Frequency tables of placeholders in instructions and in responses.

    Instruction placeholders are slot mentions and get their canonical slot;
    the ones that map to ``"other"`` are listed under ``unmapped_instruction``.
    """
    instr = Counter(m.strip() for text in df["instruction"] for m in PLACEHOLDER_RE.findall(text))
    resp = Counter(m.strip() for text in df["response"] for m in PLACEHOLDER_RE.findall(text))
    instr_rows = int(df["instruction"].map(lambda t: bool(PLACEHOLDER_RE.search(t))).sum())
    resp_rows = int(df["response"].map(lambda t: bool(PLACEHOLDER_RE.search(t))).sum())
    mapping = {name: placeholder_to_slot(name) for name in instr}
    return {
        "regex": PLACEHOLDER_RE.pattern,
        "instruction": {
            "rows_with_placeholders": instr_rows,
            "distinct": len(instr),
            "counts": dict(instr.most_common()),
            "slot_mapping": mapping,
            "unmapped_instruction": sorted(n for n, s in mapping.items() if s == OTHER_SLOT),
        },
        "response": {
            "rows_with_placeholders": resp_rows,
            "distinct": len(resp),
            "counts": dict(resp.most_common()),
            "slot_echoes": {n: PLACEHOLDER_TO_SLOT[n] for n in resp if n in PLACEHOLDER_TO_SLOT},
        },
    }


def format_counts(counts: dict[str, int], width: int = 28) -> str:
    """Two-column text table for the CLI."""
    return "\n".join(f"  {k:<{width}s} {v:>6d}" for k, v in counts.items())
