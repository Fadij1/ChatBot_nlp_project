"""Tests for the Bitext loader and checks (spec §6.1 / §6.2).

Course topic: Practical tools (pandas, Hugging Face ``datasets``) and regular
expressions (the placeholder inventory). A tiny CSV stands in for the dataset;
the Hub is never contacted (the download is replaced by a failing stub).
"""

from __future__ import annotations

import pandas as pd
import pytest

from chatbot.data_prep import bitext

ROWS = [
    {"flags": "B", "instruction": "cancel order {{Order Number}}", "category": "ORDER", "intent": "cancel_order",
     "response": "I cancelled {{Order Number}}. Call {{Customer Support Phone Number}}."},
    {"flags": "BL", "instruction": "where is my package", "category": "SHIPPING", "intent": "track_order",
     "response": "Track it on {{Website URL}}."},
    {"flags": "B", "instruction": "refund {{Money Amount}} to {{Mystery Thing}}", "category": "REFUND",
     "intent": "get_refund", "response": "Done."},
]


@pytest.fixture()
def csv_cfg(tmp_path) -> dict:
    path = tmp_path / "bitext.csv"
    pd.DataFrame(ROWS).assign(extra="dropped").to_csv(path, index=False)
    return {"dataset": {"local_csv_fallback": str(path), "hf_name": "no/such-dataset"}}


def test_load_from_cached_csv_keeps_only_the_bitext_columns(csv_cfg: dict) -> None:
    df, source = bitext.load_bitext(csv_cfg)
    assert source == "csv" and list(df.columns) == bitext.BITEXT_COLUMNS and len(df) == 3


def test_refresh_falls_back_to_the_csv_when_the_hub_fails(csv_cfg: dict, monkeypatch) -> None:
    import datasets

    def boom(*a, **k):
        raise ConnectionError("offline")

    monkeypatch.setattr(datasets, "load_dataset", boom)
    df, source = bitext.load_bitext(csv_cfg, refresh=True)
    assert source == "csv" and len(df) == 3


def test_no_hub_and_no_csv_raises(tmp_path, monkeypatch) -> None:
    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline")))
    cfg = {"dataset": {"local_csv_fallback": str(tmp_path / "missing.csv"), "hf_name": "no/such-dataset"}}
    with pytest.raises(RuntimeError, match="download_resources.py"):
        bitext.load_bitext(cfg)


def test_check_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        bitext._check_columns(pd.DataFrame({"instruction": ["x"]}))
    df = bitext._check_columns(pd.DataFrame(ROWS).assign(flags=[None, "B", "B"]))
    assert df["flags"].tolist() == ["", "B", "B"]                  # NaN -> empty string


def test_intent_counts_and_check_intents() -> None:
    df = pd.DataFrame(ROWS)
    assert bitext.intent_counts(df) == {"cancel_order": 1, "get_refund": 1, "track_order": 1}
    schema = {"intents": {"cancel_order": {}, "track_order": {}, "get_refund": {}, "greeting": {}}}
    assert bitext.check_intents(df, schema, 3) == ["cancel_order", "get_refund", "track_order"]
    with pytest.raises(AssertionError, match="Expected 4"):
        bitext.check_intents(df, schema, 4)
    with pytest.raises(AssertionError, match="missing from intents_schema"):
        bitext.check_intents(df, {"intents": {"cancel_order": {}, "track_order": {}}}, 3)


def test_placeholder_inventory() -> None:
    inv = bitext.placeholder_inventory(pd.DataFrame(ROWS))
    ins, resp = inv["instruction"], inv["response"]
    assert ins["rows_with_placeholders"] == 2 and ins["distinct"] == 3
    assert ins["slot_mapping"]["Order Number"] == "order_number"
    assert ins["unmapped_instruction"] == ["Mystery Thing"]
    assert resp["counts"]["Order Number"] == 1 and resp["rows_with_placeholders"] == 2
    assert resp["slot_echoes"] == {"Order Number": "order_number"}


def test_format_counts() -> None:
    assert bitext.format_counts({"a": 3, "bb": 12}, width=4).splitlines() == ["  a         3", "  bb       12"]
