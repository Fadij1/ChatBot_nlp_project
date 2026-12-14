"""Tests for chatbot.utils (io, seed, logging_setup).

Course topic: Regular Expressions (PII masking) and Practical tools.
"""

from __future__ import annotations

import logging

import pytest

from chatbot.utils.io import (
    append_jsonl,
    atomic_write_text,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from chatbot.utils.logging_setup import PIIMaskingFilter, mask_pii, setup_logging
from chatbot.utils.seed import make_rng


# --- io ---------------------------------------------------------------------

def test_write_and_read_json_roundtrip(tmp_path) -> None:
    path = tmp_path / "sub" / "state.json"
    obj = {"name": "Nour Adel", "slots": {"order_number": "ORD-100234"}, "pi": 3.14}
    write_json(path, obj)
    assert read_json(path) == obj
    assert not list(path.parent.glob("*.tmp"))  # temp file cleaned up


def test_atomic_write_replaces_existing(tmp_path) -> None:
    path = tmp_path / "f.txt"
    atomic_write_text(path, "old")
    atomic_write_text(path, "new")
    assert path.read_text(encoding="utf-8") == "new"


def test_jsonl_roundtrip_and_append(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [{"a": 1}, {"a": 2}])
    append_jsonl(path, {"a": 3})
    assert [r["a"] for r in read_jsonl(path)] == [1, 2, 3]


def test_read_jsonl_tolerates_partial_last_line(tmp_path) -> None:
    path = tmp_path / "messages.jsonl"
    path.write_text('{"sender": "user", "text": "hi"}\n\n{"sender": "age', encoding="utf-8")
    assert read_jsonl(path) == [{"sender": "user", "text": "hi"}]


def test_read_jsonl_missing_file_is_empty(tmp_path) -> None:
    assert read_jsonl(tmp_path / "missing.jsonl") == []


# --- seed -------------------------------------------------------------------

def test_make_rng_streams_are_independent_and_reproducible() -> None:
    a, b = make_rng(42), make_rng(42)
    assert [a.random() for _ in range(3)] == [b.random() for _ in range(3)]
    assert make_rng(1).random() != make_rng(2).random()


# --- PII masking --------------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("sara.ali@gmail.com", "s***@gmail.com"),
        ("mail me at john+test@novatech-mail.com now", "mail me at j***@novatech-mail.com now"),
        ("+201012345678", "+2010*****678"),
        ("call 01012345678 please", "call 0101****678 please"),
        ("+44 7700 900123", "+4477*****123"),
        ("(555) 123-4567", "5551***567"),
    ],
)
def test_mask_pii_masks(text: str, expected: str) -> None:
    assert mask_pii(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "order ORD-100234 shipped",
        "invoice INV-2026-00123",
        "ticket T-20261214-0042",
        "updated 2026-12-14",
        "order 100234",
        "total EGP 18,999",
        "confidence 0.93 -> 0.95",
        "SN-AB12CD34EF",
    ],
)
def test_mask_pii_leaves_non_pii_alone(text: str) -> None:
    assert mask_pii(text) == text


def test_pii_filter_masks_formatted_args() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "user %s phone %s",
                               ("sara.ali@gmail.com", "+201012345678"), None)
    PIIMaskingFilter().filter(record)
    assert record.getMessage() == "user s***@gmail.com phone +2010*****678"


def test_setup_logging_writes_masked_file(tmp_path) -> None:
    log_file = setup_logging(log_dir=tmp_path)
    try:
        logging.getLogger("chatbot.test").info("customer email %s", "sara.ali@gmail.com")
        for handler in logging.getLogger().handlers:
            handler.flush()
        content = log_file.read_text(encoding="utf-8")
        assert "s***@gmail.com" in content
        assert "sara.ali@gmail.com" not in content
        # idempotent: a second call does not stack handlers
        n = len(logging.getLogger().handlers)
        setup_logging(log_dir=tmp_path)
        assert len(logging.getLogger().handlers) == n
    finally:
        root = logging.getLogger()
        for handler in list(root.handlers):
            if getattr(handler, "_nova_handler", False):
                root.removeHandler(handler)
                handler.close()
