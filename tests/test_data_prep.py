"""Unit tests for chatbot/data_prep (synthetic generator, splits, noise, fixtures, checks)."""

from __future__ import annotations

import random
from datetime import date

import pandas as pd
import pytest

from chatbot.config import load_company_info, load_config
from chatbot.data_prep import checks, splits, synthetic
from chatbot.data_prep.mock_backend import PINNED_ORDERS, build_mock_backend
from chatbot.data_prep.slot_values import build_slot_values
from chatbot.qa.kb_docs import parse_kb_text

CFG = load_config()


# --- synthetic generator -----------------------------------------------------------

def test_join_affixes_punctuation() -> None:
    assert synthetic.join_affixes("", "hi", "!") == "hi!"
    assert synthetic.join_affixes("well,", "bye", "nova") == "well, bye nova"
    assert synthetic.join_affixes("ok", "thanks", ":)") == "ok thanks :)"


def test_vary_never_touches_markers() -> None:
    rng = random.Random(0)
    template = "my {device_model} keeps restarting since {{Order Number}}"
    for _ in range(300):
        out = synthetic.vary(template, rng, typo_rate=1.0)
        assert "{device_model}" in out and "{{Order Number}}" in out


def test_generate_intent_utterances_unique_and_grouped() -> None:
    spec = {"seeds": ["hello", "hi there", "good morning"], "prefixes": ["um", "well,"], "suffixes": ["!", "nova"]}
    seen: set[str] = set()
    utts = synthetic.generate_intent_utterances("greeting", spec, "META", 30, random.Random(1), 0.1, 0.5, 0.5, seen)
    keys = [synthetic.normalize_key(u.template) for u in utts]
    assert len(utts) == 30 and len(set(keys)) == 30
    assert {u.group for u in utts} <= {"greeting::0", "greeting::1", "greeting::2"}
    assert [u.template for u in utts[:3]] == spec["seeds"]  # every seed appears once as written


def test_generate_respects_shared_seen_set() -> None:
    seen = {"hello"}
    utts = synthetic.generate_intent_utterances("greeting", {"seeds": ["hello", "hi"]}, "META", 5, random.Random(0),
                                                0.0, 0.0, 0.0, seen)
    assert "hello" not in [synthetic.normalize_key(u.template) for u in utts]
    assert "hi" in [u.template for u in utts]


def test_answer_only_templates_weighted() -> None:
    templates = {"slots": {"email": {"weight": 1, "templates": ["{email}"]}, "phone": {"weight": 0, "templates": ["{phone}"]}}}
    pairs = synthetic.answer_only_templates(templates, 20, random.Random(0))
    assert all(g == "answer::email::0" for _, g in pairs)


# --- splits ------------------------------------------------------------------------

def _toy_table(n_intents: int = 4, groups_per_intent: int = 30, rows_per_group: int = 3) -> pd.DataFrame:
    rows = []
    for i in range(n_intents):
        for g in range(groups_per_intent):
            for r in range(rows_per_group):
                rows.append({"text": f"intent{i} group{g} row{r}", "intent": f"i{i}", "group": f"i{i}::{g}"})
    return pd.DataFrame(rows)


def test_group_split_keeps_groups_together_and_stratifies() -> None:
    df = _toy_table()
    assignment = splits.group_split(df, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=42)
    parts = splits.split_frame(df, assignment)
    for name, part in parts.items():
        assert set(part["intent"]) == {"i0", "i1", "i2", "i3"}, name
    group_sets = {s: set(p["group"]) for s, p in parts.items()}
    splits.assert_disjoint(group_sets, "groups")
    assert abs(len(parts["train"]) / len(df) - 0.8) < 0.03


def test_group_split_is_deterministic() -> None:
    df = _toy_table()
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    assert splits.group_split(df, ratios, 42) == splits.group_split(df, ratios, 42)


def test_group_split_handles_rare_classes() -> None:
    df = pd.concat([_toy_table(2, 30, 1), pd.DataFrame([{"text": f"r{k}", "intent": "rare", "group": f"rare::{k}"}
                                                        for k in range(3)])])
    assignment = splits.group_split(df, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=42)
    assert len(assignment) == df["group"].nunique()


def test_assert_disjoint_raises_on_overlap() -> None:
    with pytest.raises(AssertionError, match="Leakage"):
        splits.assert_disjoint({"train": {"a", "b"}, "test": {"b"}}, "texts")


def test_drop_cross_split_duplicates() -> None:
    data = {"train": [{"text": "Hello  there"}], "val": [{"text": "hello there"}, {"text": "x"}], "test": [{"text": "x"}]}
    assert splits.drop_cross_split_duplicates(data) == 2
    assert data["val"] == [{"text": "x"}] and data["test"] == []


def test_bio_records_two_distinct_fillings_same_source() -> None:
    pools = {"order_number": ["ORD-100001", "ORD-100002", "ORD-100003"]}
    sample = splits.make_sampler(pools, random.Random(0))
    recs = splits.bio_records("track {{Order Number}}", "track_order", "bitext", "g1", 2, sample)
    assert len(recs) == 2 and recs[0]["text"] != recs[1]["text"]
    assert {r["src"] for r in recs} == {"g1"}
    assert all(len(r["tokens"]) == len(r["tags"]) for r in recs)
    assert splits.bio_records("no slots here", "x", "synthetic", "g2", 2, sample)[0]["tags"] == ["O", "O", "O"]


def test_make_noisy_edits_and_is_seeded() -> None:
    text = "please cancel my order {{Order Number}} quickly"
    a = splits.make_noisy(text, random.Random(5), 1, 2, 0.0)
    b = splits.make_noisy(text, random.Random(5), 1, 2, 0.0)
    assert a == b and a != text
    assert "{{Order Number}}" in a
    changed = [x != y for x, y in zip(text.split(" "), a.split(" "))]
    assert 1 <= sum(changed) <= 2


def test_make_noisy_short_words_unchanged() -> None:
    assert splits.make_noisy("hi yes ok", random.Random(0), 1, 2, 0.0) == "hi yes ok"


# --- slot values & mock backend ----------------------------------------------------

@pytest.fixture(scope="module")
def pools() -> dict:
    return build_slot_values(load_company_info()["products"], seed=42)


def test_slot_values_pools(pools: dict) -> None:
    assert build_slot_values(load_company_info()["products"], seed=42) == pools  # deterministic
    for key in ("order_number", "email", "phone", "customer_name", "device_model", "serial_number", "new_address"):
        assert len(pools[key]) >= 30, key
    assert any(v.startswith("ORD-") for v in pools["order_number"]) and any(v.isdigit() for v in pools["order_number"])
    assert any(v.startswith("+20") for v in pools["phone"]) and any(v.startswith("+44") for v in pools["phone"])
    assert all("@" in e for e in pools["email"])
    assert pools["payment_method_canonical"]["visa card"] == "credit card"
    assert any(n.endswith(" Hassan") for n in pools["customer_name"])


def test_mock_backend(pools: dict) -> None:
    data = build_mock_backend(CFG, load_company_info()["products"], pools["customer_name"], pools["new_address"], 47)
    mb = CFG["data_prep"]["mock_backend"]
    assert (len(data["orders"]), len(data["refunds"]), len(data["accounts"])) == (mb["n_orders"], mb["n_refunds"], mb["n_accounts"])
    orders = {o["order_number"]: o for o in data["orders"]}
    emails = {a["email"] for a in data["accounts"]}
    assert len(emails) == len(data["accounts"])
    d1 = orders["ORD-100023"]
    assert d1["customer_email"] == "sara.ali@gmail.com" and d1["status"] == "shipped"
    assert d1["items"][0]["device_model"] == "NovaBuds 2" and d1["expected_delivery"] == "2026-12-18"
    assert orders["ORD-100031"]["cancellable"] and orders["ORD-100031"]["total"] == 18999
    for o in data["orders"]:
        assert o["customer_email"] in emails
        assert o["cancellable"] == (o["status"] in ("placed", "processing"))
        assert o["invoice_number"].startswith("INV-") and len(o["invoice_number"]) == 14
        assert o["total"] == sum(i["qty"] * i["price"] for i in o["items"])
        assert date.fromisoformat(o["order_date"]) <= date.fromisoformat(o["expected_delivery"])
    assert set(PINNED_ORDERS) <= set(orders)
    assert all(r["order_number"] in orders for r in data["refunds"])


# --- KB parsing & checks -----------------------------------------------------------

def test_parse_kb_text_paragraph_ids() -> None:
    doc = parse_kb_text("demo", "Demo Title\n\nFirst para\ncontinues here.\n\n\nSecond para.\n")
    assert doc.title == "Demo Title"
    assert [p.paragraph_id for p in doc.paragraphs] == ["demo#1", "demo#2"]
    assert doc.paragraphs[0].text == "First para continues here."


def test_kb_train_eval_overlap_detected() -> None:
    doc = parse_kb_text("demo", "T\n\nSome text.")
    eval_rows = [{"question": "How do I return a laptop?"}]
    with pytest.raises(AssertionError, match="overlaps"):
        checks.check_kb_train_questions([{"question": "how do i  return a laptop", "paragraph_id": "demo#1"}],
                                        eval_rows, {"demo": doc})
    checks.check_kb_train_questions([{"question": "Can I send back a phone?", "paragraph_id": "demo#1"}],
                                    eval_rows, {"demo": doc})
