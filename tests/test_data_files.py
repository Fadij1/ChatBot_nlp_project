"""Checks on the files written by scripts/prepare_data.py and the hand-written data (P1 acceptance).

Tests on generated files skip when ``scripts/prepare_data.py`` has not been run
(the splits are git-ignored because they are derived from the Bitext download).
"""

from __future__ import annotations

import json
import re

import pandas as pd
import pytest

from chatbot.config import get_path, load_config, load_intents_schema
from chatbot.data_prep import checks
from chatbot.data_prep.synthetic import normalize_key
from chatbot.qa.kb_docs import load_kb
from chatbot.utils.io import read_json, read_jsonl

CFG = load_config()
SCHEMA = load_intents_schema()
PROCESSED = get_path("processed")
EVAL = get_path("eval")
SPLITS = ("train", "val", "test")
BIO_RE = re.compile(r"^(O|[BI]-[a-z_]+)$")

needs_prepared = pytest.mark.skipif(
    not (PROCESSED / "intent_train.csv").exists(), reason="run scripts/prepare_data.py first"
)


@pytest.fixture(scope="module")
def intent_splits() -> dict[str, pd.DataFrame]:
    return {s: pd.read_csv(PROCESSED / f"intent_{s}.csv", keep_default_na=False) for s in SPLITS}


@pytest.fixture(scope="module")
def slot_splits() -> dict[str, list[dict]]:
    return {s: read_jsonl(PROCESSED / f"slots_{s}.jsonl") for s in SPLITS}


@needs_prepared
def test_intent_splits_have_35_labels_and_columns(intent_splits) -> None:
    for name, df in intent_splits.items():
        assert list(df.columns)[:4] == ["text", "intent", "category", "source"], name
        assert set(df["intent"]) == set(SCHEMA["intents"]), name
        assert set(df.loc[df["source"] == "synthetic", "category"]) <= {"META", "TECH_SUPPORT"}
    total = sum(len(df) for df in intent_splits.values())
    assert abs(len(intent_splits["train"]) / total - 0.8) < 0.01


@needs_prepared
def test_intent_splits_no_leakage(intent_splits) -> None:
    texts = {s: set(df["text"].map(normalize_key)) for s, df in intent_splits.items()}
    groups = {s: set(df["group"]) for s, df in intent_splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not texts[a] & texts[b]
        assert not groups[a] & groups[b]


@needs_prepared
def test_no_unfilled_placeholders_in_intent_text(intent_splits) -> None:
    for df in intent_splits.values():
        assert not df["text"].str.contains("{{", regex=False).any()
        assert not df["text"].str.contains(r"\{[a-z_]+\}", regex=True).any()


@needs_prepared
def test_slot_files_valid_bio(slot_splits) -> None:
    slots = set(SCHEMA["slots"])
    for name, rows in slot_splits.items():
        assert rows, name
        for r in rows:
            assert {"tokens", "tags", "intent", "source"} <= set(r)
            assert len(r["tokens"]) == len(r["tags"])
            for i, tag in enumerate(r["tags"]):
                assert BIO_RE.match(tag), tag
                if tag != "O":
                    assert tag[2:] in slots, tag
                if tag.startswith("I-"):
                    assert i > 0 and r["tags"][i - 1][2:] == tag[2:], (r["tokens"], r["tags"])
            for start, end, slot in r["spans"]:
                assert slot in slots


@needs_prepared
def test_slot_splits_follow_intent_splits(intent_splits, slot_splits) -> None:
    for name, rows in slot_splits.items():
        own = set(intent_splits[name]["group"])
        srcs = {r["src"] for r in rows if not r["src"].startswith("answer::")}
        assert srcs <= own, name
    answer = sum(r["source"] == "synthetic_answer" for rows in slot_splits.values() for r in rows)
    # a handful may be dropped as duplicates of an earlier split's text
    assert 0.99 * CFG["data_prep"]["n_answer_only"] <= answer <= CFG["data_prep"]["n_answer_only"]


@needs_prepared
def test_noisy_test_matches_test_split(intent_splits) -> None:
    noisy = pd.read_csv(EVAL / "noisy_test.csv", keep_default_na=False)
    assert list(noisy["clean_text"]) == list(intent_splits["test"]["text"])
    assert (noisy["text"] != noisy["clean_text"]).mean() > 0.9


@needs_prepared
def test_placeholder_report() -> None:
    report = read_json(PROCESSED / "placeholders_report.json")
    assert report["instruction"]["counts"]["Order Number"] > 1000
    assert report["instruction"]["slot_mapping"]["Account Category"] == "account_type"
    assert "Customer Support Phone Number" in report["response"]["counts"]


def test_synthetic_template_files() -> None:
    syn = get_path("synthetic")
    meta = read_json(syn / "templates_meta.json")["intents"]
    assert set(meta) == {"greeting", "goodbye", "thanks", "affirm", "deny", "out_of_scope"}
    assert all(30 <= len(spec["seeds"]) <= 60 for spec in meta.values())
    tech = read_json(syn / "templates_tech.json")["intents"]
    assert set(tech) == {"technical_issue", "warranty_claim"}
    slots = set(SCHEMA["slots"])
    for spec in tech.values():
        for t in spec["templates"]:
            assert set(re.findall(r"\{([a-z_]+)\}", t)) <= slots, t
    lex = read_json(syn / "frustration_lexicon.json")
    assert "ridiculous" in lex["words"] and "still waiting" in lex["phrases"]


def test_kb_and_eval_files_consistent() -> None:
    docs = load_kb()
    checks.check_kb_docs(docs, CFG)
    kb_eval = read_json(EVAL / "kb_qa_eval.json")["questions"]
    checks.check_kb_eval(kb_eval, docs, CFG)
    checks.check_kb_train_questions(read_json(get_path("kb") / "kb_train_questions.json")["questions"], kb_eval, docs)


def test_kb_facts_match_company_info() -> None:
    docs = load_kb()
    assert "14 days of delivery" in docs["return_policy"].text
    assert "12-month warranty" in docs["warranty_policy"].text
    assert "Sunday to Thursday, 9:00–17:00 (Cairo time)" in docs["contact_and_support_hours"].text
    assert "2–5 business days" in docs["shipping_and_delivery"].text and "7–14 business days" in docs["shipping_and_delivery"].text
    assert "keep the vents clear, update the BIOS from Settings > Update, and close heavy background apps" in \
        docs["technical_troubleshooting"].text  # D7


def test_dialogues_and_references_consistent() -> None:
    backend = {k: read_json(get_path("mock_backend") / f"{k}.json") for k in ("orders", "refunds", "accounts")}
    counts = checks.check_dialogues(read_json(EVAL / "dialogues_eval.json"), read_json(EVAL / "handoff_summaries_ref.json"),
                                    backend, SCHEMA, CFG)
    assert sum(counts.values()) == 40 and counts["handed_off"] >= 20


def test_mock_backend_files() -> None:
    orders = read_json(get_path("mock_backend") / "orders.json")
    assert [o["order_number"] for o in orders] == [f"ORD-{100001 + i}" for i in range(60)]
    accounts = json.loads((get_path("mock_backend") / "accounts.json").read_text(encoding="utf-8"))
    assert accounts[0]["email"] == "sara.ali@gmail.com"
