"""Consistency checks for the hand-written data files (KB, eval sets, fixtures).

Course topic: Question Answering / Evaluation — keeping evaluation data
separate from training data (spec §6.7, §18.7, §18.12).

Each ``check_*`` function raises AssertionError with a clear message, so
``prepare_data.py`` stops before writing inconsistent data.
"""

from __future__ import annotations

import hashlib
from typing import Any

from chatbot.data_prep.synthetic import normalize_key
from chatbot.qa.kb_docs import KBDocument, all_paragraphs, split_sentences

KB_DOC_IDS = (
    "refund_policy", "return_policy", "shipping_and_delivery", "cancellation_policy", "payment_methods",
    "warranty_policy", "account_management", "password_and_security", "invoices_and_billing",
    "technical_troubleshooting", "newsletter_and_privacy", "contact_and_support_hours",
)
OUTCOMES = ("resolved_by_bot", "ticket_created", "handed_off")


def text_hash(text: str) -> str:
    """SHA-1 of the normalized text (lower-case, single spaces, no trailing punctuation)."""
    return hashlib.sha1(normalize_key(text).rstrip("?!. ").encode("utf-8")).hexdigest()


def check_kb_docs(docs: dict[str, KBDocument], cfg: dict[str, Any]) -> dict[str, int]:
    """12 expected documents, each within the configured word range. Returns words per doc."""
    dp = cfg["data_prep"]
    missing = [d for d in KB_DOC_IDS if d not in docs]
    assert not missing, f"Missing KB documents: {missing}"
    assert len(docs) == dp["kb_n_docs"], f"Expected {dp['kb_n_docs']} KB docs, found {sorted(docs)}"
    words = {d: doc.n_words for d, doc in docs.items()}
    bad = {d: n for d, n in words.items() if not dp["kb_doc_min_words"] <= n <= dp["kb_doc_max_words"]}
    assert not bad, f"KB docs outside {dp['kb_doc_min_words']}-{dp['kb_doc_max_words']} words: {bad}"
    return words


def check_kb_eval(eval_rows: list[dict[str, Any]], docs: dict[str, KBDocument], cfg: dict[str, Any]) -> None:
    """80 questions; ids exist; answer_sentence is an exact sentence of its paragraph."""
    dp = cfg["data_prep"]
    assert len(eval_rows) == dp["kb_eval_n_questions"], f"kb_qa_eval has {len(eval_rows)} questions"
    n_fit = sum(r["split"] == "fit" for r in eval_rows)
    assert n_fit == dp["kb_eval_n_weight_fit"], f"kb_qa_eval has {n_fit} 'fit' questions"
    paras = all_paragraphs(docs)
    for r in eval_rows:
        pid = r["paragraph_id"]
        assert pid in paras, f"{r['id']}: unknown paragraph {pid}"
        assert pid.split("#")[0] == r["doc_id"], f"{r['id']}: doc_id {r['doc_id']} does not match {pid}"
        assert r["answer_sentence"] in split_sentences(paras[pid].text), f"{r['id']}: answer_sentence not in {pid}"
        assert 1 <= int(r["relevance_score"]) <= 5, f"{r['id']}: relevance_score out of range"


def check_kb_train_questions(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]],
                             docs: dict[str, KBDocument]) -> None:
    """Paragraph ids exist and NO training question appears in the eval file (hash check)."""
    paras = all_paragraphs(docs)
    unknown = sorted({r["paragraph_id"] for r in train_rows} - set(paras))
    assert not unknown, f"kb_train_questions refers to unknown paragraphs: {unknown}"
    eval_hashes = {text_hash(r["question"]) for r in eval_rows}
    overlap = [r["question"] for r in train_rows if text_hash(r["question"]) in eval_hashes]
    assert not overlap, f"kb_train_questions overlaps kb_qa_eval: {overlap[:5]}"
    train_hashes = [text_hash(r["question"]) for r in train_rows]
    assert len(train_hashes) == len(set(train_hashes)), "Duplicate questions in kb_train_questions"


def check_dialogues(dialogues: dict[str, Any], refs: dict[str, Any], backend: dict[str, list[dict[str, Any]]],
                    schema: dict[str, Any], cfg: dict[str, Any]) -> dict[str, int]:
    """Dialogue count, outcomes, intents, referenced orders owned by the customer, references present."""
    dp = cfg["data_prep"]
    rows = dialogues["dialogues"]
    assert len(rows) == dp["n_eval_dialogues"], f"dialogues_eval has {len(rows)} dialogues"
    orders = {o["order_number"]: o for o in backend["orders"]}
    intents = set(schema["intents"])
    counts = {o: 0 for o in OUTCOMES}
    for d in rows:
        exp = d["expected"]
        assert exp["outcome"] in OUTCOMES, f"{d['id']}: bad outcome {exp['outcome']}"
        counts[exp["outcome"]] += 1
        for intent in [exp["intent"], *exp.get("alt_intents", [])]:
            assert intent is None or intent in intents, f"{d['id']}: unknown intent {intent}"
        num = exp["slots"].get("order_number")
        if num:
            assert num in orders, f"{d['id']}: order {num} not in orders.json"
            owner = orders[num]["customer_email"]
            assert owner == exp["customer"]["email"], f"{d['id']}: {num} belongs to {owner}"
    handed = sorted(d["id"] for d in rows if d["expected"]["outcome"] == "handed_off")
    ref_ids = sorted(r["dialogue_id"] for r in refs["summaries"])
    assert len(ref_ids) == dp["n_reference_summaries"], f"{len(ref_ids)} reference summaries"
    assert set(ref_ids) <= set(handed), f"References for non-escalation dialogues: {set(ref_ids) - set(handed)}"
    return counts
