"""Tests for the KB question-answering modules (P6, spec §7.8) and the E4/E5 metrics.

Course topic: Question Answering (question analysis -> passage retrieval ->
answer extraction) and its evaluation (P@1, R@3, MRR, ROUGE-L; Pearson / MAE /
QWK for similarity grading). Fast tests use a three-document KB and no SBERT /
word2vec; the ``slow`` test checks the E5 target on the real KB.
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

from chatbot.config import load_config
from chatbot.evaluation.eval_qa import (
    grading_metrics,
    pearson,
    retrieval_metrics,
    rouge_l,
    split_questions,
    weight_pairs,
)
from chatbot.qa.kb_index import KBIndex
from chatbot.qa.kb_qa import KBQA, matches_answer_type
from chatbot.qa.question_analysis import ANSWER_TYPES, analyze, classify_question
from chatbot.similarity.text_similarity import SimilarityResources, SimilarityScorer

DOCS = {
    "refund_policy": "Refund Policy\n\nYou can ask for a refund within 14 days of delivery. The money goes back to "
                     "your original payment method.\n\nRefunds take 5 to 7 business days to reach your bank account "
                     "after we receive the product.",
    "shipping_and_delivery": "Shipping and Delivery\n\nStandard delivery takes 2 to 5 business days in Egypt. "
                             "International orders take 7 to 14 days.\n\nShipping is free for orders above EGP 2,000. "
                             "Smaller orders pay a delivery fee of EGP 60.",
    "password_and_security": "Password and Security\n\nTo reset your password, open the sign-in page and click "
                             "Forgot password. We send a reset link to your email address.",
}


# --- question analysis ----------------------------------------------------------------------------

@pytest.mark.parametrize("question,qclass", [
    ("How long does delivery take?", "TIME"),
    ("When will my refund arrive?", "TIME"),
    ("How much is the delivery fee?", "AMOUNT"),
    ("What does shipping cost to Jordan?", "AMOUNT"),
    ("How do I reset my password?", "PROCEDURE"),
    ("how to change my address", "PROCEDURE"),
    ("Which payment methods do you accept?", "LIST"),
    ("What payment options are there?", "LIST"),
    ("Where can I find my invoice?", "LOCATION"),
    ("What is the warranty?", "DEFINITION"),
    ("Can I return an opened laptop?", "YES_NO"),
    ("Is it possible to pay in cash", "YES_NO"),
    ("Is it possible to change where my parcel goes?", "YES_NO"),     # aux first wins over an embedded wh-word
    ("Can you tell me how long delivery takes?", "TIME"),              # ... but not over a "how" question
    ("What's the address for returns?", "LOCATION"),
    ("What name is on my statement for your charges?", "GENERAL"),     # "charges" is not a price question
    ("refund policy", "GENERAL"),
])
def test_classify_question(question: str, qclass: str) -> None:
    assert classify_question(question) == qclass
    assert ANSWER_TYPES[qclass]


def test_analyze_keywords_focus_and_intent() -> None:
    qa = analyze("How much does it cost to ship a laptop to Germany?", intent="delivery_options")
    assert qa.qclass == "AMOUNT" and qa.answer_type == "MONEY" and qa.intent_hint == "delivery_options"
    assert {"cost", "ship", "laptop"} <= set(qa.keywords)
    assert not {"do", "it", "to", "a"} & set(qa.keywords)
    assert qa.focus == "laptop"


@pytest.mark.parametrize("sentence,atype,ok", [
    ("Smaller orders pay a delivery fee of EGP 60.", "MONEY", True),
    ("Standard delivery takes 2 to 5 business days.", "DURATION", True),
    ("Every device has a 12-month warranty.", "DURATION", True),
    ("Yes, you can.", "YES_NO", False),                                 # no bonus pattern for YES_NO
    ("Open the sign-in page and click Forgot password.", "STEPS", True),
    ("We value our customers.", "MONEY", False),
    ("We value our customers.", "DURATION", False),
])
def test_matches_answer_type(sentence: str, atype: str, ok: bool) -> None:
    assert matches_answer_type(sentence, atype) is ok


# --- retrieval + answer extraction on a tiny KB ---------------------------------------------------------

@pytest.fixture(scope="module")
def kbqa(tmp_path_factory) -> KBQA:
    kb = tmp_path_factory.mktemp("kb")
    for doc_id, text in DOCS.items():
        (kb / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    cfg = copy.deepcopy(load_config())
    cfg["paths"] = {**cfg["paths"], "kb": str(kb), "models": str(tmp_path_factory.mktemp("models"))}
    scorer = SimilarityScorer(cfg, sbert=None, kv=None)
    scorer.resources = SimilarityResources.fit([scorer.tokenize(t)[0] for t in DOCS.values()], lsa_components=3)
    index = KBIndex(cfg, scorer=scorer, kb_dir=kb,
                    intent_docs={"check_refund_policy": ["refund_policy"], "delivery_period": ["shipping_and_delivery"]},
                    use_sbert_cache=False)
    return KBQA(cfg, index)


def test_index_passage_ids(kbqa: KBQA) -> None:
    assert set(kbqa.index.passages) == {"refund_policy#1", "refund_policy#2", "shipping_and_delivery#1",
                                        "shipping_and_delivery#2", "password_and_security#1"}


def test_retrieve_ranks_gold_first(kbqa: KBQA) -> None:
    assert kbqa.index.ranked_ids("How do I reset my password?")[0] == "password_and_security#1"
    assert kbqa.index.ranked_ids("How much is the delivery fee for a small order?")[0] == "shipping_and_delivery#2"
    top = kbqa.index.retrieve("refund", k=2)
    assert len(top) == 2 and top[0].score >= top[1].score


def test_intent_and_keyword_boosts(kbqa: KBQA) -> None:
    q = "how many days"
    plain = {r.passage_id: r for r in kbqa.index.retrieve(q)}
    boosted = {r.passage_id: r for r in kbqa.index.retrieve(q, intent="check_refund_policy")}
    for pid in plain:
        diff = boosted[pid].score - plain[pid].score
        assert diff == pytest.approx(0.10 if pid.startswith("refund_policy") else 0.0)
        assert boosted[pid].similarity == pytest.approx(plain[pid].similarity)


def test_answer_is_extractive_with_source(kbqa: KBQA) -> None:
    ans = kbqa.answer("How long does standard delivery take in Egypt?")
    assert ans is not None and ans.answer_type == "DURATION"
    assert "Standard delivery takes 2 to 5 business days in Egypt." in ans.sentences
    assert ans.text.endswith("Source: Shipping and Delivery") and ans.passage_ids[0] == "shipping_and_delivery#1"
    kb_text = " ".join(DOCS.values())
    assert all(s in kb_text for s in ans.sentences)                     # no invented text
    assert 1 <= len(ans.sentences) <= 2


def test_answer_validation_returns_none(kbqa: KBQA) -> None:
    strict = KBQA({**kbqa.cfg, "kb_qa": {**kbqa.cfg["kb_qa"], "min_answer_score": 5.0}}, kbqa.index)
    assert strict.answer("How do I reset my password?") is None


# --- metrics ------------------------------------------------------------------------------------------

def test_retrieval_metrics() -> None:
    m = retrieval_metrics([1, 2, 4, None])
    assert m == {"precision_at_1": 0.25, "recall_at_3": 0.5, "mrr": pytest.approx(round((1 + 0.5 + 0.25) / 4, 4))}


def test_grading_metrics_perfect_and_pearson() -> None:
    gold = [1, 2, 3, 4, 5, 5]
    scores = [0.0, 0.25, 0.5, 0.75, 1.0, 1.0]
    m = grading_metrics(scores, gold, scores, gold)
    assert m["pearson"] == pytest.approx(1.0) and m["mae"] == pytest.approx(0.0, abs=1e-9) and m["qwk"] == pytest.approx(1.0)
    assert pearson([1, 1, 1], [1, 2, 3]) == 0.0


def test_rouge_l() -> None:
    assert rouge_l("Refunds take 5 to 7 days.", "Refunds take 5 to 7 days.") == pytest.approx(1.0)
    assert rouge_l("", "anything") == 0.0
    assert 0.0 < rouge_l("refunds take a week", "Refunds take 5 to 7 days.") < 1.0


def test_weight_pairs_and_splits() -> None:
    qs = [{"question": "q1", "paragraph_id": "a", "split": "fit"}, {"question": "q2", "paragraph_id": "b", "split": "heldout"}]
    fit, held = split_questions(qs)
    assert [q["question"] for q in fit] == ["q1"] and [q["question"] for q in held] == ["q2"]
    passages = {k: f"text {k}" for k in "abcdef"}
    pairs, labels = weight_pairs(qs, passages, n_negative=3)
    assert labels == [1, 0, 0, 0] * 2
    assert pairs[0] == ("q1", "text a") and ("q1", "text a") not in pairs[1:4]


def test_train_all_has_p6_steps() -> None:
    spec = importlib.util.spec_from_file_location("train_all", Path(__file__).resolve().parents[1] / "scripts" / "train_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    steps = list(mod.STEPS)
    assert steps.index("slots") < steps.index("kb_index") < steps.index("similarity")


# --- real KB (E5 target) -----------------------------------------------------------------------------------

@pytest.mark.slow
def test_e5_mrr_floor_on_heldout() -> None:
    """Regression floor for the CPU baseline. The spec target (MRR >= 0.80) is NOT met on the 30 held-out
    questions (0.771, DECISIONS D-050); reports/kb_qa_eval.json records it as FAIL. P-G3 targets 0.90."""
    from chatbot.config import get_path
    from chatbot.evaluation.eval_qa import evaluate_kb_qa, load_kb_eval
    from chatbot.similarity.text_similarity import RESOURCES_FILE

    if not (get_path("models") / RESOURCES_FILE).exists():
        pytest.skip("run python scripts/train_all.py --only kb_index similarity")
    _, held = split_questions(load_kb_eval())
    m = evaluate_kb_qa(KBQA(), held)["metrics"]
    assert m["mrr"] >= 0.75 and m["recall_at_3"] >= 0.80 and m["n"] == 30


@pytest.mark.slow
@pytest.mark.parametrize("question,doc", [
    ("How many days do I have to ask for a refund?", "refund_policy"),
    ("How long does delivery take in Egypt?", "shipping_and_delivery"),
    ("How long is the warranty on a laptop?", "warranty_policy"),
    ("Which payment methods do you accept?", "payment_methods"),
    ("How do I reset my password?", "password_and_security"),
])
def test_kb_answers_easy_questions_from_the_right_doc(question: str, doc: str) -> None:
    from chatbot.config import get_path
    from chatbot.similarity.text_similarity import RESOURCES_FILE

    if not (get_path("models") / RESOURCES_FILE).exists():
        pytest.skip("run python scripts/train_all.py --only kb_index similarity")
    ans = _cpu_kbqa().answer(question)
    assert ans is not None and ans.passage_ids[0].startswith(doc + "#") and "Source: " in ans.text


@pytest.mark.slow
@pytest.mark.parametrize("nonsense", ["asdkjh qwpoe zxmnv", "Who won the football world cup in 1998?"])
def test_kb_returns_none_for_nonsense(nonsense: str) -> None:
    from chatbot.config import get_path
    from chatbot.similarity.text_similarity import RESOURCES_FILE

    if not (get_path("models") / RESOURCES_FILE).exists():
        pytest.skip("run python scripts/train_all.py --only kb_index similarity")
    assert _cpu_kbqa().answer(nonsense) is None


_CPU_KBQA: list[KBQA] = []


def _cpu_kbqa() -> KBQA:
    if not _CPU_KBQA:
        _CPU_KBQA.append(KBQA(mode="cpu"))
    return _CPU_KBQA[0]
