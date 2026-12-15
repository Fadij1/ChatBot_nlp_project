"""Tests for the GPU-profile KB retrieval (P-G3): bi-encoder data, hybrid search, re-ranker, span reader.

Course topic: Transformers for Question Answering — bi-encoder vs cross-encoder
(retrieve-and-rerank), extractive span reading with a "no answer" option.
No download: the encoders are tiny random BERTs trained for a few steps on the
CPU (they check that the training code runs, not that it learns); the
pipeline logic is tested with stub models. The ``slow`` + ``gpu`` test checks
the E5 GPU targets with the trained models.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from chatbot.config import load_config
from chatbot.evaluation.eval_qa import exact_match, token_f1
from chatbot.qa.biencoder import (
    instruction_response_triplets,
    kb_triplets,
    paraphrase_triplets,
    readable_response,
    split_kb_questions,
)
from chatbot.qa.kb_docs import KBParagraph
from chatbot.qa.kb_index import hybrid_scores, minmax, tune_hybrid_weight
from chatbot.qa.reader import best_span_in_window, span_sentences

WORDS = ("refund money back days delivery egypt warranty months password reset email order cancel "
         "how long many do i can my the a to of is in for what where you we within your").split()


def para(pid: str, text: str) -> KBParagraph:
    doc, n = pid.split("#")
    return KBParagraph(pid, doc, doc.replace("_", " ").title(), int(n), text)


PASSAGES = {
    "refund_policy#1": para("refund_policy#1", "You can ask for a refund within 14 days of delivery. The money goes back to your card."),
    "refund_policy#2": para("refund_policy#2", "Refunds reach your bank in 5 to 7 days."),
    "shipping#1": para("shipping#1", "Delivery in Egypt takes 2 to 5 days."),
    "warranty#1": para("warranty#1", "Every device has a 12-month warranty."),
}


# --- training data ------------------------------------------------------------------------------------

def test_split_kb_questions_is_seeded_and_disjoint() -> None:
    qs = [{"question": f"q{i}", "paragraph_id": "x#1"} for i in range(50)]
    train, hold = split_kb_questions(qs, 0.2, seed=42)
    assert len(hold) == 10 and len(train) == 40
    assert not {q["question"] for q in train} & {q["question"] for q in hold}
    assert split_kb_questions(qs, 0.2, seed=42) == (train, hold)


def test_readable_response() -> None:
    assert readable_response("Your order {{Order Number}} is  on its way.") == "Your order Order Number is on its way."


def test_paraphrase_triplets_use_same_intent_and_same_category_negatives() -> None:
    texts = ["cancel my order", "i want to cancel", "stop my order", "where is my order", "track my order",
             "change my order", "edit my order"]
    intents = ["cancel_order"] * 3 + ["track_order"] * 2 + ["change_order"] * 2
    cats = ["ORDER"] * 7
    trip = paraphrase_triplets(texts, intents, cats, 20, random.Random(0))
    intent_of = dict(zip(texts, intents))
    assert trip and len(set(trip)) == len(trip)
    for a, p, n in trip:
        assert a != p and intent_of[a] == intent_of[p] and intent_of[n] != intent_of[a]


def test_instruction_response_triplets() -> None:
    ins = ["cancel order 1", "cancel order 2", "track order 3", "refund please"]
    resp = ["I cancelled it", "Cancelled", "It is on the way", "Refund started"]
    intents = ["cancel_order", "cancel_order", "track_order", "get_refund"]
    cats = ["ORDER", "ORDER", "ORDER", "REFUND"]
    trip = instruction_response_triplets(ins, resp, intents, cats, 10, random.Random(0))
    resp_intent = dict(zip(resp, intents))
    for i, r, n in trip:
        assert resp[ins.index(i)] == r and resp_intent[n] != intents[ins.index(i)]
    assert len(trip) == 4


def test_kb_triplets_hard_negative_from_same_document() -> None:
    qs = [{"question": "when do refunds arrive", "paragraph_id": "refund_policy#2"}]
    (q, pos, neg), = kb_triplets(qs, PASSAGES, random.Random(0))
    assert pos == PASSAGES["refund_policy#2"].text and neg == PASSAGES["refund_policy#1"].text


# --- hybrid search ---------------------------------------------------------------------------------------

def test_minmax_and_hybrid_scores() -> None:
    assert np.allclose(minmax(np.array([1.0, 3.0, 2.0])), [0.0, 1.0, 0.5])
    assert np.allclose(minmax(np.array([2.0, 2.0])), [0.0, 0.0])
    h = hybrid_scores(np.array([0.9, 0.1]), np.array([0.0, 0.4]), 0.7)
    assert np.allclose(h, [0.63, 0.37])


def test_tune_hybrid_weight_picks_best_mrr_ties_to_default() -> None:
    class Stub:
        pids = ["a", "b", "c"]
        dense = {"q1": np.array([0.2, 0.9, 0.1]), "q2": np.array([0.9, 0.1, 0.2])}
        tfidf = {"q1": np.array([1.0, 0.0, 0.0]), "q2": np.array([0.0, 0.0, 1.0])}

        def dense_scores(self, q): return self.dense[q]
        def tfidf_scores(self, q): return self.tfidf[q]

    # gold: q1 -> "a" (only TF-IDF finds it), q2 -> "a" (only dense finds it)
    w, table = tune_hybrid_weight(Stub(), [{"question": "q1", "paragraph_id": "a"}, {"question": "q2", "paragraph_id": "a"}],
                                  default=0.7)
    best = max(r["mrr"] for r in table)
    assert dict((r["weight"], r["mrr"]) for r in table)[w] == best
    assert len(table) == 11 and 0.0 < w < 1.0          # both signals are needed


# --- reader decoding --------------------------------------------------------------------------------------

def test_best_span_in_window() -> None:
    start = np.array([0.0, -5, 5, 0, -5, 9])          # token 0 = <s>; 1 = question; 2..5 = passage
    end = np.array([0.0, -5, 0, 6, -5, -5])
    mask = np.array([False, False, True, True, True, True])
    i, j, score, null = best_span_in_window(start, end, mask, max_answer_len=5)
    assert (i, j) == (2, 3) and score > null           # token 5 has the best start but no end after it
    i, j, _, _ = best_span_in_window(start, end, mask, max_answer_len=1)
    assert i == j


def test_best_span_prefers_null_when_it_wins() -> None:
    start = np.array([10.0, 0, 0, 0])
    end = np.array([10.0, 0, 0, 0])
    _, _, score, null = best_span_in_window(start, end, np.array([False, True, True, True]), 5)
    assert null > score


def test_span_sentences_returns_full_sentences() -> None:
    text = "You can ask for a refund within 14 days of delivery. The money goes back to your card."
    s = text.index("14")
    assert span_sentences(text, s, s + 2) == ["You can ask for a refund within 14 days of delivery."]
    a, b = text.index("delivery"), text.index("money")
    assert len(span_sentences(text, a, b)) == 2


def test_squad_metrics() -> None:
    assert exact_match("The refund window is 14 days!", "refund window is 14 days") == 1.0
    assert token_f1("refund within 14 days", "ask for a refund within 14 days of delivery") == pytest.approx(2 * 1 * 0.5 / 1.5)   # article "a" dropped: 4 of 8 reference tokens
    assert token_f1("", "x") == 0.0


# --- tiny models: the training code runs ----------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_bert_dir(tmp_path_factory) -> Path:
    from transformers import BertConfig, BertModel, BertTokenizer

    d = tmp_path_factory.mktemp("tiny_bert_qa")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS, ".", ",", "-", *[str(i) for i in range(10)]]
    BertTokenizer(vocab={w: i for i, w in enumerate(dict.fromkeys(vocab))}, do_lower_case=True).save_pretrained(d)
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=len(dict.fromkeys(vocab)), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=128)).save_pretrained(d)
    return d


@pytest.fixture(scope="module")
def cfg(tiny_bert_dir: Path, tmp_path_factory) -> dict:
    from sentence_transformers import SentenceTransformer

    try:
        from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
    except ImportError:
        from sentence_transformers.models import Pooling, Transformer

    st_dir = tmp_path_factory.mktemp("tiny_st")
    word = Transformer(str(tiny_bert_dir), max_seq_length=64)
    dim = word.get_embedding_dimension() if hasattr(word, "get_embedding_dimension") else word.get_word_embedding_dimension()
    SentenceTransformer(modules=[word, Pooling(dim)]).save(str(st_dir))
    c = copy.deepcopy(load_config())
    c["hardware"] = {**c["hardware"], "device": "cpu", "precision": "fp32", "profile": "gpu"}
    c["paths"] = {**c["paths"], "models": str(tmp_path_factory.mktemp("models")),
                  "reports": str(tmp_path_factory.mktemp("reports"))}
    c["gpu"]["biencoder"] = {**c["gpu"]["biencoder"], "model": str(st_dir), "batch_size": 4, "eval_steps": 2,
                             "max_seq_length": 64}
    c["gpu"]["reranker"] = {**c["gpu"]["reranker"], "model": str(tiny_bert_dir), "batch_size": 4, "max_length": 64}
    c["gpu"]["reader"] = {**c["gpu"]["reader"], "model": str(tiny_bert_dir), "max_seq_len": 32, "doc_stride": 8,
                          "min_span_score": 0.0}
    return c


def test_finetune_biencoder_runs_and_saves(cfg: dict) -> None:
    from chatbot.qa.biencoder import BiEncoder, biencoder_dir, finetune_biencoder

    rows = [("how long for a refund", PASSAGES["refund_policy#2"].text, PASSAGES["refund_policy#1"].text),
            ("delivery days egypt", PASSAGES["shipping#1"].text, PASSAGES["warranty#1"].text)] * 4
    data = {"kb": rows, "paraphrase": [("cancel my order", "cancel the order", "where is my order")] * 8}
    hold = [{"question": "warranty months", "paragraph_id": "warranty#1"},
            {"question": "refund days", "paragraph_id": "refund_policy#1"}]
    info = finetune_biencoder(cfg, data, hold, PASSAGES, max_steps=4)
    out = biencoder_dir(cfg)
    assert (out / "config.json").exists() and (out / "biencoder_meta.json").exists()
    assert not (out.parent / "biencoder_runs").exists()
    assert info["train_examples"] == {"kb": 8, "paraphrase": 8} and info["global_steps"] == 4
    assert 0.0 <= info["holdout_after"]["mrr@10"] <= 1.0
    enc = BiEncoder.load(cfg)
    assert enc.fine_tuned
    e = enc.encode(["refund days", "warranty"])
    assert e.shape[0] == 2 and np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-4)


def test_finetune_reranker_runs(cfg: dict, tmp_path: Path) -> None:
    from chatbot.qa.reranker import Reranker, finetune_reranker, reranker_examples, sigmoid

    def first_stage(q: str) -> list[str]:
        return list(PASSAGES)

    train = [{"question": "refund days", "paragraph_id": "refund_policy#1"},
             {"question": "delivery egypt", "paragraph_id": "shipping#1"}]
    ex = reranker_examples(train, PASSAGES, first_stage, n_negative=2)
    assert [y for _, _, y in ex] == [1, 0, 0, 1, 0, 0]
    cands = lambda q: [SimpleNamespace(passage_id=p.paragraph_id, text=p.text, title=p.title, doc_id=p.doc_id, score=0.0)
                       for p in PASSAGES.values()]   # noqa: E731
    info = finetune_reranker(cfg, ex, train, cands, out_dir=tmp_path / "rr", max_steps=3)
    assert info["kept"] in ("fine_tuned", "zero_shot") and info["train_pairs"] == 6
    assert (tmp_path / "rr_meta.json").exists()
    assert (tmp_path / "rr" / "config.json").exists() == (info["kept"] == "fine_tuned")
    rr = Reranker(cfg, device="cpu").rerank("refund days", cands("x"), keep=2)
    assert len(rr) == 2 and rr[0].rerank_logit >= rr[1].rerank_logit
    assert rr[0].rerank_prob == pytest.approx(sigmoid(rr[0].rerank_logit))
    assert sigmoid(0.0) == 0.5 and 0.0 < sigmoid(-50.0) < 1e-20


def test_reader_offsets_on_tiny_model(cfg: dict) -> None:
    from chatbot.qa.reader import SpanReader

    reader = SpanReader(cfg, device="cpu")
    text = PASSAGES["refund_policy#1"].text + " " + PASSAGES["refund_policy#2"].text * 3   # several windows
    sp = reader.best_span("how many days for a refund", "refund_policy#1", text)
    if sp is not None:                                   # random weights: a span or "no answer"
        assert text[sp.start:sp.end] == sp.text and 0.0 <= sp.score <= 1.0
    spans = reader.read("refund", [SimpleNamespace(passage_id=k, text=p.text) for k, p in PASSAGES.items()])
    assert all(a.score >= b.score for a, b in zip(spans, spans[1:]))


# --- KBQA GPU pipeline with stubs ----------------------------------------------------------------------------

class StubEncoder:
    name = "stub"
    fine_tuned = True

    def encode(self, texts):
        vecs = []
        for t in texts:
            v = np.array([float(w in t.lower()) for w in WORDS]) + 1e-3
            vecs.append(v / np.linalg.norm(v))
        return np.vstack(vecs)


class StubReranker:
    name = "stub-reranker"

    def logits(self, question, texts):
        q = set(question.lower().split())
        return np.array([float(len(q & set(t.lower().split()))) for t in texts])

    def rerank(self, question, passages, keep=None):
        from chatbot.qa.reranker import RerankedPassage, sigmoid

        q = set(question.lower().split())
        out = [RerankedPassage(p.passage_id, p.text, p.title, p.doc_id, p.score, float(len(q & set(p.text.lower().split()))),
                               sigmoid(float(len(q & set(p.text.lower().split()))))) for p in passages]
        out.sort(key=lambda r: (-r.rerank_logit, r.passage_id))
        return out if keep is None else out[:keep]


class StubReader:
    def __init__(self, spans=True):
        self.spans = spans

    def read(self, question, passages):
        from chatbot.qa.reader import Span

        if not self.spans:
            return []
        p = passages[0]
        i = p.text.index("14") if "14" in p.text else 0
        return [Span(p.passage_id, p.text[i:i + 2], i, i + 2, 0.8, 0.01)]


@pytest.fixture(scope="module")
def kb_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("kb_gpu")
    (d / "refund_policy.txt").write_text("Refund Policy\n\nYou can ask for a refund within 14 days of delivery. The money "
                                         "goes back to your card.\n\nRefunds reach your bank in 5 to 7 days.", encoding="utf-8")
    (d / "shipping.txt").write_text("Shipping\n\nDelivery in Egypt takes 2 to 5 days.", encoding="utf-8")
    return d


def _kbqa(cfg: dict, kb_dir: Path, reader: StubReader):
    from chatbot.qa.kb_index import KBIndex
    from chatbot.qa.kb_qa import KBQA
    from chatbot.similarity.text_similarity import SimilarityResources, SimilarityScorer

    c = copy.deepcopy(cfg)
    c["paths"]["kb"] = str(kb_dir)
    scorer = SimilarityScorer(c, sbert=None, kv=None)
    texts = [t for f in kb_dir.glob("*.txt") for t in f.read_text(encoding="utf-8").split("\n\n")]
    scorer.resources = SimilarityResources.fit([scorer.tokenize(t)[0] for t in texts], lsa_components=2)
    index = KBIndex(c, scorer=scorer, kb_dir=kb_dir, intent_docs={}, use_sbert_cache=False)
    return KBQA(c, index, mode="gpu", biencoder=StubEncoder(), reranker=StubReranker(), reader=reader)


def test_kbqa_gpu_reader_answer(cfg: dict, kb_dir: Path) -> None:
    qa = _kbqa(cfg, kb_dir, StubReader())
    assert qa.mode == "gpu"
    ans = qa.answer("how many days do i have for a refund")
    assert ans.method == "reader" and ans.span == "14"
    assert ans.sentences == ["You can ask for a refund within 14 days of delivery."]
    assert ans.text.endswith("Source: Refund Policy") and ans.passage_ids == ["refund_policy#1"]
    top = qa.rerank("how many days do i have for a refund", keep=1)[0]
    assert ans.score == pytest.approx(round(0.5 * 0.8 + 0.5 * top.rerank_prob, 4))
    ranked = qa.gpu_ranked_ids("delivery egypt days")
    assert sorted(ranked) == sorted(qa.index.passages) and ranked[0] == "shipping#1"


def test_kbqa_gpu_falls_back_to_sentence_ranking(cfg: dict, kb_dir: Path) -> None:
    qa = _kbqa(cfg, kb_dir, StubReader(spans=False))
    qa.params["min_answer_score"] = 0.0
    ans = qa.answer("how long does delivery in egypt take")
    assert ans is not None and ans.method == "sentence_ranking"
    assert ans.sentences[0] == "Delivery in Egypt takes 2 to 5 days."


def test_kbqa_auto_mode_stays_on_cpu_without_finetuned_biencoder(cfg: dict, kb_dir: Path, monkeypatch) -> None:
    from chatbot import hw
    from chatbot.qa.kb_index import KBIndex
    from chatbot.qa.kb_qa import KBQA

    monkeypatch.setattr(hw, "cuda_available", lambda: True)
    c = copy.deepcopy(cfg)
    c["paths"]["models"] = str(kb_dir / "no_models")
    index = _kbqa(cfg, kb_dir, StubReader()).index
    assert KBQA(c, index, mode="auto").mode == "cpu"
    c["hardware"]["profile"] = "cpu"
    assert KBQA(c, index, mode="auto").mode == "cpu"
    assert isinstance(index, KBIndex)


def test_kbqa_gpu_load_failure_falls_back(cfg: dict, kb_dir: Path) -> None:
    from chatbot.qa.kb_qa import KBQA

    class Broken:
        def encode(self, texts):
            raise RuntimeError("CUDA error")

    index = _kbqa(cfg, kb_dir, StubReader()).index
    index.biencoder = None
    qa = KBQA(cfg | {"paths": {**cfg["paths"], "kb": str(kb_dir)}}, index, mode="gpu", biencoder=Broken())
    assert qa.mode == "cpu"


def test_train_all_has_pg3_steps() -> None:
    spec = importlib.util.spec_from_file_location("train_all", Path(__file__).resolve().parents[1] / "scripts" / "train_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    steps = list(mod.STEPS)
    assert steps.index("joint") < steps.index("biencoder") < steps.index("reranker") < steps.index("kb_qa_gpu") \
        < steps.index("ensemble_gpu")
    assert mod.E5_GPU_TARGETS == {"mrr": 0.90, "recall_at_3": 0.95}


# --- trained models (E5 GPU targets) --------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_e5_gpu_floor() -> None:
    """Regression floor. The spec targets (MRR >= 0.90, R@3 >= 0.95) are NOT met on the 30 test questions
    (0.828 / 0.900, DECISIONS D-057); reports/kb_qa_eval_gpu.json records them as FAIL."""
    from chatbot.config import get_path

    path = get_path("reports") / "kb_qa_eval_gpu.json"
    if not path.exists():
        pytest.skip("run python scripts/train_all.py --profile gpu --only biencoder reranker kb_qa_gpu")
    m = json.loads(path.read_text(encoding="utf-8"))["heldout"]["metrics"]
    assert m["mrr"] >= 0.80 and m["recall_at_3"] >= 0.85


def test_mined_kb_triplets_use_top_wrong_passages() -> None:
    from chatbot.qa.biencoder import mined_kb_triplets

    class Enc:
        def encode(self, texts):
            return np.vstack([[float("refund" in t.lower()), float("days" in t.lower()), 1e-3] for t in texts])

    qs = [{"question": "refund days", "paragraph_id": "refund_policy#2"}]
    rows = mined_kb_triplets(qs, PASSAGES, Enc(), n_negatives=2)
    assert len(rows) == 2 and all(p == PASSAGES["refund_policy#2"].text for _, p, _ in rows)
    assert rows[0][2] == PASSAGES["refund_policy#1"].text            # the closest wrong passage comes first
    assert PASSAGES["refund_policy#2"].text not in [n for _, _, n in rows]


def test_selection_split_is_the_kb_training_holdout() -> None:
    from chatbot.qa.biencoder import load_kb_train_questions, selection_split

    cfg = copy.deepcopy(load_config())
    train, hold = selection_split(cfg)
    assert len(train) + len(hold) == len(load_kb_train_questions(cfg)) and len(hold) == 50
    assert not {q["question"] for q in train} & {q["question"] for q in hold}


def test_eval_questions_are_refused_for_training_and_tuning() -> None:
    from chatbot.evaluation.eval_qa import assert_no_eval_questions, load_kb_eval

    cfg = load_config()
    eval_q = load_kb_eval(cfg)[0]
    assert_no_eval_questions([{"question": "How do I reset my password?", "paragraph_id": "x#1"}], cfg)
    for text in (eval_q["question"], eval_q["question"].upper() + "  ", eval_q["question"].rstrip("?") + " ?"):
        with pytest.raises(ValueError, match="evaluation question"):
            assert_no_eval_questions([{"question": text, "paragraph_id": "x#1"}], cfg)


def test_fuse_orders_by_mixed_score() -> None:
    from chatbot.qa.reranker import RerankedPassage, fuse

    rr = [RerankedPassage("a", "", "", "", first_stage_score=0.9, rerank_logit=-1.0, rerank_prob=0.27),
          RerankedPassage("b", "", "", "", first_stage_score=0.1, rerank_logit=2.0, rerank_prob=0.88)]
    assert [r.passage_id for r in fuse(list(rr), 1.0)] == ["b", "a"]            # plain re-ranking
    assert [r.passage_id for r in fuse(list(rr), 0.0)] == ["a", "b"]            # first stage only
    mixed = fuse(list(rr), 0.5)
    assert mixed[0].passage_id == "a" and mixed[0].score == pytest.approx(0.5 * 0.27 + 0.5 * 1.0)


def test_tune_kb_retrieval_on_stub_pipeline(cfg: dict, kb_dir: Path) -> None:
    from chatbot.qa.kb_qa import tune_kb_retrieval

    qa = _kbqa(cfg, kb_dir, StubReader())
    qs = [{"question": "delivery egypt days", "paragraph_id": "shipping#1"},
          {"question": "how many days for a refund", "paragraph_id": "refund_policy#1"}]
    best, rows = tune_kb_retrieval(qa, qs, [0.0, 0.5, 1.0], [0.0, 1.0], default_w=0.5)
    assert len(rows) == 6 and best in rows
    assert best["mrr"] == max(r["mrr"] for r in rows)
