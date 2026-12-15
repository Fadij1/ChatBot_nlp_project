"""E4 (text similarity) and E5 (KB question answering) evaluation.

Course topic: Evaluation — grading by similarity (Pearson correlation, MAE,
Quadratic Weighted Kappa, as in the Short Answer Grading lecture) and QA
evaluation (passage retrieval Precision@1, Recall@3, Mean Reciprocal Rank;
answer-sentence accuracy and ROUGE-L). Spec §7.7, §9 E4 / E5.

Data: ``data/eval/kb_qa_eval.json`` (80 hand-written questions). The 50
``fit`` questions may only fit the similarity weights and the 1-5 scaling;
the 30 ``heldout`` questions are the reported test set.

* E4: for every question, ``score(question, gold paragraph)`` against the
  human ``relevance_score``: Pearson r; MAE after a linear map of the score to
  1-5 (least squares on the FIT questions, clipped to [1, 5]); QWK after
  rounding that mapped score to an integer 1-5. Ablation: every similarity
  type alone vs the combinations.
* E5: the rank of the gold paragraph among all passages (P@1, R@3, MRR),
  exact-sentence accuracy@1 of the best answer sentence, ROUGE-L F1 of the
  answer (sentences only) vs ``answer_sentence``.
"""

from __future__ import annotations

import random
import re
from typing import Any, Sequence

import numpy as np

from chatbot.similarity.text_similarity import FEATURES


def load_kb_eval(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    from chatbot.config import get_path
    from chatbot.utils.io import read_json

    return list(read_json(get_path("eval", cfg) / "kb_qa_eval.json")["questions"])


def _norm_question(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).lower()).split())


def assert_no_eval_questions(questions: Sequence[dict[str, Any]], cfg: dict[str, Any] | None = None,
                             what: str = "training / tuning") -> None:
    """Refuse any question of ``data/eval/kb_qa_eval.json`` in ``questions`` (normalized-text match).

    The evaluation questions are never used to train, select or tune a model (spec §6.7); the only
    exception is the CPU similarity-weight fit on the 50 ``fit`` questions (spec §7.7), which does not
    call this guard.
    """
    eval_texts = {_norm_question(q["question"]) for q in load_kb_eval(cfg)}
    leaked = [q["question"] for q in questions if _norm_question(q["question"]) in eval_texts]
    if leaked:
        raise ValueError(f"{len(leaked)} evaluation question(s) in the {what} data, e.g. {leaked[0]!r}")


def split_questions(questions: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(fit, heldout) questions."""
    return [q for q in questions if q.get("split") == "fit"], [q for q in questions if q.get("split") == "heldout"]


# --- metrics ---------------------------------------------------------------------------------

def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def fit_linear_scale(scores: Sequence[float], targets: Sequence[float]) -> tuple[float, float]:
    """Least-squares ``target ~ a * score + b`` (a = 0, b = mean when the scores are constant)."""
    s, t = np.asarray(scores, dtype=float), np.asarray(targets, dtype=float)
    if len(s) < 2 or s.std() == 0:
        return 0.0, float(t.mean()) if len(t) else 3.0
    a, b = np.polyfit(s, t, 1)
    return float(a), float(b)


def apply_scale(scores: Sequence[float], ab: tuple[float, float], low: float = 1.0, high: float = 5.0) -> np.ndarray:
    return np.clip(ab[0] * np.asarray(scores, dtype=float) + ab[1], low, high)


def grading_metrics(fit_scores: Sequence[float], fit_gold: Sequence[float], scores: Sequence[float],
                    gold: Sequence[float]) -> dict[str, float]:
    """Pearson r, MAE (scaled to 1-5 with the fit-split map) and QWK (rounded) on the test scores."""
    from sklearn.metrics import cohen_kappa_score

    ab = fit_linear_scale(fit_scores, fit_gold)
    scaled = apply_scale(scores, ab)
    gold_arr = np.asarray(gold, dtype=float)
    rounded = np.clip(np.rint(scaled), 1, 5).astype(int)
    qwk = cohen_kappa_score(gold_arr.astype(int), rounded, weights="quadratic", labels=[1, 2, 3, 4, 5])
    return {"pearson": round(pearson(scores, gold), 4), "mae": round(float(np.abs(scaled - gold_arr).mean()), 4),
            "qwk": round(float(np.nan_to_num(qwk)), 4), "scale_a": round(ab[0], 4), "scale_b": round(ab[1], 4)}


def retrieval_metrics(ranks: Sequence[int | None]) -> dict[str, float]:
    """P@1, R@3 and MRR from 1-based ranks of the gold passage (None = not retrieved)."""
    n = max(1, len(ranks))
    return {"precision_at_1": round(sum(r == 1 for r in ranks) / n, 4),
            "recall_at_3": round(sum(r is not None and r <= 3 for r in ranks) / n, 4),
            "mrr": round(sum(1.0 / r for r in ranks if r) / n, 4)}


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 (``rouge_score`` package, stemming on)."""
    if not prediction.strip() or not reference.strip():
        return 0.0
    import logging

    from rouge_score import rouge_scorer

    logging.getLogger("absl").setLevel(logging.WARNING)      # "Using default tokenizer." on every call
    return float(rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True).score(reference, prediction)["rougeL"].fmeasure)


def _same_sentence(a: str, b: str) -> bool:
    return " ".join(a.split()).strip().lower() == " ".join(b.split()).strip().lower()


# --- weight-learning pairs ---------------------------------------------------------------------

def weight_pairs(questions: Sequence[dict[str, Any]], passages: dict[str, str], n_negative: int = 3,
                 seed: int = 42) -> tuple[list[tuple[str, str]], list[int]]:
    """(question, gold paragraph) = 1 and (question, ``n_negative`` random other paragraphs) = 0 (spec §7.7)."""
    rng = random.Random(seed)
    ids = sorted(passages)
    pairs: list[tuple[str, str]] = []
    labels: list[int] = []
    for q in questions:
        pairs.append((q["question"], passages[q["paragraph_id"]]))
        labels.append(1)
        for pid in rng.sample([i for i in ids if i != q["paragraph_id"]], n_negative):
            pairs.append((q["question"], passages[pid]))
            labels.append(0)
    return pairs, labels


# --- E4 --------------------------------------------------------------------------------------

def evaluate_similarity(scorer: Any, fit_qs: Sequence[dict[str, Any]], test_qs: Sequence[dict[str, Any]],
                        passages: dict[str, str], config_weights: dict[str, float] | None = None) -> dict[str, Any]:
    """E4 on ``test_qs`` for the combined score and every single feature (ablation)."""
    def feats(qs: Sequence[dict[str, Any]]) -> np.ndarray:
        return np.vstack([scorer.feature_matrix(q["question"], [passages[q["paragraph_id"]]]) for q in qs])

    f_fit, f_test = feats(fit_qs), feats(test_qs)
    g_fit = [float(q["relevance_score"]) for q in fit_qs]
    g_test = [float(q["relevance_score"]) for q in test_qs]
    rows: list[dict[str, Any]] = []
    variants: dict[str, np.ndarray] = {}
    if config_weights is not None:
        w = np.array([config_weights[f] for f in FEATURES])
        variants["combined (config weights)"] = w
    variants["combined (learned weights)" if scorer.learned else "combined"] = np.array(
        [scorer.effective_weights()[f] for f in FEATURES])
    for name, w in variants.items():
        rows.append({"measure": name, **grading_metrics(f_fit @ w, g_fit, f_test @ w, g_test)})
    for j, f in enumerate(FEATURES):
        rows.append({"measure": f, **grading_metrics(f_fit[:, j], g_fit, f_test[:, j], g_test)})
    return {"n_fit": len(fit_qs), "n_test": len(test_qs), "rows": rows,
            "relevance_distribution": {str(k): int(sum(1 for g in g_test if g == k)) for k in range(1, 6)}}


def ablation_retrieval(scorer: Any, test_qs: Sequence[dict[str, Any]], passages: dict[str, str]) -> list[dict[str, Any]]:
    """MRR / P@1 / R@3 when passages are ranked by one similarity feature alone (no boosts)."""
    ids = sorted(passages)
    texts = [passages[i] for i in ids]
    per_feature: dict[str, list[int]] = {f: [] for f in FEATURES}
    combined: list[int] = []
    for q in test_qs:
        m = scorer.feature_matrix(q["question"], texts)
        gold = ids.index(q["paragraph_id"])
        for j, f in enumerate(FEATURES):
            per_feature[f].append(int((m[:, j] > m[gold, j]).sum()) + 1)
        comb = scorer.combine(m)
        combined.append(int((comb > comb[gold]).sum()) + 1)
    rows = [{"measure": "combined (no boosts)", **retrieval_metrics(combined)}]
    rows += [{"measure": f, **retrieval_metrics(r)} for f, r in per_feature.items()]
    return rows


# --- E5 ----------------------------------------------------------------------------------------

def evaluate_kb_qa(kbqa: Any, questions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """E5 metrics + one row per question."""
    ranks: list[int | None] = []
    rows: list[dict[str, Any]] = []
    for q in questions:
        analysis = kbqa.analyze(q["question"])
        ranked = [r.passage_id for r in kbqa.index.retrieve(analysis, None)]
        rank = ranked.index(q["paragraph_id"]) + 1 if q["paragraph_id"] in ranked else None
        ranks.append(rank)
        sentences = kbqa.rank_sentences(q["question"], qa=analysis)
        top = sentences[0].text if sentences else ""
        ans = kbqa.answer(q["question"])
        answer_text = ans.answer_only if ans else ""
        rows.append({"id": q["id"], "split": q.get("split"), "question": q["question"], "gold_paragraph": q["paragraph_id"],
                     "rank": rank, "top_passage": ranked[0] if ranked else None, "qclass": analysis.qclass,
                     "top_sentence_correct": _same_sentence(top, q["answer_sentence"]),
                     "answered": ans is not None, "answer_score": ans.score if ans else None,
                     "rouge_l": round(rouge_l(answer_text, q["answer_sentence"]), 4),
                     "rouge_l_top_sentence": round(rouge_l(top, q["answer_sentence"]), 4)})
    n = max(1, len(rows))
    metrics = {**retrieval_metrics(ranks),
               "sentence_accuracy_at_1": round(sum(r["top_sentence_correct"] for r in rows) / n, 4),
               "rouge_l": round(float(np.mean([r["rouge_l"] for r in rows])) if rows else 0.0, 4),
               "rouge_l_top_sentence": round(float(np.mean([r["rouge_l_top_sentence"] for r in rows])) if rows else 0.0, 4),
               "answered_rate": round(sum(r["answered"] for r in rows) / n, 4), "n": len(rows)}
    return {"metrics": metrics, "rows": rows}


# --- E5, GPU profile (spec §9 E5 GPU, §18.7 ablation) ------------------------------------------------------

def _squad_normalize(text: str) -> list[str]:
    import re
    import string

    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return text.split()


def exact_match(prediction: str, reference: str) -> float:
    """SQuAD exact match (lower case, no punctuation / articles / extra spaces)."""
    return float(_squad_normalize(prediction) == _squad_normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD token-level F1."""
    from collections import Counter

    pred, ref = _squad_normalize(prediction), _squad_normalize(reference)
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    p, r = common / len(pred), common / len(ref)
    return 2 * p * r / (p + r)


def ranks_of(ranked_ids: Any, questions: Sequence[dict[str, Any]]) -> list[int | None]:
    """1-based rank of each question's gold paragraph in ``ranked_ids(question)``."""
    out: list[int | None] = []
    for q in questions:
        ids = list(ranked_ids(q["question"]))
        out.append(ids.index(q["paragraph_id"]) + 1 if q["paragraph_id"] in ids else None)
    return out


def dense_ranker(encoder: Any, index: Any) -> Any:
    """``question -> passage ids`` by cosine with ``encoder`` alone (e.g. zero-shot MPNet)."""
    pids = list(index.passages)
    emb = encoder.encode([index.passages[p].text for p in pids])

    def rank(question: str) -> list[str]:
        s = emb @ encoder.encode([question])[0]
        return [pids[i] for i in sorted(range(len(pids)), key=lambda i: (-s[i], pids[i]))]

    return rank


def retrieval_ablation_gpu(kbqa: Any, questions: Sequence[dict[str, Any]], zero_shot: Any = None,
                           cpu_kbqa: Any = None) -> list[dict[str, Any]]:
    """E5 ablation: TF-IDF | zero-shot MPNet | fine-tuned MPNet | hybrid | hybrid + re-ranker (+ fused, + CPU system)."""
    index = kbqa.index
    pids = index.pids

    def by_scores(fn: Any) -> Any:
        return lambda q: [pids[i] for i in sorted(range(len(pids)), key=lambda i, s=fn(q): (-s[i], pids[i]))]

    systems: list[tuple[str, Any]] = [("tfidf", by_scores(index.tfidf_scores))]
    if zero_shot is not None:
        systems.append(("mpnet zero-shot", dense_ranker(zero_shot, index)))
    systems += [("mpnet fine-tuned", by_scores(index.dense_scores)),
                (f"hybrid (w={index.hybrid_weight:g})", lambda q: [r.passage_id for r in index.hybrid(q)]),
                ("hybrid + re-ranker", lambda q: kbqa.gpu_ranked_ids(q, alpha=1.0))]
    alpha = float(getattr(kbqa, "fusion_alpha", 1.0))
    if alpha != 1.0:
        systems.append((f"hybrid + re-ranker, fused (alpha={alpha:g})", kbqa.gpu_ranked_ids))
    if cpu_kbqa is not None:
        systems.append(("CPU system (P6)", lambda q: cpu_kbqa.index.ranked_ids(q)))
    return [{"system": name, **retrieval_metrics(ranks_of(fn, questions))} for name, fn in systems]


def evaluate_kb_qa_gpu(kbqa: Any, questions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """E5 for the GPU pipeline: retrieval after re-ranking + reader answer quality vs ``answer_sentence``."""
    ranks = ranks_of(kbqa.gpu_ranked_ids, questions)
    rows = []
    for q, rank in zip(questions, ranks):
        ans = kbqa.answer(q["question"])
        text = ans.answer_only if ans else ""
        gold = q.get("answer_sentence", "")
        passage = ans.passage_ids[0] if ans and ans.passage_ids else None
        rows.append({"id": q.get("id"), "split": q.get("split"), "question": q["question"], "rank": rank,
                     "method": ans.method if ans else None, "span": ans.span if ans else None,
                     "answer_passage": passage, "passage_correct": passage == q["paragraph_id"],
                     "sentence_correct": bool(gold) and any(_same_sentence(s, gold) for s in (ans.sentences if ans else [])),
                     "exact_match": exact_match(text, gold) if gold else 0.0,
                     "token_f1": round(token_f1(text, gold), 4) if gold else 0.0,
                     "rouge_l": round(rouge_l(text, gold), 4) if gold else 0.0, "score": ans.score if ans else None})
    n = max(1, len(rows))
    mean = lambda k: round(float(np.mean([r[k] for r in rows])) if rows else 0.0, 4)   # noqa: E731
    metrics = {**retrieval_metrics(ranks), "sentence_accuracy": round(sum(r["sentence_correct"] for r in rows) / n, 4),
               "passage_accuracy": round(sum(r["passage_correct"] for r in rows) / n, 4),
               "exact_match": mean("exact_match"), "token_f1": mean("token_f1"), "rouge_l": mean("rouge_l"),
               "reader_rate": round(sum(r["method"] == "reader" for r in rows) / n, 4),
               "answered_rate": round(sum(r["method"] is not None for r in rows) / n, 4), "n": len(rows)}
    return {"metrics": metrics, "rows": rows}
