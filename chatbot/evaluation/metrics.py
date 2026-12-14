"""Evaluation metrics implemented without extra libraries.

Course topic: Evaluation of NLP systems — precision, recall, F1 (macro and
entity-level for sequence labelling). Entity-level scoring is written here
instead of using seqeval (golden rule R1).

An entity is a maximal BIO span ``(type, start, end)``; a prediction counts
only if type and both boundaries match exactly (CoNLL-style). An ``I-x`` tag
that does not continue a span of type ``x`` starts a new span (lenient
decoding, as in conlleval). Later phases add MRR, P@k, QWK, MAE and Pearson.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

Span = tuple[str, int, int]


@dataclass(frozen=True)
class PRF:
    """Precision, recall, F1 and support (number of gold items)."""

    precision: float
    recall: float
    f1: float
    support: int


def _prf(tp: int, n_pred: int, n_gold: int) -> PRF:
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return PRF(precision, recall, f1, n_gold)


def _split_tag(tag: str) -> tuple[str, str]:
    if tag == "O" or not tag:
        return "O", ""
    prefix, _, label = tag.partition("-")
    if prefix not in {"B", "I"} or not label:
        return "O", ""
    return prefix, label


def bio_to_spans(tags: Sequence[str]) -> list[Span]:
    """Decode a BIO tag sequence into ``(type, start, end_exclusive)`` spans."""
    spans: list[Span] = []
    cur_type: str | None = None
    cur_start = 0
    for i, tag in enumerate(tags):
        prefix, label = _split_tag(tag)
        if prefix == "I" and cur_type == label:
            continue
        if cur_type is not None:
            spans.append((cur_type, cur_start, i))
            cur_type = None
        if prefix in {"B", "I"}:
            cur_type, cur_start = label, i
    if cur_type is not None:
        spans.append((cur_type, cur_start, len(tags)))
    return spans


def entity_prf(
    gold: Sequence[Sequence[str]], pred: Sequence[Sequence[str]]
) -> tuple[PRF, dict[str, PRF]]:
    """Micro-averaged entity P/R/F1 over all sentences, plus per-type scores."""
    if len(gold) != len(pred):
        raise ValueError(f"gold has {len(gold)} sequences, pred has {len(pred)}")
    tp: Counter[str] = Counter()
    n_gold: Counter[str] = Counter()
    n_pred: Counter[str] = Counter()
    for g_tags, p_tags in zip(gold, pred):
        if len(g_tags) != len(p_tags):
            raise ValueError("gold and pred sequences differ in length")
        g_spans, p_spans = set(bio_to_spans(g_tags)), set(bio_to_spans(p_tags))
        n_gold.update(s[0] for s in g_spans)
        n_pred.update(s[0] for s in p_spans)
        tp.update(s[0] for s in g_spans & p_spans)
    per_type = {t: _prf(tp[t], n_pred[t], n_gold[t]) for t in sorted(set(n_gold) | set(n_pred))}
    overall = _prf(sum(tp.values()), sum(n_pred.values()), sum(n_gold.values()))
    return overall, per_type


def token_accuracy(gold: Sequence[Sequence[str]], pred: Sequence[Sequence[str]]) -> float:
    """Fraction of tokens whose tag is predicted exactly."""
    total = correct = 0
    for g_tags, p_tags in zip(gold, pred):
        total += len(g_tags)
        correct += sum(g == p for g, p in zip(g_tags, p_tags))
    return correct / total if total else 0.0
