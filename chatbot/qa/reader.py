"""Extractive span reader (RoBERTa-base fine-tuned on SQuAD 2.0) for KB answers (GPU profile).

Course topic: Question Answering — the Answer Extraction module with a
machine-reading model: a Transformer reads ``question </s></s> passage`` and
predicts, for every passage token, the probability that the answer STARTS and
ENDS there. SQuAD 2.0 models can also answer "no answer": the start/end on the
first token (``<s>``) is the null answer. Spec §18.8 ``qa/reader.py``.

Decoding (what the removed transformers ``question-answering`` pipeline did,
written out): long passages are split into windows of ``max_seq_len`` tokens
with ``doc_stride`` overlap; in each window the start / end logits of the
passage tokens (plus ``<s>``) get a softmax; a span (i, j) scores
``p_start(i) * p_end(j)`` with ``i <= j < i + max_answer_len``; the null score
is ``p_start(<s>) * p_end(<s>)``. A window's span is kept only if it beats the
null score (``handle_impossible_answer``) and reaches ``min_span_score``.

The readable answer is never a bare fragment: :func:`span_sentences` returns
the full sentence(s) of the passage that contain the span.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {"model": "deepset/roberta-base-squad2", "max_seq_len": 384, "doc_stride": 128,
                            "min_span_score": 0.25, "top_k_passages": 3, "max_answer_len": 40}


def hyper_parameters(cfg: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULTS, **cfg.get("gpu", {}).get("reader", {})}


@dataclass
class Span:
    passage_id: str
    text: str
    start: int            # character offsets in the passage
    end: int
    score: float          # p_start * p_end
    null_score: float


def sentence_offsets(text: str) -> list[tuple[int, int]]:
    """Character spans of the passage's sentences (``split_sentences`` order)."""
    from chatbot.qa.kb_docs import split_sentences

    out, pos = [], 0
    for sent in split_sentences(text):
        start = text.find(sent, pos)
        if start < 0:
            continue
        out.append((start, start + len(sent)))
        pos = start + len(sent)
    return out


def span_sentences(text: str, start: int, end: int) -> list[str]:
    """The full sentence(s) of ``text`` that overlap the character span [start, end)."""
    spans = sentence_offsets(text)
    hit = [text[s:e] for s, e in spans if s < end and e > start]
    return hit or [text[start:end]]


def best_span_in_window(start_logits: np.ndarray, end_logits: np.ndarray, context_mask: np.ndarray,
                        max_answer_len: int) -> tuple[int, int, float, float]:
    """(start token, end token, span score, null score) of one window; (-1, -1, 0, null) when no span.

    ``context_mask`` marks the passage tokens; index 0 (``<s>``) is the null answer.
    """
    keep = context_mask.copy()
    keep[0] = True
    s = np.where(keep, start_logits, -np.inf)
    e = np.where(keep, end_logits, -np.inf)
    ps = np.exp(s - s.max())
    ps /= ps.sum()
    pe = np.exp(e - e.max())
    pe /= pe.sum()
    null = float(ps[0] * pe[0])
    idx = np.flatnonzero(context_mask)
    if idx.size == 0:
        return -1, -1, 0.0, null
    scores = np.outer(ps[idx], pe[idx])
    pos = np.arange(idx.size)
    valid = (pos[None, :] >= pos[:, None]) & (idx[None, :] - idx[:, None] < max_answer_len)
    scores = np.where(valid, scores, 0.0)
    i, j = np.unravel_index(int(np.argmax(scores)), scores.shape)
    return int(idx[i]), int(idx[j]), float(scores[i, j]), null


class SpanReader:
    """``AutoModelForQuestionAnswering`` (SQuAD 2.0) with window decoding (see module docstring)."""

    def __init__(self, cfg: dict[str, Any] | None = None, path: str | Path | None = None,
                 device: str | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self.hp = hyper_parameters(cfg)
        self.path = str(path) if path is not None else str(self.hp["model"])
        self._device = device
        self._model: Any = None
        self._tokenizer: Any = None

    @property
    def device(self) -> str:
        if self._device is None:
            from chatbot.hw import get_device

            self._device = str(get_device(self.cfg))
        return self._device

    def _load(self) -> None:
        if self._model is None:
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer

            from chatbot.nlu.intent_hf import from_pretrained

            self._tokenizer = from_pretrained(AutoTokenizer, self.path)
            self._model = from_pretrained(AutoModelForQuestionAnswering, self.path).to(self.device).eval()

    def best_span(self, question: str, passage_id: str, context: str) -> Span | None:
        """The best non-null span of ``context`` (None when every window prefers "no answer")."""
        import torch

        from chatbot import hw

        self._load()
        enc = self._tokenizer(question, context, truncation="only_second", max_length=int(self.hp["max_seq_len"]),
                              stride=int(self.hp["doc_stride"]), return_overflowing_tokens=True,
                              return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping").numpy()
        seq_ids = [enc.sequence_ids(i) for i in range(offsets.shape[0])]
        enc.pop("overflow_to_sample_mapping", None)
        inputs = {k: v.to(self.device) for k, v in enc.items()}
        amp = hw.get_amp_dtype(self.cfg, torch.device(self.device))
        with torch.inference_mode(), hw.autocast_ctx(torch.device(self.device), amp):
            out = self._model(**inputs)
        starts = out.start_logits.float().cpu().numpy()
        ends = out.end_logits.float().cpu().numpy()
        best: Span | None = None
        for w in range(starts.shape[0]):
            mask = np.array([sid == 1 for sid in seq_ids[w]])
            i, j, score, null = best_span_in_window(starts[w], ends[w], mask, int(self.hp["max_answer_len"]))
            if i < 0 or score <= null:
                continue
            a, b = int(offsets[w][i][0]), int(offsets[w][j][1])
            if b <= a or (best is not None and score <= best.score):
                continue
            best = Span(passage_id, context[a:b], a, b, score, null)
        return best

    def read(self, question: str, passages: Sequence[Any]) -> list[Span]:
        """Best span per passage (objects with ``passage_id`` and ``text``); weak / null spans dropped; best first."""
        spans = []
        for p in passages:
            sp = self.best_span(question, p.passage_id, p.text)
            if sp is not None and sp.score >= float(self.hp["min_span_score"]):
                spans.append(sp)
        return sorted(spans, key=lambda s: -s.score)

    def unload(self) -> None:
        if self._model is not None:
            from chatbot.hw import free_gpu

            self._model = self._tokenizer = None
            free_gpu()
