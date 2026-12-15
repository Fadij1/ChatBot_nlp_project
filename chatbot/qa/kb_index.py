"""Passage Retrieval Module of the KB question-answering system.

Course topic: Question Answering — passage retrieval: index the document
collection as passages, select candidate documents with TF-IDF (vector-space
model), then rank the candidate passages with the combined text-similarity
score (§7.7) plus answer-hint boosts. Spec §7.8 ``kb_index.py``.

Indexing: every KB paragraph is a passage ``"<doc_id>#<n>"`` with its text,
lemmas and the analysed vectors of :class:`SimilarityScorer` (TF-IDF, LSA,
word2vec). Passage SBERT embeddings are cached in ``models/kb_sbert.npy``
(invalidated when the passages or the model change).

``retrieve(qa, k)``:

1. candidate documents: the top ``kb_qa.candidate_docs`` (20) documents by
   TF-IDF cosine of the question with the whole document (all 12 KB documents
   today, so paraphrases that share no word with their document are not lost);
2. every passage of those documents gets ``SimilarityScorer.score(question,
   passage)``
   + ``intent_boost`` (0.10) if its document is in
   ``company_info.intent_to_kb_docs[intent]``
   + ``keyword_boost`` (0.05) x the fraction of the question's FOCUS keywords
   (the words of its focus noun chunk, :mod:`question_analysis`) found among
   the passage lemmas; no focus -> no boost. (Using all keywords instead was
   worse in 5-fold cross-validation on the 50 fit questions: MRR 0.797 vs
   0.817, DECISIONS D-049.)

GPU profile (spec §18.7) — hybrid first stage, :meth:`KBIndex.hybrid`:
``score = w * cosine(bi-encoder) + (1 - w) * minmax(TF-IDF cosine)`` over all
passages, with the fine-tuned MPNet bi-encoder (:mod:`chatbot.qa.biencoder`)
and ``w`` tuned on the KB training hold-out (:func:`tune_hybrid_weight`,
stored in ``models/biencoder/hybrid.json``); the top ``rerank_top_n`` (20)
go to the cross-encoder.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from chatbot.qa.kb_docs import KBParagraph, all_paragraphs, load_kb
from chatbot.qa.question_analysis import QuestionAnalysis, analyze

logger = logging.getLogger(__name__)

SBERT_CACHE = "kb_sbert.npy"
BIENCODER_SIM_CACHE = "kb_biencoder_sim.npy"
HYBRID_FILE = "hybrid.json"
DEFAULTS: dict[str, Any] = {"candidate_docs": 20, "intent_boost": 0.10, "keyword_boost": 0.05}


@dataclass
class RetrievedPassage:
    passage_id: str
    score: float
    similarity: float
    doc_id: str
    title: str
    text: str


class KBIndex:
    """Passages of ``data/kb`` + the similarity scorer used to rank them."""

    def __init__(self, cfg: dict[str, Any] | None = None, scorer: Any = None, kb_dir: Any = None,
                 intent_docs: dict[str, list[str]] | None = None, use_sbert_cache: bool = True) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self.params = {**DEFAULTS, **cfg.get("kb_qa", {})}
        if scorer is None:
            from chatbot.similarity.text_similarity import SimilarityScorer

            scorer = SimilarityScorer.load(cfg)
        self.scorer = scorer
        self.docs = load_kb(kb_dir)
        self.passages: dict[str, KBParagraph] = all_paragraphs(self.docs)
        self.doc_texts = {d.doc_id: f"{d.title}. {d.text}" for d in self.docs.values()}
        if intent_docs is None:
            from chatbot.config import load_company_info

            intent_docs = load_company_info().get("intent_to_kb_docs", {})
        self.intent_docs = intent_docs
        self.pids: list[str] = list(self.passages)
        self.biencoder: Any = None
        self.dense_emb: np.ndarray | None = None
        self.hybrid_weight: float = load_hybrid_weight(cfg)
        self._index(use_sbert_cache)

    def _index(self, use_cache: bool) -> None:
        texts = [p.text for p in self.passages.values()]
        for t in [*texts, *self.doc_texts.values()]:
            self.scorer.analyze(t)
        enc = self.scorer.sbert
        if enc is None:
            return
        if use_cache:
            from chatbot.config import get_path

            cache = SBERT_CACHE if type(enc).__name__ == "SBERTEncoder" else BIENCODER_SIM_CACHE
            emb = enc.encode_cached(texts, get_path("models", self.cfg) / cache)
            self.scorer.set_sbert(texts, emb)
        else:
            self.scorer.precompute(texts)
        logger.info("KB index: %d documents, %d passages", len(self.docs), len(self.passages))

    def passage(self, passage_id: str) -> KBParagraph:
        return self.passages[passage_id]

    def _lemmas(self, passage_id: str) -> set[str]:
        return {lem.lower() for lem in self.scorer.analyze(self.passages[passage_id].text).lemmas}

    def candidate_docs(self, question: str) -> list[str]:
        """Top documents by TF-IDF cosine with the question (spec: candidate document selection)."""
        doc_ids = list(self.doc_texts)
        feats = self.scorer.feature_matrix(question, [self.doc_texts[d] for d in doc_ids], only=("tfidf",))
        order = np.argsort(-feats[:, 2], kind="stable")
        return [doc_ids[i] for i in order[: int(self.params["candidate_docs"])]]

    def retrieve(self, qa: QuestionAnalysis | str, k: int | None = None, intent: str | None = None) -> list[RetrievedPassage]:
        """The ``k`` best passages (all candidates when ``k`` is None), best first."""
        if isinstance(qa, str):
            qa = analyze(qa, intent=intent, preprocessor=self.scorer.preprocessor)
        intent = intent or qa.intent_hint
        docs = set(self.candidate_docs(qa.text))
        pids = [pid for pid, p in self.passages.items() if p.doc_id in docs]
        sims = self.scorer.score_many(qa.text, [self.passages[p].text for p in pids])
        boosted_docs = set(self.intent_docs.get(intent or "", []))
        keywords = set((qa.focus or "").split())
        out: list[RetrievedPassage] = []
        for pid, sim in zip(pids, sims):
            p = self.passages[pid]
            score = float(sim)
            if p.doc_id in boosted_docs:
                score += float(self.params["intent_boost"])
            if keywords:
                score += float(self.params["keyword_boost"]) * len(keywords & self._lemmas(pid)) / len(keywords)
            out.append(RetrievedPassage(pid, score, float(sim), p.doc_id, p.title, p.text))
        out.sort(key=lambda r: (-r.score, r.passage_id))
        return out if k is None else out[:k]

    # --- GPU profile: dense + hybrid first stage (spec §18.7) ---------------------------------
    def attach_dense(self, biencoder: Any) -> "KBIndex":
        """Encode every passage with ``biencoder`` (enables :meth:`dense_scores` / :meth:`hybrid`)."""
        self.biencoder = biencoder
        self.pids = list(self.passages)
        self.dense_emb = biencoder.encode([self.passages[p].text for p in self.pids])
        return self


    def dense_scores(self, question: str) -> np.ndarray:
        """Bi-encoder cosine of the question with every passage (``self.pids`` order)."""
        if self.biencoder is None or self.dense_emb is None:
            raise RuntimeError("no bi-encoder attached (KBIndex.attach_dense)")
        return self.dense_emb @ self.biencoder.encode([question])[0]


    def tfidf_scores(self, question: str) -> np.ndarray:
        return self.scorer.feature_matrix(question, [self.passages[p].text for p in self.pids], only=("tfidf",))[:, 2]


    def hybrid(self, question: str, k: int | None = None, w: float | None = None) -> list[RetrievedPassage]:
        """Passages by hybrid score, best first (all when ``k`` is None)."""
        w = self.hybrid_weight if w is None else w
        dense = self.dense_scores(question)
        tfidf = self.tfidf_scores(question) if w < 1.0 else np.zeros(len(self.pids))
        scores = hybrid_scores(dense, tfidf, w)
        order = sorted(range(len(self.pids)), key=lambda i: (-scores[i], self.pids[i]))
        out = []
        for i in order[: k if k is not None else len(order)]:
            p = self.passages[self.pids[i]]
            out.append(RetrievedPassage(p.paragraph_id, float(scores[i]), float(dense[i]), p.doc_id, p.title, p.text))
        return out

    def ranked_ids(self, question: str, intent: str | None = None) -> list[str]:
        return [r.passage_id for r in self.retrieve(question, None, intent)]

    def texts(self) -> Sequence[str]:
        return [p.text for p in self.passages.values()]


# --- GPU profile helpers ----------------------------------------------------------------------

def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    span = float(x.max() - x.min()) if x.size else 0.0
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


def hybrid_scores(dense: np.ndarray, tfidf: np.ndarray, w: float) -> np.ndarray:
    """``w * dense cosine + (1 - w) * minmax(TF-IDF cosine)``."""
    return w * np.asarray(dense, dtype=np.float64) + (1.0 - w) * minmax(tfidf)


def load_hybrid_weight(cfg: dict[str, Any]) -> float:
    """The tuned dense weight (``models/biencoder/hybrid.json``), else ``gpu.biencoder.hybrid_weight_dense``."""
    from chatbot.qa.biencoder import biencoder_dir
    from chatbot.utils.io import read_json

    path = biencoder_dir(cfg) / HYBRID_FILE
    if path.exists():
        return float(read_json(path)["weight"])
    return float(cfg.get("gpu", {}).get("biencoder", {}).get("hybrid_weight_dense", 0.7))


def tune_hybrid_weight(index: KBIndex, questions: Sequence[dict[str, Any]], default: float = 0.7,
                       grid: Sequence[float] | None = None) -> tuple[float, list[dict[str, float]]]:
    """Dense weight with the best MRR on ``questions`` (KB training hold-out); ties -> closest to ``default``."""
    grid = list(grid) if grid is not None else [round(x, 2) for x in np.arange(0.0, 1.0001, 0.1)]
    cache = [(index.dense_scores(q["question"]), index.tfidf_scores(q["question"]), index.pids.index(q["paragraph_id"]))
             for q in questions]
    table = []
    for w in grid:
        rr = []
        for dense, tfidf, gold in cache:
            sc = hybrid_scores(dense, tfidf, w)
            rr.append(1.0 / (int((sc > sc[gold]).sum()) + 1))
        table.append({"weight": float(w), "mrr": round(float(np.mean(rr)), 5)})
    best = max(table, key=lambda r: (r["mrr"], -abs(r["weight"] - default)))
    return best["weight"], table
