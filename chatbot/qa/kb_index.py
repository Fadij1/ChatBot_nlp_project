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

            emb = enc.encode_cached(texts, get_path("models", self.cfg) / SBERT_CACHE)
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

    def ranked_ids(self, question: str, intent: str | None = None) -> list[str]:
        return [r.passage_id for r in self.retrieve(question, None, intent)]

    def texts(self) -> Sequence[str]:
        return [p.text for p in self.passages.values()]
