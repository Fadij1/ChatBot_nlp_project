"""Text similarity: the course taxonomy (string, corpus, knowledge and embedding based) + a learned combination.

Course topic: Text Similarity — the taxonomy of similarity measures and
"Short Answer Grading" (similarity values used as features of an ML
classifier; evaluation with Pearson correlation, MAE and Quadratic Weighted
Kappa). Spec §7.7.

Seven measures, each in [0, 1] (:data:`FEATURES`):

STRING-BASED
* ``char``    — mean of ``1 - Levenshtein(a, b) / max(len)`` and the Jaccard of
  character 3-gram sets (lower-cased, whitespace collapsed). The Levenshtein
  distance is exactly ``nltk.edit_distance`` (unit costs, no transpositions),
  computed with the bit-parallel Myers / Hyyrö algorithm (:func:`levenshtein`)
  because the pure-Python dynamic programme takes ~10 ms per
  question/passage pair (unit-tested to give the same values).
* ``term``    — mean of Jaccard and Dice of the token sets and the cosine of
  the bag-of-words count vectors (``CountVectorizer`` counts).
SEMANTIC — corpus-based
* ``tfidf``   — cosine of TF-IDF vectors (vectorizer fit on the KB passages +
  KB training questions + the TRAIN intent utterances).
* ``lsa``     — cosine in the latent space of a ``TruncatedSVD`` (k = 150) of
  that TF-IDF matrix (Latent Semantic Analysis), clipped at 0.
SEMANTIC — knowledge-based
* ``wordnet`` — for each content noun / verb of ``a``, the best Wu-Palmer
  similarity with any content noun / verb of ``b`` (first 3 synsets of each,
  same part of speech); averaged, then averaged over both directions
  (symmetric). :func:`wup` reproduces ``Synset.wup_similarity`` exactly from
  cached per-synset hypernym distances and depths (NLTK's version recomputes
  them on every call: ~0.3 ms per synset pair); word pairs are memoised.
SEMANTIC — embedding-based
* ``w2v``     — cosine of TF-IDF-weighted mean word2vec vectors (domain
  skip-gram, :mod:`chatbot.representation.sentence_vectors`), clipped at 0.
* ``sbert``   — cosine of Sentence-BERT embeddings (all-MiniLM-L6-v2), clipped at 0;
  on the GPU profile the fine-tuned MPNet bi-encoder of P-G3 (``similarity.gpu_embedding``).
  The CPU baseline steps (``kb_index``, ``similarity``) always use MiniLM.

Tokens come from the project :class:`~chatbot.preprocessing.preprocessor.Preprocessor`
(lemmas minus stopwords = ``content_tokens``; POS from §7.3), so the TF-IDF
corpus can reuse the cached ``data/processed/pre_train.pkl``.

:class:`SimilarityScorer` — ``features(a, b)`` (all 7), ``score(a, b)``
(weighted sum), ``fit_weights(pairs, labels)``: logistic regression on the 7
features; the coefficients, clipped at 0 and normalised to sum 1, become the
weights when ``similarity.learn_weights`` is true (stored in
``models/similarity_weights.json``). Missing resources degrade gracefully
(rule R6): no SBERT or no word2vec -> that feature is 0 and its weight is
spread over the others; no fitted TF-IDF/LSA -> fit on the KB alone.
"""

from __future__ import annotations

import logging
import math
import pickle
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

FEATURES: tuple[str, ...] = ("char", "term", "tfidf", "lsa", "wordnet", "w2v", "sbert")
RESOURCES_FILE = "similarity_resources.pkl"
WEIGHTS_FILE = "similarity_weights.json"
WN_SYNSETS_PER_WORD = 3
_WS_RE = re.compile(r"\s+")
_ROOT = "*ROOT*"


# --- string-based ---------------------------------------------------------------------------

def levenshtein(a: str, b: str) -> int:
    """Levenshtein distance (= ``nltk.edit_distance(a, b)``) with the Myers/Hyyrö bit-vector algorithm."""
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    if m == 0:
        return len(a)
    full = (1 << m) - 1
    last = 1 << (m - 1)
    peq: dict[str, int] = {}
    for i, ch in enumerate(b):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    pv, mv, score = full, 0, m
    for ch in a:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = ((((eq & pv) + pv) & full) ^ pv) | eq
        ph = (mv | ~(xh | pv)) & full
        mh = pv & xh
        if ph & last:
            score += 1
        elif mh & last:
            score -= 1
        ph = ((ph << 1) | 1) & full
        mh = (mh << 1) & full
        pv = (mh | ~(xv | ph)) & full
        mv = ph & xv
    return score


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text.lower()).strip()


def char_ngrams(text: str, n: int = 3) -> set[str]:
    text = _norm(text)
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def jaccard(a: Iterable[Any], b: Iterable[Any]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def dice(a: Iterable[Any], b: Iterable[Any]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return 2 * len(sa & sb) / (len(sa) + len(sb))


def char_similarity(a: str, b: str) -> float:
    """Mean of normalised edit similarity and char-3-gram Jaccard."""
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    edit = 1.0 - levenshtein(na, nb) / max(len(na), len(nb))
    return 0.5 * (edit + jaccard(char_ngrams(na), char_ngrams(nb)))


def bow_cosine(a: Sequence[str], b: Sequence[str]) -> float:
    """Cosine of bag-of-words count vectors (what ``CountVectorizer`` would produce)."""
    ca, cb = Counter(a), Counter(b)
    dot = sum(v * cb[k] for k, v in ca.items() if k in cb)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0


def term_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    """Mean of Jaccard, Dice (token sets) and BoW cosine over content tokens."""
    if not a or not b:
        return 0.0
    return (jaccard(a, b) + dice(a, b) + bow_cosine(a, b)) / 3.0


# --- knowledge-based (WordNet) ------------------------------------------------------------------

@lru_cache(maxsize=None)
def _hyper_info(synset: Any) -> dict[str, tuple[int, int, int, Any]]:
    """Ancestor name -> (shortest distance, min_depth, max_depth, synset), the synset itself included."""
    return {s.name(): (d, s.min_depth(), s.max_depth(), s)
            for s, d in synset._shortest_hypernym_paths(False).items()}


@lru_cache(maxsize=None)
def _distances(synset: Any, simulate_root: bool) -> dict[str, int]:
    if synset == _ROOT:
        return {_ROOT: 0}
    info = _hyper_info(synset)
    d = {k: v[0] for k, v in info.items()}
    if simulate_root:
        d[_ROOT] = max(d.values()) + 1
    return d


@lru_cache(maxsize=500_000)
def _shortest_path(s: Any, other: Any, simulate_root: bool) -> float | None:
    if other != _ROOT and s == other:
        return 0
    d1, d2 = _distances(s, simulate_root), _distances(other, simulate_root)
    best = min((v + d2[k] for k, v in d1.items() if k in d2), default=None)
    return best


@lru_cache(maxsize=1)
def _wordnet_version() -> str:
    from nltk.corpus import wordnet as wn

    return str(wn.get_version())


def _needs_root(synset: Any) -> bool:
    """``Synset._needs_root`` without its per-call read of the corpus version (the slowest part of NLTK's wup)."""
    return synset.pos() != "n" or _wordnet_version() == "1.6"


def wup(s1: Any, s2: Any) -> float | None:
    """Wu-Palmer similarity, identical to ``s1.wup_similarity(s2)`` (simulate_root=True)."""
    need_root = _needs_root(s1) or _needs_root(s2)
    i1, i2 = _hyper_info(s1), _hyper_info(s2)
    cands = {k: i1[k][1] for k in i1.keys() & i2.keys()}
    if need_root:
        cands[_ROOT] = 0
    if not cands:
        return None
    top = max(cands.values())
    lch = sorted(k for k, v in cands.items() if v == top)
    name = s1.name() if s1.name() in lch else lch[0]
    if name == _ROOT:
        subsumer: Any = _ROOT
        depth = 1
    else:
        subsumer = i1[name][3]
        depth = i1[name][2] + 1
    len1 = _shortest_path(s1, subsumer, need_root)
    len2 = _shortest_path(s2, subsumer, need_root)
    if len1 is None or len2 is None:
        return None
    return (2.0 * depth) / (len1 + depth + len2 + depth)


@lru_cache(maxsize=None)
def _synsets(word: str, pos: str) -> tuple[Any, ...]:
    try:
        from nltk.corpus import wordnet as wn

        return tuple(wn.synsets(word, pos=pos)[:WN_SYNSETS_PER_WORD])
    except LookupError:   # WordNet missing -> the feature is 0 (R6)
        return ()


@lru_cache(maxsize=200_000)
def word_wup(w1: str, w2: str, pos: str) -> float:
    """Best Wu-Palmer similarity over the first 3 synsets of two words (same POS); 0 if none."""
    if w1 == w2 and _synsets(w1, pos):
        return 1.0
    best = 0.0
    for s1 in _synsets(w1, pos):
        for s2 in _synsets(w2, pos):
            v = wup(s1, s2)
            if v is not None and v > best:
                best = v
    return best


def _directional_wordnet(a: Sequence[tuple[str, str]], b: Sequence[tuple[str, str]]) -> float:
    scores = []
    for w, pos in a:
        if not _synsets(w, pos):
            continue
        scores.append(max((word_wup(w, v, pos) for v, p in b if p == pos), default=0.0))
    return float(np.mean(scores)) if scores else 0.0


def wordnet_similarity(a: Sequence[tuple[str, str]], b: Sequence[tuple[str, str]]) -> float:
    """Symmetric WordNet similarity of two lists of ``(lemma, wn_pos)`` content nouns/verbs."""
    if not a or not b:
        return 0.0
    return 0.5 * (_directional_wordnet(a, b) + _directional_wordnet(b, a))


# --- text analysis (shared by every measure) ------------------------------------------------------

@dataclass
class AnalyzedText:
    """What the measures need from one text (computed once, cached)."""

    text: str
    content: list[str]                              # lemmas minus stopwords / punctuation
    nouns_verbs: list[tuple[str, str]]              # (lemma, "n" | "v")
    tfidf: Any = None                               # sparse row
    lsa: np.ndarray | None = None
    w2v: np.ndarray | None = None
    sbert: np.ndarray | None = None
    lemmas: list[str] = field(default_factory=list)


def _identity(tokens: Any) -> Any:
    """Analyzer for pre-tokenised input (module level so the vectorizer pickles)."""
    return tokens


class SimilarityResources:
    """Fitted TF-IDF vectorizer + LSA projection (``models/similarity_resources.pkl``)."""

    def __init__(self, vectorizer: Any, svd: Any) -> None:
        self.vectorizer = vectorizer
        self.svd = svd

    @classmethod
    def fit(cls, token_lists: Sequence[Sequence[str]], lsa_components: int = 150, seed: int = 42) -> "SimilarityResources":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(analyzer=_identity, sublinear_tf=True)
        matrix = vectorizer.fit_transform([list(t) for t in token_lists])
        k = max(1, min(int(lsa_components), matrix.shape[1] - 1, matrix.shape[0] - 1))
        svd = TruncatedSVD(n_components=k, random_state=seed).fit(matrix)
        logger.info("Similarity resources: %d docs, %d terms, LSA k=%d (%.1f%% variance)", matrix.shape[0],
                    matrix.shape[1], k, 100 * float(svd.explained_variance_ratio_.sum()))
        return cls(vectorizer, svd)

    @property
    def idf(self) -> dict[str, float]:
        from chatbot.representation.sentence_vectors import idf_from_vectorizer

        return idf_from_vectorizer(self.vectorizer)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump({"vectorizer": self.vectorizer, "svd": self.svd}, fh)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SimilarityResources":
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        return cls(obj["vectorizer"], obj["svd"])


def _cos_rows(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    w = {f: max(0.0, float(weights.get(f, 0.0))) for f in FEATURES}
    total = sum(w.values())
    return {f: v / total for f, v in w.items()} if total > 0 else {f: 1.0 / len(FEATURES) for f in FEATURES}


class SimilarityScorer:
    """All seven similarity measures and their weighted combination (see module docstring)."""

    def __init__(self, cfg: dict[str, Any] | None = None, resources: SimilarityResources | None = None,
                 preprocessor: Any = None, sbert: Any = "auto", kv: Any = "auto",
                 weights: dict[str, float] | None = None, embedding: str = "auto") -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        sc = cfg.get("similarity", {})
        self.resources = resources
        self._pre = preprocessor
        self._sbert = sbert
        self._kv = kv
        self.embedding = embedding             # "auto" (GPU profile -> bi-encoder), "sbert" or "biencoder"
        self.config_weights = normalize_weights(sc.get("weights", {f: 1.0 for f in FEATURES}))
        self.weights = normalize_weights(weights) if weights is not None else dict(self.config_weights)
        self.learned = False
        self.fit_info: dict[str, Any] = {}
        self._cache: dict[str, AnalyzedText] = {}
        self._idf: dict[str, float] | None = None

    # --- loading -------------------------------------------------------------------------
    @classmethod
    def load(cls, cfg: dict[str, Any] | None = None, **kwargs: Any) -> "SimilarityScorer":
        """Scorer with the fitted resources and (if ``learn_weights``) the learned weights from ``models/``."""
        from chatbot.config import get_path, load_config
        from chatbot.utils.io import read_json

        cfg = cfg if cfg is not None else load_config()
        models = get_path("models", cfg)
        resources = None
        if (models / RESOURCES_FILE).exists():
            try:
                resources = SimilarityResources.load(models / RESOURCES_FILE)
            except Exception as exc:  # noqa: BLE001 - refit below (R6)
                logger.warning("Could not load %s (%s); refitting on the KB", RESOURCES_FILE, exc)
        scorer = cls(cfg, resources=resources, **kwargs)
        if cfg.get("similarity", {}).get("learn_weights", True) and (models / WEIGHTS_FILE).exists():
            obj = read_json(models / WEIGHTS_FILE)
            scorer.weights = normalize_weights(obj["weights"])
            scorer.learned = True
            scorer.fit_info = obj
        return scorer

    @property
    def preprocessor(self) -> Any:
        if self._pre is None:
            from chatbot.preprocessing.preprocessor import Preprocessor

            self._pre = Preprocessor.from_config(self.cfg)
        return self._pre

    @property
    def sbert(self) -> Any:
        """The sentence encoder of the embedding measure (loaded once), or None (feature = 0).

        ``embedding="auto"`` uses the fine-tuned bi-encoder on the GPU profile when
        ``similarity.gpu_embedding`` is ``"biencoder"`` (spec §18.7), else MiniLM SBERT.
        """
        if self._sbert == "auto":
            enc: Any = None
            want = self.embedding == "biencoder" or (
                self.embedding == "auto" and self.cfg.get("similarity", {}).get("gpu_embedding", "sbert") == "biencoder")
            if want:
                from chatbot.qa.biencoder import gpu_biencoder

                enc = gpu_biencoder(self.cfg, "similarity.gpu_embedding")
            if enc is None:
                from chatbot.representation.sentence_vectors import SBERTEncoder

                sb = SBERTEncoder(cfg=self.cfg)
                enc = sb if sb.load() else None
            self._sbert = enc
        return self._sbert

    @property
    def kv(self) -> Any:
        if self._kv == "auto":
            try:
                from chatbot.representation.word2vec import load_domain_vectors

                self._kv = load_domain_vectors(self.cfg, "sg")
            except Exception as exc:  # noqa: BLE001 - R6
                logger.warning("word2vec vectors unavailable (%s)", exc)
                self._kv = None
        return self._kv

    def ensure_resources(self) -> SimilarityResources:
        """Fitted TF-IDF/LSA; fits on the KB passages alone when none were trained (R6)."""
        if self.resources is None:
            from chatbot.qa.kb_docs import all_paragraphs, load_kb

            logger.warning("No fitted similarity resources (train_all.py --only kb_index): fitting on the KB only")
            texts = [p.text for p in all_paragraphs(load_kb(self._kb_dir())).values()]
            self.resources = SimilarityResources.fit([self.tokenize(t)[0] for t in texts],
                                                     int(self.cfg.get("similarity", {}).get("lsa_components", 150)))
        return self.resources

    def _kb_dir(self) -> Path:
        from chatbot.config import get_path

        return get_path("kb", self.cfg)

    # --- analysis ------------------------------------------------------------------------
    def tokenize(self, text: str) -> tuple[list[str], list[tuple[str, str]], list[str]]:
        pre = self.preprocessor.process(text)
        content = [t for t in pre.content_tokens if any(ch.isalnum() for ch in t)]
        stop = _all_stopwords()
        nv = [(lem, "n" if tag == "NOUN" else "v") for lem, (_, tag) in zip(pre.lemmas, pre.pos)
              if tag in ("NOUN", "VERB") and lem.isalpha() and len(lem) > 1 and lem not in stop]
        return content, nv, list(pre.lemmas)

    def analyze(self, text: str) -> AnalyzedText:
        """Cached :class:`AnalyzedText` of ``text`` (all vectors except SBERT, which :meth:`precompute` batches)."""
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        content, nv, lemmas = self.tokenize(text)
        res = self.ensure_resources()
        tfidf = res.vectorizer.transform([content])
        lsa = res.svd.transform(tfidf)[0]
        w2v = None
        kv = self.kv
        if kv is not None:
            from chatbot.representation.sentence_vectors import tfidf_weighted_vector

            if self._idf is None:
                self._idf = res.idf
            w2v = tfidf_weighted_vector(content, kv, self._idf)
        at = AnalyzedText(text, content, nv, tfidf, lsa, w2v, None, lemmas)
        self._cache[text] = at
        return at

    def precompute(self, texts: Sequence[str]) -> None:
        """Analyze ``texts`` and encode the missing SBERT embeddings in one batch."""
        items = [self.analyze(t) for t in texts]
        missing = [a for a in items if a.sbert is None]
        enc = self.sbert
        if missing and enc is not None:
            emb = enc.encode([a.text for a in missing])
            for a, e in zip(missing, emb):
                a.sbert = e

    def set_sbert(self, texts: Sequence[str], embeddings: np.ndarray) -> None:
        """Inject cached SBERT embeddings (e.g. ``models/kb_sbert.npy``)."""
        for t, e in zip(texts, embeddings):
            self.analyze(t).sbert = np.asarray(e, dtype=np.float32)

    # --- features ------------------------------------------------------------------------
    def features(self, a: str, b: str) -> dict[str, float]:
        """All seven similarities of ``a`` and ``b``, each in [0, 1]."""
        return dict(zip(FEATURES, self.feature_matrix(a, [b])[0].tolist()))

    def feature_matrix(self, a: str, bs: Sequence[str], only: Sequence[str] | None = None) -> np.ndarray:
        """``[len(bs), 7]`` features of ``a`` against every text of ``bs`` (columns in :data:`FEATURES` order).

        ``only`` limits the computation to some features (the others stay 0).
        """
        wanted = set(only) if only is not None else set(FEATURES)
        if "sbert" in wanted:
            self.precompute([a, *bs])
        qa = self.analyze(a)
        out = np.zeros((len(bs), len(FEATURES)), dtype=np.float64)
        for i, b in enumerate(bs):
            pb = self.analyze(b)
            row = {}
            if "char" in wanted:
                row["char"] = char_similarity(a, b)
            if "term" in wanted:
                row["term"] = term_similarity(qa.content, pb.content)
            if "tfidf" in wanted:
                row["tfidf"] = float(qa.tfidf.multiply(pb.tfidf).sum())      # rows are L2-normalised
            if "lsa" in wanted:
                row["lsa"] = max(0.0, _cos_rows(qa.lsa, pb.lsa))
            if "wordnet" in wanted:
                row["wordnet"] = wordnet_similarity(qa.nouns_verbs, pb.nouns_verbs)
            if "w2v" in wanted:
                row["w2v"] = max(0.0, _cos_rows(qa.w2v, pb.w2v)) if qa.w2v is not None and pb.w2v is not None else 0.0
            if "sbert" in wanted:
                row["sbert"] = (max(0.0, float(np.dot(qa.sbert, pb.sbert)))
                                if qa.sbert is not None and pb.sbert is not None else 0.0)
            out[i] = [min(1.0, row.get(f, 0.0)) for f in FEATURES]
        return out

    def effective_weights(self) -> dict[str, float]:
        """Weights renormalised over the features that are available (no SBERT / word2vec -> 0)."""
        w = dict(self.weights)
        if self.sbert is None:
            w["sbert"] = 0.0
        if self.kv is None:
            w["w2v"] = 0.0
        return normalize_weights(w)

    def combine(self, feats: np.ndarray) -> np.ndarray:
        w = self.effective_weights()
        return np.asarray(feats, dtype=np.float64) @ np.array([w[f] for f in FEATURES])

    def score(self, a: str, b: str) -> float:
        """Weighted combination of the seven similarities, in [0, 1]."""
        return float(self.combine(self.feature_matrix(a, [b]))[0])

    def score_many(self, a: str, bs: Sequence[str]) -> np.ndarray:
        if not bs:
            return np.zeros(0)
        return self.combine(self.feature_matrix(a, bs))

    # --- weight learning -------------------------------------------------------------------
    def fit_weights(self, pairs: Sequence[tuple[str, str]], labels: Sequence[int]) -> dict[str, float]:
        """Logistic regression on the 7 features; non-negative, normalised coefficients become the weights.

        The weights are applied only when ``similarity.learn_weights`` is true.
        """
        from sklearn.linear_model import LogisticRegression

        X = np.vstack([self.feature_matrix(a, [b]) for a, b in pairs])
        y = np.asarray(labels, dtype=int)
        lr = LogisticRegression(max_iter=1000, class_weight="balanced",
                                random_state=int(self.cfg.get("seed", 42))).fit(X, y)
        coef = dict(zip(FEATURES, lr.coef_[0].tolist()))
        learned = normalize_weights(coef)
        self.fit_info = {"weights": learned, "raw_coefficients": {k: round(v, 5) for k, v in coef.items()},
                         "intercept": round(float(lr.intercept_[0]), 5), "n_pairs": len(pairs),
                         "n_positive": int(y.sum()), "train_accuracy": round(float(lr.score(X, y)), 5)}
        if self.cfg.get("similarity", {}).get("learn_weights", True):
            self.weights = learned
            self.learned = True
        return learned

    def save_weights(self, path: str | Path | None = None) -> Path:
        from chatbot.config import get_path
        from chatbot.utils.io import write_json

        path = Path(path) if path is not None else get_path("models", self.cfg) / WEIGHTS_FILE
        return write_json(path, {**self.fit_info, "weights": self.weights, "config_weights": self.config_weights,
                                 "learned": self.learned})


@lru_cache(maxsize=1)
def _all_stopwords() -> frozenset[str]:
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except LookupError:
        return frozenset({"a", "an", "the", "be", "do", "have", "i", "you", "it", "is", "are", "to", "of", "and"})
