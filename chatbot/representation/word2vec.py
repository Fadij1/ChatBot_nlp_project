"""Word2vec: skip-gram and CBOW with negative sampling (gensim), pretrained sample.

Course topic: Embeddings — Word2vec, CBOW vs Skip-gram, skip-gram with negative
sampling (SGNS), Gensim; pretrained word vectors.

* **Skip-gram** (``sg=1``) predicts each context word from the centre word.
  It does well on rare words and small corpora, which is our case (a few
  million tokens of customer-support text).
* **CBOW** (``sg=0``) predicts the centre word from the average of its context
  words. It trains faster and smooths over frequent words.
* **Negative sampling** (``negative=5``) replaces the full softmax over the
  vocabulary with a binary task: the true (word, context) pair against 5
  random "noise" words drawn from the unigram^0.75 distribution.

Training corpus (:func:`build_corpus`; stop words KEPT, placeholders such as
``__ORDER__`` kept as tokens, punctuation dropped):
    TRAIN-split intent utterances (Bitext instructions + synthetic META/TECH),
    the Bitext responses of the TRAIN-split instructions, the KB sentences and
    the Brown corpus. Validation/test utterances are never used (no leakage,
    DECISIONS D-031).

:func:`load_pretrained_sample` loads NLTK's ``word2vec_sample`` (a pruned
300-d Google-News model, ~44k words) for comparison and as an OOV fallback.
:func:`intrinsic_report` writes the course-style intrinsic evaluation
(``most_similar``, ``doesnt_match``) to ``reports/w2v.json``.

Training backend (``word2vec.backend``): ``"torch"`` trains SGNS on the GPU
with :mod:`chatbot.representation.w2v_torch` (same algorithm, PyTorch, CUDA);
gensim is CPU-only and is the fallback when CUDA is missing (rule R4). With
more than one gensim worker, thread scheduling makes runs slightly
non-deterministic even with ``seed=42``.
"""

from __future__ import annotations

import logging
import pickle
import re
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd
from gensim.models import KeyedVectors, Word2Vec

from chatbot.preprocessing.normalizer import expand_contractions
from chatbot.preprocessing.regex_cleaner import clean, is_placeholder, mask_entities
from chatbot.preprocessing.tokenizer import regexp_tokens, word_tokens

logger = logging.getLogger(__name__)

SG_FILE = "w2v_sg.model"
CBOW_FILE = "w2v_cbow.model"
SG_GPU_FILE = "w2v_sg_{dim}.model"     # 300-d skip-gram for the GPU-profile RNNs
PRETRAINED_SAMPLE = "models/word2vec_sample/pruned.word2vec.txt"

# Bitext response placeholders -> the mask tokens of regex_cleaner (others are dropped).
_RESPONSE_PLACEHOLDER_RE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")
_RESPONSE_PLACEHOLDER_MAP = {
    "Order Number": "__ORDER__",
    "Invoice Number": "__INVOICE__",
    "Tracking Number": "__ORDER__",
}


def _placeholder_token(name: str) -> str:
    if name in _RESPONSE_PLACEHOLDER_MAP:
        return f" {_RESPONSE_PLACEHOLDER_MAP[name]} "
    low = name.lower()
    if "url" in low or "website" in low:
        return " __URL__ "
    if "email" in low:
        return " __EMAIL__ "
    if "phone" in low:
        return " __PHONE__ "
    return " "


def replace_response_placeholders(text: str) -> str:
    """``{{Order Number}}`` -> ``__ORDER__`` etc.; placeholders without a mask token are removed."""
    return _RESPONSE_PLACEHOLDER_RE.sub(lambda m: _placeholder_token(m.group(1)), text)


def _keep(tok: str) -> bool:
    return is_placeholder(tok) or any(ch.isalnum() for ch in tok)


def tokenize_for_w2v(text: str) -> list[str]:
    """Light pre-processing for embedding training: clean, mask, tokenize, expand, lowercase.

    Same steps as :class:`~chatbot.preprocessing.preprocessor.Preprocessor` up
    to ``tokens_lower`` (no spelling correction or tagging, which would be too
    slow for the whole corpus); punctuation-only tokens are dropped.
    """
    if not text:
        return []
    masked, _ = mask_entities(clean(text))
    try:
        toks = word_tokens(masked)
    except LookupError:
        toks = regexp_tokens(masked)
    return [t if is_placeholder(t) else t.lower() for t in expand_contractions(toks) if _keep(t)]


def tokens_from_preprocessed(pre: Any) -> list[str]:
    """Training tokens of a :class:`PreprocessedText` (``corrected``, punctuation dropped)."""
    return [t for t in pre.corrected if _keep(t)]


# --- corpus ---------------------------------------------------------------------------

def _train_utterances(cfg: dict[str, Any]) -> tuple[list[list[str]], pd.DataFrame | None]:
    from chatbot.config import get_path

    processed = get_path("processed", cfg)
    pkl = processed / "pre_train.pkl"
    csv = processed / "intent_train.csv"
    df = pd.read_csv(csv) if csv.exists() else None
    if pkl.exists():
        with open(pkl, "rb") as fh:
            data = pickle.load(fh)
        return [tokens_from_preprocessed(p) for p in data["pre"]], df
    if df is None:
        logger.warning("%s missing (run scripts/prepare_data.py); no intent utterances in the w2v corpus", csv)
        return [], None
    logger.info("pre_train.pkl missing; tokenizing the train split with tokenize_for_w2v")
    return [tokenize_for_w2v(t) for t in df["text"].astype(str)], df


def _train_responses(cfg: dict[str, Any], train_df: pd.DataFrame | None) -> list[list[str]]:
    from chatbot.config import resolve_path

    if train_df is None or "template" not in train_df:
        return []
    raw = resolve_path(cfg.get("dataset", {}).get("local_csv_fallback", "data/raw/bitext.csv"))
    if not raw.exists():
        logger.warning("%s missing; Bitext responses left out of the w2v corpus", raw)
        return []
    bitext = pd.read_csv(raw)
    train_templates = set(train_df.loc[train_df["source"] == "bitext", "template"].astype(str))
    responses = bitext.loc[bitext["instruction"].astype(str).isin(train_templates), "response"].astype(str)
    return [tokenize_for_w2v(replace_response_placeholders(r)) for r in responses.drop_duplicates()]


def _kb_sentences(cfg: dict[str, Any]) -> list[list[str]]:
    from chatbot.config import get_path
    from chatbot.qa.kb_docs import load_kb, split_sentences

    out = []
    for doc in load_kb(get_path("kb", cfg)).values():
        out.append(tokenize_for_w2v(doc.title))
        for para in doc.paragraphs:
            out.extend(tokenize_for_w2v(s) for s in split_sentences(para.text))
    return out


def _brown_sentences() -> list[list[str]]:
    try:
        from nltk.corpus import brown

        return [[t.lower() for t in s if _keep(t)] for s in brown.sents()]
    except LookupError:
        logger.warning("NLTK brown corpus missing; left out of the w2v corpus")
        return []


def build_corpus(cfg: dict[str, Any]) -> tuple[list[list[str]], dict[str, dict[str, int]]]:
    """Tokenized sentences for word2vec plus per-source counts (sentences, tokens)."""
    sources = cfg.get("word2vec", {}).get("corpus", {})
    utts, train_df = _train_utterances(cfg)
    parts: dict[str, list[list[str]]] = {"train_utterances": utts}
    if sources.get("bitext_responses", True):
        parts["bitext_responses"] = _train_responses(cfg, train_df)
    if sources.get("kb", True):
        parts["kb_sentences"] = _kb_sentences(cfg)
    if sources.get("brown", True):
        parts["brown"] = _brown_sentences()
    corpus: list[list[str]] = []
    stats: dict[str, dict[str, int]] = {}
    for name, sents in parts.items():
        sents = [s for s in sents if s]
        corpus.extend(sents)
        stats[name] = {"sentences": len(sents), "tokens": sum(len(s) for s in sents)}
    stats["total"] = {"sentences": len(corpus), "tokens": sum(len(s) for s in corpus)}
    return corpus, stats


# --- training -------------------------------------------------------------------------

def train_word2vec(sentences: Sequence[Sequence[str]], cfg: dict[str, Any], sg: int | None = None,
                   vector_size: int | None = None) -> Word2Vec:
    """gensim Word2Vec with the ``word2vec`` config block (``sg``/``vector_size`` override it)."""
    wc = cfg.get("word2vec", {})
    model = Word2Vec(
        sentences=[list(s) for s in sentences],
        vector_size=int(vector_size if vector_size is not None else wc.get("vector_size", 100)),
        window=int(wc.get("window", 5)),
        min_count=int(wc.get("min_count", 2)),
        sg=int(sg if sg is not None else wc.get("sg", 1)),
        negative=int(wc.get("negative", 5)),
        epochs=int(wc.get("epochs", 15)),
        workers=int(wc.get("workers", 4)),
        seed=int(cfg.get("seed", 42)),
    )
    logger.info("Word2Vec sg=%d dim=%d: %d words", model.sg, model.vector_size, len(model.wv))
    return model


def resolve_backend(cfg: dict[str, Any]) -> tuple[str, str]:
    """(backend, device): ``"torch"`` on CUDA when configured and available, else ``"gensim"`` on the CPU."""
    wanted = str(cfg.get("word2vec", {}).get("backend", "torch")).lower()
    if wanted == "torch":
        from chatbot.hw import get_device

        device = get_device(cfg)
        if device.type == "cuda":
            return "torch", "cuda"
        logger.warning("word2vec.backend=torch but CUDA is unavailable: training with gensim on the CPU")
    return "gensim", "cpu"


def train_all(cfg: dict[str, Any], sentences: Sequence[Sequence[str]], models_dir: Path,
              gpu_profile: bool = False) -> dict[str, Any]:
    """Train and save skip-gram + CBOW (and the 300-d skip-gram for the GPU profile).

    The backend is the PyTorch SGNS trainer on CUDA (``w2v_torch``) or gensim
    on the CPU (fallback, rule R4). Both save gensim ``KeyedVectors``-compatible
    files that :func:`load_keyed_vectors` reads.
    """
    backend, device = resolve_backend(cfg)
    plan: list[tuple[str, int, int | None]] = [("skipgram", 1, None), ("cbow", 0, None)]
    if gpu_profile:
        plan.append(("skipgram_gpu", 1, int(cfg.get("gpu", {}).get("word2vec_vector_size", 300))))
    out: dict[str, Any] = {}
    for name, sg, dim in plan:
        t0 = time.perf_counter()
        extra: dict[str, Any] = {}
        if backend == "torch":
            from chatbot.hw import free_gpu
            from chatbot.representation.w2v_torch import train_torch_word2vec

            res = train_torch_word2vec(sentences, cfg, sg=sg, vector_size=dim, device=device)
            kv = res.kv
            extra = {"epoch_loss": res.epoch_loss, "examples_per_epoch": res.examples_per_epoch}
            free_gpu()
            saver: Any = kv
        else:
            model = train_word2vec(sentences, cfg, sg=sg, vector_size=dim)
            kv, saver = model.wv, model
        fname = SG_FILE if name == "skipgram" else CBOW_FILE if name == "cbow" else SG_GPU_FILE.format(dim=dim)
        saver.save(str(models_dir / fname))
        out[name] = {"kv": kv, "file": fname, "backend": backend, "device": device,
                     "seconds": round(time.perf_counter() - t0, 1),
                     "vocab_size": len(kv), "vector_size": int(kv.vector_size), **extra}
    return out


def load_keyed_vectors(path: str | Path) -> KeyedVectors:
    """The ``KeyedVectors`` of a saved file: a gensim Word2Vec model or a KeyedVectors object."""
    from gensim.utils import SaveLoad

    obj = SaveLoad.load(str(path))
    kv = getattr(obj, "wv", obj)
    if not isinstance(kv, KeyedVectors):
        raise TypeError(f"{path} holds a {type(obj).__name__}, not word vectors")
    return kv


def load_domain_vectors(cfg: dict[str, Any] | None = None, kind: str = "sg") -> KeyedVectors | None:
    """Saved domain vectors (``"sg"``, ``"cbow"`` or ``"sg_gpu"``); None if not trained yet."""
    from chatbot.config import get_path, load_config

    cfg = cfg if cfg is not None else load_config()
    dim = int(cfg.get("gpu", {}).get("word2vec_vector_size", 300))
    fname = {"sg": SG_FILE, "cbow": CBOW_FILE, "sg_gpu": SG_GPU_FILE.format(dim=dim)}[kind]
    path = get_path("models", cfg) / fname
    if not path.exists():
        logger.warning("%s not found (run scripts/train_all.py --only w2v)", path)
        return None
    return load_keyed_vectors(path)


def load_pretrained_sample() -> KeyedVectors:
    """NLTK's pruned 300-d Google-News word2vec sample (~44k words).

    Raises:
        LookupError: if the ``word2vec_sample`` NLTK package is not installed.
    """
    from nltk.data import find

    return KeyedVectors.load_word2vec_format(str(find(PRETRAINED_SAMPLE)), binary=False)


# --- intrinsic evaluation -------------------------------------------------------------

def _lookup(kv: Any, word: str) -> str | None:
    """``word`` as the model spells it (the Google-News sample is case-sensitive)."""
    for cand in (word, word.capitalize(), word.upper()):
        if cand in kv:
            return cand
    return None


def intrinsic_report(models: Mapping[str, Any], probe_words: Iterable[str], odd_one_out: Sequence[str],
                     topn: int = 10) -> dict[str, Any]:
    """``most_similar`` for each probe word and ``doesnt_match`` for each model.

    ``models`` maps a name to anything with ``__contains__``, ``most_similar``
    and ``doesnt_match`` (gensim KeyedVectors or ``DenseEmbeddings``).
    """
    probe_words = list(probe_words)
    report: dict[str, Any] = {}
    for name, kv in models.items():
        sims: dict[str, Any] = {}
        for w in probe_words:
            key = _lookup(kv, w)
            sims[w] = None if key is None else [[t, round(float(s), 4)] for t, s in kv.most_similar(key, topn=topn)]
        present = [k for k in (_lookup(kv, w) for w in odd_one_out) if k is not None]
        odd = kv.doesnt_match(present) if len(present) >= 2 else None
        report[name] = {
            "vocab_size": len(kv.index_to_key) if hasattr(kv, "index_to_key") else len(kv.vocab),
            "vector_size": int(kv.vector_size),
            "most_similar": sims,
            "doesnt_match": {"words": list(odd_one_out), "in_vocab": present, "answer": odd},
        }
    return report


def neighbour_check(kv: Any, word: str, expected: Iterable[str], topn: int = 10) -> dict[str, Any]:
    """Does any expected word appear in the ``topn`` neighbours of ``word``? (P3 acceptance check)."""
    expected = list(expected)
    key = _lookup(kv, word)
    neighbours = [t for t, _ in kv.most_similar(key, topn=topn)] if key is not None else []
    found = [t for t in neighbours if t.lower() in expected]
    return {"word": word, "topn": topn, "neighbours": neighbours, "expected_any": expected,
            "found": found, "pass": bool(found)}
