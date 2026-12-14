"""NLTK backoff tagger chain, Brill tagger and the POS tagger comparison (E1).

Course topic: POS Tagging — Automatic Tagging: Default, Regular-expression,
Unigram / Bigram / Trigram (N-gram) taggers combined with backoff, and the
transformation-based Brill tagger; evaluation with ``tagger.accuracy(test)``
("train on 90%, test on 10%").

Data: ``treebank`` + ``brown`` (news) tagged sentences with the universal
tagset. The sentences are shuffled with the global seed before the 90/10
split, so both corpora appear in train and test (DECISIONS D-029).

:func:`train_and_evaluate` builds every tagger in the spec order, adds the
from-scratch HMM (``tagging/hmm.py``), writes the accuracies to
``reports/pos.json`` and saves the best backoff-family tagger to
``models/pos_backoff.pkl`` and the HMM to ``models/pos_hmm.pkl``.
"""

from __future__ import annotations

import logging
import pickle
import random
import time
from pathlib import Path
from typing import Any, Sequence

from nltk.tag import BigramTagger, DefaultTagger, RegexpTagger, TrigramTagger, UnigramTagger
from nltk.tag.brill import fntbl37
from nltk.tag.brill_trainer import BrillTaggerTrainer

from chatbot.tagging.hmm import HMM
from chatbot.utils.io import ensure_dir, write_json

logger = logging.getLogger(__name__)

TaggedSent = list[tuple[str, str]]

# Course RegexpTagger patterns, Penn tags adapted to the universal tagset
# (+ one rule for punctuation, which the universal tagset tags ".").
REGEXP_PATTERNS: list[tuple[str, str]] = [
    (r".*ing$", "VERB"),
    (r".*ed$", "VERB"),
    (r".*es$", "VERB"),
    (r".*ould$", "VERB"),
    (r".*'s$", "NOUN"),
    (r".*s$", "NOUN"),
    (r"^-?[0-9]+(\.[0-9]+)?$", "NUM"),
    (r"^[^\w\s]+$", "."),
    (r".*", "NOUN"),
]

# Order matters: it is the order of the report table (spec §7.3 / E1).
BACKOFF_FAMILY = ("unigram", "bigram", "trigram", "brill")
MODEL_FILES = {"backoff": "pos_backoff.pkl", "hmm": "pos_hmm.pkl"}


def _chain(tagger: Any) -> list[Any]:
    """The tagger and all its backoff taggers (a Brill tagger starts from its initial tagger)."""
    start = getattr(tagger, "_initial_tagger", tagger)
    return list(getattr(start, "_taggers", [start]))


def repair_after_unpickle(tagger: Any) -> Any:
    """Recompile the RegexpTagger patterns of a tagger loaded with pickle.

    NLTK wraps them in ``redos.TimedPattern``, whose "no timeout given"
    sentinel is compared by identity and does not survive pickling (every
    ``match`` then raises "timeout not float or None"). Recompiling restores
    the default timeout (DECISIONS D-029).
    """
    from nltk import redos

    for t in _chain(tagger):
        if isinstance(t, RegexpTagger):
            t._regexps = [(redos.compile(rx.pattern), tag) for rx, tag in t._regexps]
    return tagger


def save_tagger(tagger: Any, path: Path) -> None:
    with open(path, "wb") as fh:
        pickle.dump(tagger, fh)


def load_tagger_file(path: Path) -> Any:
    """Unpickle a saved tagger (backoff family or HMM) and repair NLTK regexps."""
    with open(path, "rb") as fh:
        return repair_after_unpickle(pickle.load(fh))


def load_corpus(corpus: str = "treebank+brown_news", tagset: str = "universal") -> list[TaggedSent]:
    """Tagged sentences of the configured corpora (``treebank``, ``brown_news``)."""
    from nltk.corpus import brown, treebank

    sents: list[TaggedSent] = []
    for name in corpus.split("+"):
        name = name.strip()
        if name == "treebank":
            sents += [list(s) for s in treebank.tagged_sents(tagset=tagset)]
        elif name == "brown_news":
            sents += [list(s) for s in brown.tagged_sents(categories="news", tagset=tagset)]
        else:
            raise ValueError(f"Unknown POS corpus {name!r} (use treebank, brown_news)")
    # The treebank has "-NONE-" trace tokens (tagged X): they are not words.
    sents = [[(w, t) for w, t in s if not _is_trace(w, t)] for s in sents]
    return [s for s in sents if s]


def _is_trace(word: str, tag: str) -> bool:
    """Treebank empty elements ("*T*-1", "*U*", "0"), tagged X in the universal tagset."""
    return tag == "X" and (word.startswith("*") or word == "0")


def split_corpus(sents: Sequence[TaggedSent], test_ratio: float = 0.1, seed: int = 42) -> tuple[list[TaggedSent], list[TaggedSent]]:
    """Seeded shuffle, then ``(train, test)`` with ``test_ratio`` of the sentences in test."""
    order = list(sents)
    random.Random(seed).shuffle(order)
    n_test = max(1, int(round(len(order) * test_ratio)))
    return order[n_test:], order[:n_test]


def lowercase_sents(sents: Sequence[TaggedSent]) -> list[TaggedSent]:
    return [[(w.lower(), t) for w, t in s] for s in sents]


def add_lowercase_copies(train: Sequence[TaggedSent]) -> list[TaggedSent]:
    """Training sentences plus a lowercased copy of each one that has a capital letter.

    Chat messages (and most Bitext instructions) are lowercase, while treebank
    and Brown are edited text; the copies teach the taggers that "i", "nova"
    or "can" at the start of a message are ordinary words (DECISIONS D-029).
    """
    extra = [low for s, low in zip(train, lowercase_sents(train)) if low != list(s)]
    return list(train) + extra


def build_taggers(train: Sequence[TaggedSent], brill_max_rules: int = 100) -> dict[str, Any]:
    """Every tagger of the comparison, in spec order (each n-gram backs off to the previous)."""
    taggers: dict[str, Any] = {}
    t0 = time.perf_counter()
    taggers["default"] = DefaultTagger("NOUN")
    taggers["regexp"] = RegexpTagger(REGEXP_PATTERNS)
    taggers["unigram"] = UnigramTagger(train, backoff=taggers["regexp"])
    taggers["bigram"] = BigramTagger(train, backoff=taggers["unigram"])
    taggers["trigram"] = TrigramTagger(train, backoff=taggers["bigram"])
    logger.info("n-gram taggers trained in %.1fs", time.perf_counter() - t0)
    t0 = time.perf_counter()
    trainer = BrillTaggerTrainer(taggers["trigram"], fntbl37(), trace=0)
    taggers["brill"] = trainer.train(list(train), max_rules=brill_max_rules)
    logger.info("Brill tagger (%d rules) trained in %.1fs", len(taggers["brill"].rules()), time.perf_counter() - t0)
    return taggers


def train_and_evaluate(
    cfg: dict[str, Any],
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    sents: Sequence[TaggedSent] | None = None,
    brill_max_rules: int | None = None,
) -> dict[str, Any]:
    """Train all POS taggers + the HMM, compare them, save the report and models.

    Returns the report dict (also written to ``reports/pos.json``).
    """
    from chatbot.config import get_path

    pos_cfg = cfg.get("pos", {})
    models_dir = ensure_dir(models_dir or get_path("models", cfg))
    reports_dir = ensure_dir(reports_dir or get_path("reports", cfg))
    tagset = pos_cfg.get("tagset", "universal")
    corpus_name = pos_cfg.get("train_corpus", "treebank+brown_news")
    if sents is None:
        sents = load_corpus(corpus_name, tagset)
    train, test = split_corpus(sents, pos_cfg.get("test_ratio", 0.1), cfg.get("seed", 42))

    if brill_max_rules is None:
        brill_max_rules = pos_cfg.get("brill_max_rules", 100)
    fit_data = add_lowercase_copies(train) if pos_cfg.get("lowercase_augment", True) else list(train)
    test_lower = lowercase_sents(test)

    taggers = build_taggers(fit_data, brill_max_rules)
    t0 = time.perf_counter()
    hmm = HMM(unk_classes=pos_cfg.get("hmm_unk_classes", True))
    hmm.fit_supervised(fit_data, k=pos_cfg.get("hmm_smoothing_k", 0.01), min_count=pos_cfg.get("hmm_min_count", 2))
    logger.info("HMM trained in %.1fs", time.perf_counter() - t0)
    taggers["hmm"] = hmm

    accuracies: dict[str, float] = {}
    accuracies_lower: dict[str, float] = {}
    for name, tagger in taggers.items():
        accuracies[name] = round(float(tagger.accuracy(test)), 4)
        accuracies_lower[name] = round(float(tagger.accuracy(test_lower)), 4)
        logger.info("POS %-8s accuracy %.4f (lowercased test %.4f)", name, accuracies[name], accuracies_lower[name])

    best_backoff = max(BACKOFF_FAMILY, key=lambda n: accuracies[n])
    save_tagger(taggers[best_backoff], models_dir / MODEL_FILES["backoff"])
    save_tagger(hmm, models_dir / MODEL_FILES["hmm"])

    best = max(accuracies, key=lambda n: accuracies[n])
    report = {
        "corpus": corpus_name,
        "tagset": tagset,
        "split": {"train_sents": len(train), "test_sents": len(test),
                  "train_tokens": sum(map(len, train)), "test_tokens": sum(map(len, test)),
                  "test_ratio": pos_cfg.get("test_ratio", 0.1), "seed": cfg.get("seed", 42)},
        "lowercase_augment": pos_cfg.get("lowercase_augment", True),
        "accuracy": accuracies,
        "accuracy_lowercased_test": accuracies_lower,
        "best": best,
        "best_backoff": best_backoff,
        "brill_rules": len(taggers["brill"].rules()),
        "hmm": {"smoothing_k": pos_cfg.get("hmm_smoothing_k", 0.01), "unk_classes": hmm.unk_classes,
                "vocab_size": len(hmm.vocab), "states": hmm.states},
        "models": {"backoff": MODEL_FILES["backoff"], "hmm": MODEL_FILES["hmm"]},
    }
    write_json(reports_dir / "pos.json", report)
    logger.info("Best POS tagger: %s (%.4f); best backoff-family: %s", best, accuracies[best], best_backoff)
    return report
