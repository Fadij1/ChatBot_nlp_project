"""Tests for the text-similarity taxonomy and the SimilarityScorer (P6, spec §7.7).

Course topic: Text Similarity (string, corpus, knowledge and embedding based
measures; similarity values as features of a classifier). The fast
implementations are checked against NLTK (edit distance, Wu-Palmer). Fast
tests run without SBERT / word2vec (their features are 0 and their weights
are re-spread); the ``slow`` test loads the trained resources.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import pytest

from chatbot.config import load_config
from chatbot.similarity.text_similarity import (
    FEATURES,
    SimilarityResources,
    SimilarityScorer,
    char_similarity,
    dice,
    jaccard,
    levenshtein,
    normalize_weights,
    term_similarity,
    wordnet_similarity,
    wup,
)

PASSAGES = [
    "You can ask for a refund within 14 days of delivery. The money goes back to your original payment method.",
    "Standard delivery takes 2 to 5 business days in Egypt and 7 to 14 days for international orders.",
    "To reset your password, open the sign-in page and click Forgot password.",
    "Our warranty covers manufacturing defects for 12 months from the delivery date.",
]


# --- string-based ------------------------------------------------------------------------------

def test_levenshtein_equals_nltk_edit_distance() -> None:
    from nltk import edit_distance

    rng = random.Random(0)
    cases = [("", ""), ("", "abc"), ("kitten", "sitting"), ("flaw", "lawn"), ("a" * 70, "b" * 3)]
    cases += [("".join(rng.choice("abc d") for _ in range(rng.randint(0, 80))),
               "".join(rng.choice("abcde") for _ in range(rng.randint(0, 80)))) for _ in range(500)]
    for a, b in cases:
        assert levenshtein(a, b) == edit_distance(a, b), (a, b)


def test_char_similarity_bounds() -> None:
    assert char_similarity("Refund my order", "refund  my ORDER") == pytest.approx(1.0)
    assert char_similarity("abc", "") == 0.0
    low = char_similarity("refund policy", "xyz qwv")
    assert 0.0 <= low < 0.3


def test_term_similarity_by_hand() -> None:
    a, b = ["refund", "order"], ["refund", "money"]
    assert jaccard(a, b) == pytest.approx(1 / 3) and dice(a, b) == pytest.approx(0.5)
    assert term_similarity(a, b) == pytest.approx((1 / 3 + 0.5 + 0.5) / 3)
    assert term_similarity([], b) == 0.0


# --- WordNet ---------------------------------------------------------------------------------------

def test_wup_equals_nltk() -> None:
    from nltk.corpus import wordnet as wn

    words = "refund money order laptop delivery warranty password pay buy send ship cancel charge day".split()
    for pos in ("n", "v"):
        synsets = [s for w in words for s in wn.synsets(w, pos)[:3]]
        for s1 in synsets[:25]:
            for s2 in synsets:
                assert wup(s1, s2) == s1.wup_similarity(s2), (s1, s2)


def test_wordnet_similarity_symmetric() -> None:
    a = [("refund", "n"), ("order", "n")]
    b = [("money", "n"), ("purchase", "n"), ("return", "v")]
    assert wordnet_similarity(a, b) == pytest.approx(wordnet_similarity(b, a))
    assert wordnet_similarity(a, a) == pytest.approx(1.0)
    assert wordnet_similarity([], b) == 0.0
    assert 0.0 < wordnet_similarity(a, b) < 1.0


# --- scorer -------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scorer() -> SimilarityScorer:
    cfg = copy.deepcopy(load_config())
    s = SimilarityScorer(cfg, sbert=None, kv=None)
    s.resources = SimilarityResources.fit([s.tokenize(p)[0] for p in PASSAGES], lsa_components=3)
    return s


def test_features_in_unit_interval(scorer: SimilarityScorer) -> None:
    f = scorer.features("How long does delivery take in Egypt?", PASSAGES[1])
    assert list(f) == list(FEATURES)
    assert all(0.0 <= v <= 1.0 for v in f.values())
    assert f["sbert"] == 0.0 and f["w2v"] == 0.0                    # unavailable here
    assert f["tfidf"] > 0 and f["term"] > 0


def test_score_ranks_the_relevant_passage_first(scorer: SimilarityScorer) -> None:
    scores = scorer.score_many("How many days do I have to get a refund?", PASSAGES)
    assert int(np.argmax(scores)) == 0
    scores = scorer.score_many("I forgot my password", PASSAGES)
    assert int(np.argmax(scores)) == 2
    assert scorer.score("refund", PASSAGES[0]) == pytest.approx(float(scorer.score_many("refund", [PASSAGES[0]])[0]))


def test_effective_weights_drop_missing_features(scorer: SimilarityScorer) -> None:
    w = scorer.effective_weights()
    assert w["sbert"] == 0.0 and w["w2v"] == 0.0
    assert sum(w.values()) == pytest.approx(1.0)


def test_normalize_weights_clips_negatives() -> None:
    w = normalize_weights({"char": -1.0, "term": 1.0, "tfidf": 3.0})
    assert w["char"] == 0.0 and w["tfidf"] == pytest.approx(0.75) and sum(w.values()) == pytest.approx(1.0)
    assert normalize_weights({}) == {f: pytest.approx(1 / 7) for f in FEATURES}


def test_fit_weights_and_roundtrip(scorer: SimilarityScorer, tmp_path) -> None:
    questions = ["Can I get my money back?", "How long is shipping?", "I can't log in", "Is my laptop covered?"]
    pairs, labels = [], []
    for i, q in enumerate(questions):
        for j, p in enumerate(PASSAGES):
            pairs.append((q, p))
            labels.append(int(i == j))
    s = copy.copy(scorer)
    learned = s.fit_weights(pairs, labels)
    assert set(learned) == set(FEATURES) and sum(learned.values()) == pytest.approx(1.0)
    assert all(v >= 0 for v in learned.values()) and s.learned and s.weights == learned
    path = s.save_weights(tmp_path / "w.json")
    from chatbot.utils.io import read_json

    obj = read_json(path)
    assert obj["learned"] and obj["n_pairs"] == 16 and obj["n_positive"] == 4

    cfg = copy.deepcopy(s.cfg)
    cfg["similarity"]["learn_weights"] = False
    fixed = SimilarityScorer(cfg, resources=s.resources, sbert=None, kv=None, preprocessor=s.preprocessor)
    fixed.fit_weights(pairs, labels)
    assert not fixed.learned and fixed.weights == fixed.config_weights


def test_resources_save_load(scorer: SimilarityScorer, tmp_path) -> None:
    path = scorer.resources.save(tmp_path / "res.pkl")
    loaded = SimilarityResources.load(path)
    toks = scorer.tokenize(PASSAGES[0])[0]
    assert (loaded.vectorizer.transform([toks]) != scorer.resources.vectorizer.transform([toks])).nnz == 0
    assert np.allclose(loaded.svd.components_, scorer.resources.svd.components_)


def test_scorer_without_resources_fits_on_kb() -> None:
    s = SimilarityScorer(copy.deepcopy(load_config()), sbert=None, kv=None)
    s.resources = None
    assert s.ensure_resources() is not None
    assert 0.0 <= s.score("refund window", "You can ask for a refund within 14 days.") <= 1.0


@pytest.mark.slow
def test_trained_scorer_features() -> None:
    from chatbot.config import get_path
    from chatbot.similarity.text_similarity import RESOURCES_FILE

    if not (get_path("models") / RESOURCES_FILE).exists():
        pytest.skip("run python scripts/train_all.py --only kb_index similarity")
    s = SimilarityScorer.load()
    f = s.features("Can I get my money back?", PASSAGES[0])
    assert f["sbert"] > 0.3 and f["w2v"] > 0.3
    assert s.score("Can I get my money back?", PASSAGES[0]) > s.score("Can I get my money back?", PASSAGES[2])


# --- spec §12 checks ------------------------------------------------------------------------------------

def test_identical_strings_score_one_on_every_measure(scorer: SimilarityScorer) -> None:
    f = scorer.features(PASSAGES[0], PASSAGES[0])
    for name in ("char", "term", "tfidf", "lsa", "wordnet"):
        assert f[name] == pytest.approx(1.0, abs=1e-6), name


def test_measures_are_symmetric_and_bounded(scorer: SimilarityScorer) -> None:
    a, b = "Can I get my money back after delivery?", PASSAGES[0]
    fab, fba = scorer.features(a, b), scorer.features(b, a)
    for name in FEATURES:
        assert fab[name] == pytest.approx(fba[name], abs=1e-9), name
        assert 0.0 <= fab[name] <= 1.0


def test_unrelated_texts_score_low(scorer: SimilarityScorer) -> None:
    f = scorer.features("zebra quantum violin", PASSAGES[1])
    assert f["term"] == 0.0 and f["tfidf"] == 0.0 and f["char"] < 0.3


def test_weighted_combination_manual_example(scorer: SimilarityScorer) -> None:
    """Four measures at 1.0 with weight 0.05 each, the rest at 0 -> 0.05 * 4 = 0.20."""
    s = copy.copy(scorer)
    s.weights = {"char": 0.05, "term": 0.05, "tfidf": 0.05, "lsa": 0.05, "wordnet": 0.80, "w2v": 0.0, "sbert": 0.0}
    feats = np.array([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    assert float(s.combine(feats)[0]) == pytest.approx(0.20)


def test_embedding_measure_uses_biencoder_only_when_asked(monkeypatch) -> None:
    import chatbot.qa.biencoder as be
    import chatbot.representation.sentence_vectors as sv

    class Stub:
        def encode(self, texts):
            return np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)

    class FakeSBERT:
        def __init__(self, cfg=None):
            pass

        def load(self):
            return True

    calls: list[str] = []
    stub = Stub()
    monkeypatch.setattr(be, "gpu_biencoder", lambda cfg, setting="": calls.append(setting) or stub)
    monkeypatch.setattr(sv, "SBERTEncoder", FakeSBERT)
    cfg = copy.deepcopy(load_config())
    cfg["similarity"]["gpu_embedding"] = "biencoder"
    assert SimilarityScorer(cfg, kv=None).sbert is stub                                    # GPU profile, auto
    assert isinstance(SimilarityScorer(cfg, kv=None, embedding="sbert").sbert, FakeSBERT)  # CPU baseline steps
    cfg["similarity"]["gpu_embedding"] = "sbert"
    assert isinstance(SimilarityScorer(cfg, kv=None).sbert, FakeSBERT)
    assert calls == ["similarity.gpu_embedding"]
