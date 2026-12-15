"""Tests for sentiment and frustration scoring (P7, spec §7.9).

Course topic: Sentiment analysis — Transformer classifier with a lexicon
fallback and hand-made frustration features. Fast tests use the lexicon
fallback only (``use_transformer=False``, the ``--no-transformers`` path);
the ``slow`` test loads the DistilBERT SST-2 model.
"""

from __future__ import annotations

import copy

import pytest

from chatbot.config import load_config
from chatbot.nlu.sentiment import (
    FrustrationLexicon,
    SentimentAnalyzer,
    alpha_tokens,
    caps_ratio,
    exclaim_score,
)


@pytest.fixture(scope="module")
def lexical() -> SentimentAnalyzer:
    return SentimentAnalyzer(copy.deepcopy(load_config()), use_transformer=False)


def test_features() -> None:
    assert caps_ratio("This is RIDICULOUS and UNACCEPTABLE") == pytest.approx(0.5)
    assert caps_ratio("ORD-100234 SN-AB12CD34EF") == 0.0            # codes are not shouting
    assert caps_ratio("") == 0.0
    assert exclaim_score("!") == pytest.approx(1 / 3) and exclaim_score("!!!!!!") == 1.0
    assert alpha_tokens("ORD-100234") == 0 and alpha_tokens("sara@gmail.com") == 0
    assert alpha_tokens("yes, please now!") == 3 and alpha_tokens("I'm well-known") == 2


def test_lexicon_stemmed_words_phrases_and_profanity() -> None:
    lex = FrustrationLexicon(["useless", "angry"], ["still waiting"], ["damn"])
    assert lex.hits("You are USELESS") == 1                          # stem + case-insensitive
    assert lex.hits("I am still   waiting, damned app") == 2           # phrase + profanity stem
    assert lex.score("angry angry angry") == 1.0                       # min(1, hits / 2)
    assert lex.score("all good") == 0.0


def test_fallback_scores_without_transformer(lexical: SentimentAnalyzer) -> None:
    assert lexical.available is False
    calm = lexical.score("Hi, I would like to track my order please")
    angry = lexical.score("This is RIDICULOUS!!! I am still waiting, worst service ever")
    assert calm.source == "lexicon" and calm.frustration == 0.0
    assert angry.source == "lexicon" and angry.neg_prob == angry.lexicon == 1.0
    assert angry.frustration > 0.85 and 0.0 <= angry.frustration <= 1.0


@pytest.mark.parametrize("text", ["ORD-100234", "yes", "sara@gmail.com", "no thanks"])
def test_short_replies_are_never_negative(lexical: SentimentAnalyzer, text: str) -> None:
    r = lexical.score(text)
    assert r.neg_prob == 0.0 and r.source == "short" and r.frustration < 0.2


def test_frustration_is_the_weighted_sum(lexical: SentimentAnalyzer) -> None:
    r = lexical.score("This is useless and terrible, I am ANGRY!!")
    w = lexical.weights
    expected = w["neg_prob"] * r.neg_prob + w["lexicon"] * r.lexicon + w["caps"] * r.caps_ratio + w["exclaim"] * r.exclaim
    assert r.frustration == pytest.approx(min(1.0, expected), abs=1e-3)


def test_broken_model_falls_back_to_lexicon() -> None:
    a = SentimentAnalyzer(copy.deepcopy(load_config()), use_transformer=True, model_name="no/such-model-here")
    r = a.score("This is a terrible and useless service")
    assert a.available is False and r.source == "lexicon" and r.neg_prob > 0


@pytest.mark.slow
def test_transformer_sentiment() -> None:
    a = SentimentAnalyzer(copy.deepcopy(load_config()), use_transformer=True)
    if not a.load():
        pytest.skip("sentiment model not available")
    happy, angry = a.score("Thank you so much, that was really helpful!"), a.score("This is the worst service I have ever had")
    assert happy.source == angry.source == "transformer"
    assert happy.neg_prob < 0.1 < 0.9 < angry.neg_prob
    assert a.score("ORD-100234").neg_prob == 0.0
