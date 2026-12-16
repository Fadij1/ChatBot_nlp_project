"""Tests for the handoff summarizers (spec §7.12 extractive, §18.9 abstractive) and E7 helpers.

Course topic: Summarization — extractive sentence scoring (TF-IDF + task
features) and abstractive summarization with an encoder-decoder. The
extractive scorer is tested with a fixed IDF table and a stub pre-processor;
the ``slow`` test runs DistilBART.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from chatbot.config import load_config
from chatbot.handoff.summarizer import (AbstractiveSummarizer, ExtractiveSummarizer, _IdfModel, abstractive_input,
                                        format_slots, slots_sentence, split_user_sentences, user_turns)


class WordPre:
    """Stub pre-processor: content tokens = lower-cased words of 3+ letters."""

    def process(self, text: str) -> SimpleNamespace:
        import re

        return SimpleNamespace(content_tokens=[w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3])


IDF = _IdfModel({"order": 1.0, "want": 1.0, "help": 1.0, "charged": 5.0, "twice": 5.0, "courier": 6.0, "rude": 6.0,
                 "package": 3.0, "door": 2.0, "the": 1.0, "was": 1.0, "and": 1.0, "threw": 6.0, "file": 2.0,
                 "complaint": 4.0, "hello": 1.0, "there": 1.0})


@pytest.fixture()
def ext() -> ExtractiveSummarizer:
    return ExtractiveSummarizer(copy.deepcopy(load_config()), preprocessor=WordPre(), idf=IDF)


TRANSCRIPT = [
    {"sender": "bot", "text": "Hi, I'm Nova. What's your name?"},
    {"sender": "user", "text": "Sara Ali"},
    {"sender": "user", "text": "sara.ali@gmail.com"},
    {"sender": "user", "text": "hello there, I want help"},
    {"sender": "user", "text": "I want to file a complaint. The courier was rude and threw the package at the door!!!"},
    {"sender": "user", "text": "/agent"},
    {"sender": "agent", "text": "Hello Sara, I can help with that."},
    {"sender": "user", "text": "I was charged twice for order ORD-100045", "frustration": 0.9},
]


def test_user_turns_skip_bot_short_answers_and_commands() -> None:
    texts = [t["text"] for t in user_turns(TRANSCRIPT)]
    assert texts == ["hello there, I want help",
                     "I want to file a complaint. The courier was rude and threw the package at the door!!!",
                     "I was charged twice for order ORD-100045"]
    assert user_turns(["plain string is a user turn"])[0]["sender"] == "user"


def test_split_user_sentences_keeps_exclamation_marks() -> None:
    assert split_user_sentences("This is ridiculous!!! Fix it now!!!") == ["This is ridiculous!!!", "Fix it now!!!"]


def test_scores_follow_the_formula(ext: ExtractiveSummarizer) -> None:
    rows = ext.scored_sentences(TRANSCRIPT, {"order_number": "ORD-100045"})
    assert [r["sentence"] for r in rows] == ["hello there, I want help", "I want to file a complaint.",
                                             "The courier was rude and threw the package at the door!!!",
                                             "I was charged twice for order ORD-100045"]
    first, _, courier, charged = rows
    assert first["first"] == 0.1 and courier["first"] == 0.0                     # first user request bonus
    assert charged["slot"] == 0.3 and courier["slot"] == 0.0                      # slot value / entity bonus
    assert charged["frustration"] == 0.9
    for r in rows:
        assert r["score"] == pytest.approx(r["tfidf"] + r["slot"] + 0.2 * r["frustration"] + r["first"], abs=1e-3)
    # the courier was rude and threw the package (at) the door: 10 content tokens ("at" < 3 letters)
    assert courier["tfidf"] == pytest.approx((1 + 6 + 1 + 6 + 1 + 6 + 1 + 3 + 1 + 2) / 10 / 6, abs=1e-3)


def test_summary_is_top_k_in_chronological_order(ext: ExtractiveSummarizer) -> None:
    out = ext.summarize(TRANSCRIPT, {"order_number": "ORD-100045"}, k=2)
    assert out == "The courier was rude and threw the package at the door!!! I was charged twice for order ORD-100045."
    assert ext.summarize(TRANSCRIPT, k=10) == ("hello there, I want help. I want to file a complaint. The courier was rude "
                                               "and threw the package at the door!!! I was charged twice for order ORD-100045.")
    assert ext.summarize([{"sender": "user", "text": "skip"}]) == ""


def test_unknown_lemmas_get_the_largest_idf() -> None:
    assert IDF.mean_weight(["zzzunknown"]) == pytest.approx(1.0)
    assert IDF.mean_weight([]) == 0.0


def test_frustration_from_the_sentiment_analyzer_when_missing(ext: ExtractiveSummarizer) -> None:
    ext.sentiment = SimpleNamespace(score=lambda t: SimpleNamespace(frustration=0.5))
    rows = ext.scored_sentences([{"sender": "user", "text": "the courier was rude"}])
    assert rows[0]["frustration"] == 0.5


def test_abstractive_input_format() -> None:
    text = abstractive_input(TRANSCRIPT, {"order_number": "ORD-100045", "payment_method": "credit card", "city": ""})
    lines = text.splitlines()
    assert lines[0] == "Customer said: hello there, I want help" and len(lines) == 4
    assert lines[-1] == "Order number: ORD-100045. Payment method: credit card."
    assert abstractive_input([{"sender": "user", "text": "/agent"}], {"order_number": "ORD-1"}) == ""
    assert format_slots({"b": "2", "a": SimpleNamespace(normalized="1")}) == "a=1; b=2"
    assert slots_sentence({}) == ""


def test_abstractive_unavailable_model_returns_empty() -> None:
    cfg = copy.deepcopy(load_config())
    cfg["gpu"]["summarizer"] = {**cfg["gpu"]["summarizer"], "model": "no/such-summarizer", "device": "cpu"}
    s = AbstractiveSummarizer(cfg)
    assert s.summarize(TRANSCRIPT) == "" and s.available is False


@pytest.mark.slow
def test_distilbart_summary() -> None:
    cfg = copy.deepcopy(load_config())
    s = AbstractiveSummarizer(cfg)
    if not s.load():
        pytest.skip("DistilBART not available")
    out = s.summarize(TRANSCRIPT, {"order_number": "ORD-100045"})
    assert out and len(out.split()) <= 90
    assert "courier" in out.lower() or "charged" in out.lower()
    short = s.summarize([{"sender": "user", "text": "I want to talk to a human"}])
    assert len(s._tokenizer(short).input_ids) <= 40          # min length capped at the input length
    s.unload()


@pytest.mark.slow
def test_extractive_summary_with_real_preprocessing() -> None:
    from chatbot.handoff.summarizer import summarize

    out = summarize(TRANSCRIPT, {"order_number": "ORD-100045"}, k=2)
    assert "ORD-100045" in out and "Sara Ali" not in out
