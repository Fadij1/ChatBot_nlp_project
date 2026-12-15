"""Tests for the NLU facade (P7, spec §7.10).

Course topic: NLP pipeline design — chaining pre-processing, intent
classification, entity extraction and sentiment, with graceful degradation.
Fast tests use stub components; the ``slow`` test loads the real NLU without
any Transformer (the ``--no-transformers`` path).
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from chatbot.config import load_config
from chatbot.nlu.pipeline import INFORM, NLU, NLUResult
from chatbot.nlu.regex_entities import Entity
from chatbot.nlu.sentiment import SentimentAnalyzer


class StubPre:
    def process(self, text):
        return SimpleNamespace(raw=text, cleaned=text, text_for_neural=text.lower())


class StubClassifier:
    def __init__(self, intent="change_order", conf=0.4, oos=False):
        self.intent, self.conf, self.oos = intent, conf, oos

    def predict_one(self, pre):
        return SimpleNamespace(intent=self.intent, confidence=self.conf, top_k=[(self.intent, self.conf)],
                               is_oos=self.oos)


class StubExtractor:
    def extract_full(self, text, pre=None, expected_slot=None, intent=None):
        ents = {}
        if "ORD-" in text:
            i = text.index("ORD-")
            ents["order_number"] = Entity("order_number", text[i:i + 10], text[i:i + 10], i, i + 10, "regex", 0.99)
        invalid = [SimpleNamespace(slot="email", error="bad email")] if "@" in text and "." not in text.split("@")[1] else []
        return SimpleNamespace(entities=ents, invalid_entities=invalid)


def make(classifier=None, extractor=None) -> NLU:
    cfg = copy.deepcopy(load_config())
    return NLU(cfg, StubPre(), classifier or StubClassifier(), extractor or StubExtractor(),
               SentimentAnalyzer(cfg, use_transformer=False))


def test_parse_fields() -> None:
    r = make(StubClassifier("cancel_order", 0.97)).parse("please cancel ORD-100234 now, it is useless")
    assert isinstance(r, NLUResult) and r.intent == "cancel_order" and r.confidence == 0.97
    assert r.entities["order_number"].normalized == "ORD-100234" and r.invalid_entities == {}
    assert r.sentiment.lexicon > 0 and r.latency_ms >= 0 and not r.overridden and r.errors == []
    s = r.summary()
    assert s["entities"] == {"order_number": "ORD-100234"} and s["top3"][0][0] == "cancel_order"


def test_inform_override_for_short_slot_answer() -> None:
    r = make(StubClassifier("change_order", 0.41)).parse("ORD-100234", expected_slot="order_number",
                                                         active_intent="cancel_order")
    assert r.intent == INFORM and r.classifier_intent == "change_order" and r.overridden and not r.is_oos


def test_no_override_without_a_valid_value_or_for_long_messages() -> None:
    nlu = make(StubClassifier("change_order", 0.41))
    assert nlu.parse("sara@gmail", expected_slot="email").intent == "change_order"          # invalid value
    long = "I said ORD-100234 already but you keep asking me again"
    assert nlu.parse(long, expected_slot="order_number").intent == "change_order"             # > 6 tokens


def test_confident_switch_to_another_intent_wins() -> None:
    r = make(StubClassifier("recover_password", 0.95)).parse("reset password ORD-100234", "order_number", "cancel_order")
    assert r.intent == "recover_password" and not r.overridden


def test_confident_same_intent_or_meta_still_informs() -> None:
    same = make(StubClassifier("cancel_order", 0.99)).parse("ORD-100234", "order_number", "cancel_order")
    meta = make(StubClassifier("affirm", 0.99)).parse("yes ORD-100234", "order_number", "cancel_order")
    assert same.intent == INFORM and meta.intent == INFORM


def test_failing_stages_degrade_gracefully() -> None:
    class Boom:
        def predict_one(self, pre):
            raise RuntimeError("model crashed")

        def extract_full(self, *a, **k):
            raise RuntimeError("tagger crashed")

    r = make(Boom(), Boom()).parse("where is my order?")
    assert r.intent == "out_of_scope" and r.is_oos and r.entities == {}
    assert len(r.errors) == 2 and r.sentiment.source in ("lexicon", "short")


@pytest.mark.slow
def test_real_nlu_without_transformers() -> None:
    cfg = copy.deepcopy(load_config())
    cfg["hardware"]["device"] = "cpu"
    try:
        nlu = NLU.load(cfg=cfg, no_transformers=True)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    assert nlu.loaded["sentiment"] == "lexicon" and "tfidf_svm" in nlu.loaded["intent"]
    r = nlu.parse("I want to cancel my order ORD-100234")
    assert r.intent == "cancel_order" and r.entities["order_number"].normalized == "ORD-100234"
    assert r.sentiment.source == "lexicon"
    r = nlu.parse("ORD-100555", expected_slot="order_number", active_intent="cancel_order")
    assert r.intent == INFORM
    assert "customer_name" not in nlu.parse("This is RIDICULOUS!!! still waiting for my refund").entities
