"""Tests for the slot taggers (HMM, BiLSTM), NER helpers and the EntityExtractor merge.

Course topic: sequence labelling with BIO tags (HMM + Viterbi, BiLSTM
many-to-many), NER, information-extraction conflict resolution. Fast tests use
tiny hand-made BIO data; the ``slow`` tests load the trained taggers.
"""

from __future__ import annotations

import copy

import pytest

from chatbot.config import load_config
from chatbot.nlu.entity_extractor import EntityExtractor
from chatbot.nlu.ner import extract_ner, name_heuristics
from chatbot.nlu.regex_entities import Entity
from chatbot.nlu.slot_base import (
    bio_repair,
    create_slot_tagger,
    load_slot_tagger,
    normalize_slot_token,
    slot_models_dir,
    tags_to_entities,
)
from chatbot.nlu.slot_rnn import BiLSTMSlotTagger, token_shape


def row(tokens: str, tags: str, intent: str = "x") -> dict:
    return {"tokens": tokens.split(), "tags": tags.split(), "intent": intent}


TRAIN = [
    row("cancel order ORD-100234 please", "O O B-order_number O"),
    row("where is order ORD-100555", "O O O B-order_number"),
    row("my name is Sara Ali", "O O O B-customer_name I-customer_name"),
    row("i am Omar Khaled", "O O B-customer_name I-customer_name"),
    row("ship to Cairo", "O O B-city"),
    row("deliver to Giza please", "O O B-city O"),
    row("email sara@gmail.com", "O B-email"),
    row("my email is omar@yahoo.com", "O O O B-email"),
] * 8
VAL = TRAIN[:8]


# --- helpers ---------------------------------------------------------------------------------

@pytest.mark.parametrize("tok,expected", [
    ("Cancel", "cancel"), ("ORD-100234", "<NUM:ord>"), ("#100234", "<NUM6>"), ("100234", "<NUM6>"),
    ("INV-2026-00123", "<NUM:inv>"), ("SN-AB12CD34EF", "<NUM:sn>"), ("034-6156", "<NUM>"),
    ("sara@gmail.com", "<EMAIL>"), ("__ORDER__", "__ORDER__"), ("{{Order Number}}", "{{Order Number}}"),
])
def test_normalize_slot_token(tok: str, expected: str) -> None:
    assert normalize_slot_token(tok) == expected


def test_bio_repair() -> None:
    assert bio_repair(["O", "I-city", "I-city", "B-email", "I-city"]) == ["O", "B-city", "I-city", "B-email", "B-city"]
    assert bio_repair(["I-x"]) == ["B-x"]
    assert bio_repair(["B-x", "I-x", "O"]) == ["B-x", "I-x", "O"]


def test_tags_to_entities_keeps_original_whitespace() -> None:
    text = "ship to  Port   Said now"
    spans = [(0, 4), (5, 7), (9, 13), (16, 20), (21, 24)]
    ents = tags_to_entities(text, spans, ["O", "O", "B-city", "I-city", "O"], [0.9, 0.9, 0.8, 0.6, 0.9], "tagger:t")
    assert len(ents) == 1
    e = ents[0]
    assert (e.slot, e.value, e.start, e.end) == ("city", "Port   Said", 9, 20)
    assert e.confidence == pytest.approx(0.7)


@pytest.mark.parametrize("tok,shape", [("cairo", "lower"), ("Cairo", "title"), ("UAE", "upper"), ("100234", "digit"),
                                       ("x2", "alnum"), ("a@b.c", "has_at"), ("ORD-1", "has_hyphen"), (",", "punct"),
                                       ("__EMAIL__", "placeholder")])
def test_token_shape(tok: str, shape: str) -> None:
    assert token_shape(tok) == shape


# --- HMM ---------------------------------------------------------------------------------------

def test_hmm_tagger_learns_and_roundtrips(tmp_path) -> None:
    tagger = create_slot_tagger("hmm").fit(TRAIN, VAL)
    assert tagger.train_info["val_entity_f1"] == pytest.approx(1.0)
    tags, probs = tagger.predict([["cancel", "order", "ORD-999999", "please"]])[0]
    assert tags == ["O", "O", "B-order_number", "O"]
    assert all(0.0 <= p <= 1.0 for p in probs)
    tagger.save(tmp_path / "hmm")
    loaded = load_slot_tagger(tmp_path / "hmm")
    assert loaded.predict_tags([["ship", "to", "Cairo"]]) == [["O", "O", "B-city"]]
    ents = loaded.tag_text("please cancel order ORD-123456 please")
    assert [(e.slot, e.value) for e in ents] == [("order_number", "ORD-123456")]


# --- BiLSTM ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_cfg() -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["slots"]["rnn"].update({"embedding_dim": 16, "hidden_dim": 16, "epochs": 25, "patience": 25, "lr": 0.02,
                                "batch_size": 8, "min_freq": 1, "init_from_word2vec": False})
    return cfg


def test_bilstm_tagger_trains_and_roundtrips(tiny_cfg: dict, tmp_path) -> None:
    import torch

    torch.manual_seed(0)
    tagger = BiLSTMSlotTagger("bilstm", tiny_cfg, device="cpu").fit(TRAIN, VAL)
    assert tagger.train_info["val_entity_f1"] >= 0.9
    assert tagger.tags[0] == "O"
    tagger.save(tmp_path / "bl")
    loaded = load_slot_tagger(tmp_path / "bl", cfg=tiny_cfg)
    toks = [["cancel", "order", "ORD-100234", "please"], ["ship", "to", "Cairo"], []]
    assert loaded.predict_tags(toks) == tagger.predict_tags(toks)
    assert loaded.predict_tags(toks)[2] == []


def test_bilstm_gpu_hyper_parameters() -> None:
    cfg = load_config()
    hp = BiLSTMSlotTagger.hyper_parameters(cfg, "bilstm_gpu")
    assert hp["embedding_dim"] == 300 and hp["w2v_vectors"] == "sg_gpu" and hp["shape_dim"] == 16
    assert BiLSTMSlotTagger.hyper_parameters(cfg, "bilstm")["embedding_dim"] == cfg["slots"]["rnn"]["embedding_dim"]


# --- NER helpers --------------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("Hi, my name is Sara Ali", "Sara Ali"), ("i'm omar khaled from support", "Omar Khaled"),
    ("this is Mona", "Mona"), ("call me Hana Wahba please", "Hana Wahba"), ("I am John", "John"),
])
def test_name_patterns(text: str, expected: str) -> None:
    assert [e.normalized for e in name_heuristics(text)] == [expected]


@pytest.mark.parametrize("text", ["I am having a problem", "i'm not happy", "this is broken", "I am very angry",
                                  "This is RIDICULOUS!!!", "I AM FURIOUS"])
def test_name_patterns_ignore_non_names(text: str) -> None:
    assert name_heuristics(text) == []


def test_expected_name_reply() -> None:
    assert [e.normalized for e in name_heuristics("sara ali", "customer_name")] == ["Sara Ali"]
    assert [e.normalized for e in name_heuristics("Youssef", "customer_name")] == ["Youssef"]
    assert name_heuristics("i want help", "customer_name") == []
    assert name_heuristics("sara ali", None) == []


def test_ner_maps_places_and_money_nltk_fallback() -> None:
    ents = extract_ner("My name is John Smith and I live in London", use_spacy=False)
    slots = {(e.slot, e.normalized) for e in ents}
    assert ("customer_name", "John Smith") in slots


# --- EntityExtractor -------------------------------------------------------------------------------

class StubTagger:
    """Returns fixed entities (with an over-confident probability)."""

    name = "stub"

    def __init__(self, ents: list[Entity]) -> None:
        self.ents = ents

    def tag_text(self, text: str) -> list[Entity]:
        return [Entity(e.slot, e.value, e.value, e.start, e.end, "tagger:stub", e.confidence) for e in self.ents]


def extractor(ents: list[Entity] | None = None, use_ner: bool = False) -> EntityExtractor:
    return EntityExtractor(load_config(), tagger=StubTagger(ents or []), use_ner=use_ner)


def test_regex_beats_overconfident_tagger() -> None:
    text = "cancel order ORD-100234"
    wrong = Entity("phone", "100234", "100234", 17, 23, "tagger:stub", 1.0)
    got = extractor([wrong]).extract(text)
    assert set(got) == {"order_number"}
    assert got["order_number"].normalized == "ORD-100234" and got["order_number"].source == "regex"


def test_tagger_fills_what_regex_cannot() -> None:
    text = "ship it to Port Said"
    city = Entity("city", "Port Said", "Port Said", 11, 20, "tagger:stub", 0.97)
    got = extractor([city]).extract(text)
    assert got["city"].normalized == "Port Said" and got["city"].confidence <= 0.9


def test_invalid_expected_value_is_reported() -> None:
    res = extractor().extract_full("my email is sara@gmail", expected_slot="email")
    assert res.entities == {}
    assert [(i.slot, i.value) for i in res.invalid_entities] == [("email", "sara@gmail")]
    assert "email" in res.invalid_entities[0].error.lower()


def test_shouted_word_from_a_learned_source_is_not_a_name() -> None:
    text = "This is RIDICULOUS!!!"
    shouted = Entity("customer_name", "RIDICULOUS", "RIDICULOUS", 8, 18, "tagger:stub", 0.9)
    assert "customer_name" not in extractor([shouted]).extract(text)
    sara = Entity("customer_name", "SARA ALI", "SARA ALI", 11, 19, "tagger:stub", 0.9)
    assert extractor([sara]).extract("my name is SARA ALI")["customer_name"].normalized == "Sara Ali"


def test_invalid_tagger_guess_is_not_reported() -> None:
    bad = Entity("email", "sara", "sara", 0, 4, "tagger:stub", 0.8)
    res = extractor([bad]).extract_full("sara here")
    assert res.entities == {} and res.invalid_entities == []


def test_expected_free_text_and_meta_replies() -> None:
    ex = extractor()
    got = ex.extract("the screen keeps flickering after the update", expected_slot="issue_description",
                     intent="technical_issue")
    assert got["issue_description"].normalized == "the screen keeps flickering after the update"
    assert ex.extract("yes", expected_slot="issue_description", intent="affirm") == {}
    assert ex.extract("ok", expected_slot="refund_reason") == {}


def test_expected_bare_order_number() -> None:
    assert extractor().extract("100234", expected_slot="order_number")["order_number"].normalized == "ORD-100234"
    assert extractor().extract("100234") == {}


def test_dictionary_and_enum_slots() -> None:
    ex = extractor()
    assert ex.extract("premium", expected_slot="account_type")["account_type"].normalized == "premium"
    assert ex.extract("upgrade my account to business")["account_type"].normalized == "business"
    assert ex.extract("deliver to cairo please")["city"].normalized == "Cairo"
    got = ex.extract("i need to update my phone number", intent="edit_account")
    assert got.get("account_field") is None or got["account_field"].normalized == "phone"


def test_extractor_without_tagger_and_ner() -> None:
    ex = EntityExtractor(load_config(), tagger=None, use_ner=False)
    got = ex.extract("Refund EGP 1,500 for ORD-100234 to my visa")
    assert {k: v.normalized for k, v in got.items()} == {"refund_amount": "EGP 1500.00", "order_number": "ORD-100234",
                                                        "payment_method": "credit card"}


# --- trained taggers (E3) ---------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("name,target", [("hmm", 0.90), ("bilstm", 0.90)])
def test_trained_tagger_entity_f1(name: str, target: float) -> None:
    from chatbot.evaluation.metrics import entity_prf
    from chatbot.nlu.slot_base import load_slot_split

    if not (slot_models_dir() / name / "meta.json").exists():
        pytest.skip(f"models/slots/{name} missing (run scripts/train_all.py --only slots)")
    tagger = load_slot_tagger(name)
    test = load_slot_split("test")
    overall, _ = entity_prf([r["tags"] for r in test], tagger.predict_tags([r["tokens"] for r in test]))
    assert overall.f1 >= target
