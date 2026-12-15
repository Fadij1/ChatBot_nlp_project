"""Tests for templates, the response retriever and the response engine (P7, spec §7.13).

Course topic: Chatbots — template filling and retrieval-based responses
(text similarity). The ``slow`` test is the P7 acceptance check: no "{{" in
1,000 responses rendered for TEST instructions.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import pytest

from chatbot.config import load_company_info, load_config, load_intents_schema
from chatbot.response import templates as T
from chatbot.response.engine import ResponseEngine, company_facts, placeholder_default
from chatbot.response.retriever import ResponseRetriever

PAIRS = pd.DataFrame({
    "text": ["cancel my order", "i want to cancel the purchase", "where is my package", "track order please"],
    "intent": ["cancel_order", "cancel_order", "track_order", "track_order"],
    "response": ["I've understood you want to cancel order {{Order Number}}. Contact {{Customer Support Phone Number}}.",
                 "Sure, cancelling is easy.",
                 "You can track it in {{Online Order Interaction}}.",
                 "Track {{Tracking Number}} on {{Login Page URL}} or ask {{Customer Support Team}}."],
})


@pytest.fixture(scope="module")
def engine() -> ResponseEngine:
    return ResponseEngine(copy.deepcopy(load_config()), retriever=ResponseRetriever().fit(PAIRS), seed=1)


# --- templates ------------------------------------------------------------------------------------

def test_every_required_kind_has_two_variants_or_more() -> None:
    kinds = T.required_kinds(load_intents_schema())
    missing = sorted(k for k in kinds if k not in T.TEMPLATES)
    assert not missing, missing
    few = [k for k in kinds if len(T.TEMPLATES[k]) < 2 and not k.startswith(("invalid_", "ask_city", "ask_country"))
           and not k.endswith(("_not_found", "_unknown_email", "_not_allowed"))]
    assert not few, few


def test_every_template_renders_without_braces(engine: ResponseEngine) -> None:
    for kind, variants in T.TEMPLATES.items():
        for v in variants:
            out = engine.fill_markers(v, {})
            assert "{" not in out and "}" not in out and out, (kind, out)


def test_render_fills_context_and_company_facts(engine: ResponseEngine) -> None:
    eng = ResponseEngine(engine.cfg, retriever=None, seed=0)
    eng.rng = None                                                 # first variant, deterministic
    assert eng.render("confirm_cancel_order", order_number="ORD-100234") == \
        "Just to confirm: you want to cancel order ORD-100234?"
    out = eng.render("cancel_order_success", order_number="ORD-100234")
    facts = company_facts(load_company_info())
    assert facts["refund_processing"] in out
    assert eng.render("greeting").startswith(f"Hi, I'm {facts['bot_name']}")
    assert eng.render("no_such_kind") == T.TEMPLATES["fallback"][0]
    assert facts["payment_methods"].count(",") >= 2 and " and " in facts["payment_methods"]


def test_template_choice_is_seeded() -> None:
    a = [T.choose("goodbye", random.Random(7)) for _ in range(3)]
    b = [T.choose("goodbye", random.Random(7)) for _ in range(3)]
    assert a == b and T.choose("goodbye") == T.TEMPLATES["goodbye"][0]


# --- placeholders ----------------------------------------------------------------------------------

def test_fill_placeholders_chain(engine: ResponseEngine) -> None:
    company = load_company_info()
    text = ("Hi {{Client First Name}} {{Client Last Name}}, order {{Order Number}} for {{Delivery City}}. "
            "Call {{Customer Support Phone Number}}, open {{Settings}}, see {{Login Page URL}}, "
            "check {{Tracking Number}} or {{Forgot PIN}}.")
    out = engine.fill_placeholders(text, {"order_number": "ORD-100234", "customer_name": "Sara Ali"})
    assert out.startswith("Hi Sara Ali, order ORD-100234 for ")                     # slot echoes
    assert company["placeholder_values"]["Customer Support Phone Number"] in out    # company fact
    assert company["generic_placeholder_fallbacks"]["Delivery City"] in out          # generic fallback
    assert company["account_page_url"] in out and "your tracking number" in out and "Forgot PIN" in out
    assert "{{" not in out


def test_placeholder_default_rules() -> None:
    company = load_company_info()
    assert placeholder_default("Account Recovery Page URL", company) == company["account_page_url"]
    assert placeholder_default("Feedback Email Address", company) == company["support"]["email"]
    assert placeholder_default("Toll-Free Number", company) == company["support"]["phone"]
    assert placeholder_default("Order Status", company) == "your order status"
    assert placeholder_default("Reset PIN", company) == "Reset PIN"


def test_unclosed_placeholder_is_refused(engine: ResponseEngine) -> None:
    with pytest.raises(AssertionError):
        engine.fill_placeholders("broken {{Order Number")


# --- trimming and personalisation -----------------------------------------------------------------------

def test_trim_counts_sentences_and_keeps_lists_whole(engine: ResponseEngine) -> None:
    prose = "One. Two. Three. Four."
    assert engine.trim(prose, 2) == "One. Two."
    text = "Sure. Follow these steps:\n\n1. Sign in. Then wait.\n2. Open Orders.\n3. Click Cancel.\n\nDone. Bye."
    out = engine.trim(text, 3)
    assert out.splitlines()[-1] == "3. Click Cancel." and "1. Sign in. Then wait." in out   # list finished, not cut
    assert "Done." not in out
    assert engine.trim("Only one.", 6) == "Only one."


def test_personalize_at_most_every_three_turns(engine: ResponseEngine) -> None:
    text, used = engine.personalize("Hello! How can I help?", "Sara", bot_turn=0, last_personalized_turn=None)
    assert used and text == "Hello Sara, How can I help?"
    assert engine.personalize("You can track it online.", "Sara", 2, 0) == ("You can track it online.", False)
    text, used = engine.personalize("You can track it online.", "Sara", 3, 0)
    assert used and text == "Sara, you can track it online."
    assert engine.personalize("I've cancelled it.", "Sara", 9, None)[0] == "Sara, I've cancelled it."
    assert engine.personalize("NovaTech ships fast.", "Sara", 9, None)[0] == "Sara, NovaTech ships fast."
    assert engine.personalize("Thanks Sara!", "Sara", 9, None) == ("Thanks Sara!", False)


# --- retriever ------------------------------------------------------------------------------------------

def test_retriever_picks_nearest_instruction_within_intent(engine: ResponseEngine) -> None:
    r = engine.retriever
    assert r.best_response("track_order", "where is my package now") == PAIRS.response[2]
    assert r.best_response("cancel_order", "please cancel the purchase") == PAIRS.response[1]
    assert r.best_response("greeting", "hi") is None and not r.has_intent("greeting")


def test_retriever_tie_goes_to_shortest(engine: ResponseEngine) -> None:
    assert engine.retriever.best_response("cancel_order", "zzz unrelated") == "Sure, cancelling is easy."


def test_retriever_save_load(engine: ResponseEngine, tmp_path) -> None:
    path = engine.retriever.save(tmp_path / "r.pkl")
    loaded = ResponseRetriever.load(path)
    assert loaded.best_response("track_order", "where is my package") == engine.retriever.best_response(
        "track_order", "where is my package")


def test_respond_end_to_end(engine: ResponseEngine) -> None:
    text, used = engine.respond("cancel_order", "cancel my order", {"order_number": "ORD-100234"}, "Sara")
    assert used and text.startswith("Sara, I've understood you want to cancel order ORD-100234.")
    assert "{{" not in text
    assert engine.respond("greeting", "hi") is None


def test_missing_retriever_means_templates_only() -> None:
    cfg = copy.deepcopy(load_config())
    cfg["paths"] = {**cfg["paths"], "models": "does/not/exist"}
    eng = ResponseEngine(cfg)
    assert eng.retriever is None and eng.respond("track_order", "where is it") is None


# --- P7 acceptance -----------------------------------------------------------------------------------------

@pytest.mark.slow
def test_no_braces_in_1000_rendered_responses() -> None:
    from chatbot.config import get_path

    try:
        retriever = ResponseRetriever.load()
    except FileNotFoundError:
        pytest.skip("run python scripts/train_all.py --only response")
    eng = ResponseEngine(retriever=retriever, seed=42)
    test = pd.read_csv(get_path("processed") / "intent_test.csv")
    test = test[test["intent"].isin(retriever.intents_covered())].sample(1000, random_state=42)
    slots_options = [{}, {"order_number": "ORD-100234", "customer_name": "Sara Ali", "city": "Giza"}]
    rendered = 0
    for i, row in enumerate(test.itertuples()):
        out = eng.respond(row.intent, row.text, slots_options[i % 2], "Sara", bot_turn=i, last_personalized_turn=i - 1)
        assert out is not None
        assert "{{" not in out[0] and "}}" not in out[0], out[0]
        rendered += 1
    assert rendered == 1000


def test_gpu_profile_attaches_the_biencoder(monkeypatch) -> None:
    import chatbot.qa.biencoder as be

    class Stub:
        def encode(self, texts):
            return np.array([[float("cancel" in t), float("track" in t or "where" in t), 0.1] for t in texts])

        def encode_cached(self, texts, path):
            return self.encode(texts)

    monkeypatch.setattr(be, "gpu_biencoder", lambda cfg, setting="": Stub())
    eng = ResponseEngine(copy.deepcopy(load_config()), retriever=None)
    r = ResponseRetriever().fit(PAIRS)
    eng._attach_biencoder(r)
    assert isinstance(r.encoder, Stub) and r.embeddings.shape == (4, 3)
    assert r.best_response("track_order", "where is it") in set(PAIRS.response[2:])
    monkeypatch.setattr(be, "gpu_biencoder", lambda cfg, setting="": None)              # CPU profile / no model
    r2 = ResponseRetriever().fit(PAIRS)
    eng._attach_biencoder(r2)
    assert r2.encoder is None
