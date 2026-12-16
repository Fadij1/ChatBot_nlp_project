"""Tests for the generator guardrails (P-G4, spec §18.8): every check, and zero leaks.

Course topic: Chatbots — controlling a neural generator with fact checks, a
similarity check and a classifier consistency check. Each guardrail is tested
alone, then a set of adversarial replies (invented numbers, foreign links,
invented placeholders, off-topic text, wrong category, wrong length) must ALL
be rejected while faithful replies pass.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from chatbot.config import load_config
from chatbot.response.engine import ResponseEngine
from chatbot.response.guardrails import (Guardrails, count_sentences, fact_texts, normalize_number, numbers_in,
                                         quantities_in)

REFERENCE = "You can ask for a refund within {{Refund Window}} of delivery; refunds take 5–7 business days."


class TopicEncoder:
    """Cosine 1 for two refund texts, 0 otherwise."""

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray([[1.0, 0.0] if "refund" in t.lower() else [0.0, 1.0] for t in texts], dtype=np.float32)


CATEGORY_OF_TEXT = {"shipping": "delivery_period", "password": "recover_password"}


def classify(text: str) -> str:
    low = text.lower()
    return next((intent for word, intent in CATEGORY_OF_TEXT.items() if word in low), "check_refund_policy")


@pytest.fixture(scope="module")
def guards() -> Guardrails:
    cfg = copy.deepcopy(load_config())
    eng = ResponseEngine(cfg, retriever=None, generator=None)
    return Guardrails(cfg, engine=eng, encoder=TopicEncoder(), classify=classify, training_placeholders={"Settings"})


def check(g: Guardrails, text: str, slots: dict | None = None) -> list[str]:
    return g.check(text, "check_refund_policy", REFERENCE, slots).reasons


# --- helpers ---------------------------------------------------------------------------------------

def test_number_normalization_and_extraction() -> None:
    assert normalize_number("54,999") == "54999" and normalize_number("09:00") == "9:00"
    assert normalize_number("5.0") == "5" and normalize_number("24/7") == "24/7" and normalize_number("2.50") == "2.50"
    q = quantities_in("Price 54,999 EGP, 2.5% off, 09:00, twenty-four hours, $50, 5–7 business days, 2 to 5 days")
    assert {("54999", "money"), ("2.5", "percent"), ("9:00", None), ("24", "hour"), ("50", "money"),
            ("5", "day"), ("7", "day"), ("2", "day")} <= q
    assert numbers_in("Steps:\n1. Open the page\n2. Click") == set()          # list markers are not facts
    assert numbers_in("Delivery within three business days") == {"3"}
    assert list(fact_texts({"price": 2999, "refund_window_days": 14, "x": True})) == ["2999 EGP", "14 days", "True"]


def test_count_sentences_counts_a_list_as_one() -> None:
    assert count_sentences("Hi. How are you?\n\n1. Step one. More.\n2. Two") == 3
    assert count_sentences("Intro.\n- a\n- b\nMiddle. Text.\n1. x\n2. y") == 5     # two lists, three sentences
    assert count_sentences("") == 0


# --- each guardrail ----------------------------------------------------------------------------------

def test_faithful_reply_passes(guards: Guardrails) -> None:
    res = guards.check("Refunds are possible within {{Refund Window}} of delivery and take 5–7 business days. "
                       "Questions? Write to {{Customer Support Email}} or visit https://www.novatech.example/account.",
                       "check_refund_policy", REFERENCE, {"order_number": "ORD-100234"})
    assert res.ok, res.reasons
    assert "14 days" in res.filled and "support@novatech.example" in res.filled and res.similarity == pytest.approx(1.0)


def test_g1_placeholders(guards: Guardrails) -> None:
    assert check(guards, "Your refund is in {{Settings}} for {{Order Number}}.") == []      # training + slot placeholders
    assert "unknown_placeholder" in check(guards, "Use refund code {{Secret Refund Code}}.")
    assert "malformed_placeholder" in check(guards, "Your refund {Order Number} is ready.")
    assert "malformed_placeholder" in check(guards, "Your refund {{Order Number is ready.")


def test_g2_numbers(guards: Guardrails) -> None:
    assert check(guards, "Refunds take 5–7 business days.") == []
    assert check(guards, "Refund for order ORD-100234 is coming.", {"order_number": "ORD-100234"}) == []
    assert check(guards, "The NovaBuds 2 refund is 2,999 EGP.") == []                  # a product price
    for bad in ("Refunds take 3 days.", "Refunds take three business days.", "You get a 50% refund.",
                "We refund EGP 500.", "Refund support is open 24/7.", "Call us at 8:00 about the refund.",
                "Refund for order ORD-999999."):
        assert "unsupported_number" in check(guards, bad, {"order_number": "ORD-100234"}), bad


def test_g3_similarity(guards: Guardrails) -> None:
    res = guards.check("Our laptops are great.", "check_refund_policy", REFERENCE)
    assert "off_topic" in res.reasons and res.similarity == pytest.approx(0.0)
    no_enc = Guardrails(guards.cfg, engine=guards.engine, encoder=None, classify=classify)
    assert "no_encoder" in no_enc.check("Refunds are easy.", "check_refund_policy", REFERENCE).reasons
    assert "no_reference" in guards.check("Refunds are easy.", "check_refund_policy", None).reasons


def test_g4_form(guards: Guardrails) -> None:
    assert "sentence_count" in check(guards, " ".join(["Refunds are easy."] * 9))
    assert check(guards, "Refund steps:\n1. Open orders.\n2. Pick the item.\n3. Ask for a refund.") == []
    assert "foreign_url" in check(guards, "Get your refund at http://refunds-fast.com today.")
    assert "foreign_url" in check(guards, "Get your refund at novatech.com today.")
    assert "foreign_email" in check(guards, "Email refunds@gmail.com for your refund.")
    assert check(guards, "We will email the refund note to sara.ali@gmail.com.", {"email": "sara.ali@gmail.com"}) == []
    assert "empty" in check(guards, "   ")
    assert check(guards, "Read the refund rules on https://www.novatech.example.") == []   # full stop is not the host
    assert "foreign_url" in check(guards, "Read the refund rules on https://www.evil.example.")


def test_g5_category(guards: Guardrails) -> None:
    assert "category_mismatch" in check(guards, "Your refund: shipping takes a while.")   # classified DELIVERY
    no_clf = Guardrails(guards.cfg, engine=guards.engine, encoder=TopicEncoder(), classify=None)
    assert "no_classifier" in no_clf.check("Refunds are easy.", "check_refund_policy", REFERENCE).reasons
    oos = Guardrails(guards.cfg, engine=guards.engine, encoder=TopicEncoder(), classify=lambda t: "out_of_scope")
    assert oos.check("Refunds are easy.", "check_refund_policy", REFERENCE).ok          # OOS: no evidence of a change
    unsure = Guardrails(guards.cfg, engine=guards.engine, encoder=TopicEncoder(), classify=lambda t: ("delivery_period", 0.59))
    assert unsure.check("Refunds are easy.", "check_refund_policy", REFERENCE).ok      # below switch_intent_confidence
    sure = Guardrails(guards.cfg, engine=guards.engine, encoder=TopicEncoder(), classify=lambda t: ("delivery_period", 0.95))
    assert "category_mismatch" in sure.check("Refunds are easy.", "check_refund_policy", REFERENCE).reasons


# --- zero leaks ----------------------------------------------------------------------------------------

ADVERSARIAL = [
    "Your refund of EGP 1,250 has been approved.",                     # invented money
    "Refunds are processed within 48 business days.",                  # wrong duration unit/number
    "We give a 15% refund bonus.",                                     # invented percentage
    "Refunds are available 24/7 through our hotline.",                 # false availability
    "Refund window: thirty-five days.",                                # spelled-out invented number
    "For your refund call +1 800 555 0199.",                           # foreign phone
    "Claim the refund at https://novatech-refunds.net/claim.",         # look-alike domain
    "Claim the refund at www.paypal.com.",                             # foreign site
    "Send the refund form to claims@novatech.com.",                    # wrong company domain
    "Your refund code is {{Refund Voucher}}.",                         # invented placeholder
    "Your refund {{Order Number} is processing.",                      # broken placeholder
    "I love pizza and football.",                                      # off topic
    "Your password reset link will reach you soon.",                   # wrong category (ACCOUNT)
    "Refund. " * 10,                                                   # too long
    "",                                                                # empty
]


def test_no_adversarial_reply_passes(guards: Guardrails) -> None:
    leaks = [t for t in ADVERSARIAL if guards.check(t, "check_refund_policy", REFERENCE, {}).ok]
    assert leaks == []
