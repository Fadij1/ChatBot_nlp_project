"""Tests for chatbot.config and the consistency of the config/*.json files.

Course topic: Practical tools — configuration and reproducibility (R5).
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from chatbot import config as config_mod
from chatbot.config import (
    PROJECT_ROOT,
    get_path,
    load_company_info,
    load_config,
    load_intents_schema,
    set_global_seed,
)

KB_DOCS = {
    "refund_policy", "return_policy", "shipping_and_delivery", "cancellation_policy",
    "payment_methods", "warranty_policy", "account_management", "password_and_security",
    "invoices_and_billing", "technical_troubleshooting", "newsletter_and_privacy",
    "contact_and_support_hours",
}
BITEXT_INTENTS = {
    "cancel_order", "change_order", "change_shipping_address", "check_cancellation_fee",
    "check_invoice", "check_payment_methods", "check_refund_policy", "complaint",
    "contact_customer_service", "contact_human_agent", "create_account", "delete_account",
    "delivery_options", "delivery_period", "edit_account", "get_invoice", "get_refund",
    "newsletter_subscription", "payment_issue", "place_order", "recover_password",
    "registration_problems", "review", "set_up_shipping_address", "switch_account",
    "track_order", "track_refund",
}
EXTRA_INTENTS = {"technical_issue", "warranty_claim", "greeting", "goodbye", "thanks",
                 "affirm", "deny", "out_of_scope"}
BACKEND_ACTIONS = {"get_order_status", "cancel_order", "update_address", "save_default_address",
                   "get_invoice_info", "send_invoice", "get_refund_status",
                   "send_password_reset", "toggle_newsletter"}


def test_load_config_is_cached_and_has_core_keys() -> None:
    cfg = load_config()
    assert cfg is load_config()
    assert cfg["seed"] == 42
    for key in ("hardware", "paths", "dataset", "preprocessing", "pos", "word2vec", "intent",
                "slots", "similarity", "kb_qa", "sentiment", "escalation", "response",
                "handoff", "gpu"):
        assert key in cfg, key


def test_config_has_full_gpu_block() -> None:
    gpu = load_config()["gpu"]
    assert gpu["seeds"] == [42, 1337, 2026]
    for key in ("bigru", "bilstm_slots", "intent_roberta", "intent_deberta", "slots_bert",
                "joint", "biencoder", "reranker", "reader", "generator", "sentiment",
                "summarizer"):
        assert key in gpu, key


def test_keep_words_keep_negations() -> None:
    keep = set(load_config()["preprocessing"]["keep_words"])
    assert {"not", "no", "don't", "can't"} <= keep


def test_load_config_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.json")


def test_get_path_resolves_against_project_root() -> None:
    assert get_path("data") == PROJECT_ROOT / "data"
    assert get_path("kb") == PROJECT_ROOT / "data" / "kb"
    assert get_path("models").is_absolute()
    with pytest.raises(KeyError):
        get_path("does_not_exist")


def test_set_global_seed_is_reproducible() -> None:
    set_global_seed(123)
    a = (random.random(), np.random.rand())
    set_global_seed(123)
    b = (random.random(), np.random.rand())
    assert a == b


def test_set_global_seed_defaults_to_config_seed(monkeypatch) -> None:
    seen: list[int] = []
    monkeypatch.setattr(config_mod, "seed_everything", seen.append)
    set_global_seed()
    assert seen == [42]


def test_intents_schema_has_35_consistent_intents() -> None:
    schema = load_intents_schema()
    intents = schema["intents"]
    slots = set(schema["slots"])
    assert set(intents) == BITEXT_INTENTS | EXTRA_INTENTS
    assert len(intents) == 35
    for name, spec in intents.items():
        assert spec["type"] in {"INFO", "ACTION", "TICKET", "ESCALATE", "META"}, name
        assert set(spec["required_slots"]) <= slots, name
        assert set(spec["optional_slots"]) <= slots, name
        assert isinstance(spec["confirm"], bool), name
        assert set(spec["kb_docs"]) <= KB_DOCS, name
        if spec["type"] == "ACTION":
            assert spec["backend_action"] in BACKEND_ACTIONS, name
        if spec["type"] == "META":
            assert spec["required_slots"] == [] and spec["backend_action"] is None, name


def test_escalation_intents_exist_in_schema() -> None:
    intents = load_intents_schema()["intents"]
    esc = load_config()["escalation"]
    assert set(esc["always_escalate_intents"]) <= set(intents)
    assert set(esc["sensitive_intents"]) <= set(intents)


def test_company_info_facts() -> None:
    info = load_company_info()
    pol = info["policies"]
    assert pol["refund_window_days"] == 14
    assert pol["warranty_months"] == 12
    assert info["support"]["hours"]["days"][0] == "Sunday"
    assert info["support"]["hours"]["start"] == "09:00"
    assert pol["delivery"]["egypt_min_days"] == 2 and pol["delivery"]["international_max_days"] == 14
    assert any(p["name"] == "NovaPhone X2" for p in info["products"])
    assert "_default" in info["generic_placeholder_fallbacks"]
    intents = set(load_intents_schema()["intents"])
    for intent, docs in info["intent_to_kb_docs"].items():
        assert intent in intents, intent
        assert set(docs) <= KB_DOCS, intent


def test_nltk_data_is_looked_up_in_the_project_first() -> None:
    """D-068: NLTK data lives in ``paths.nltk_data`` (models/nltk_data), registered when chatbot is imported."""
    import os

    import nltk.data

    import chatbot  # noqa: F401 - registers the folder
    from chatbot.config import get_path, register_nltk_data

    folder = get_path("nltk_data")
    assert folder.parts[-2:] == ("models", "nltk_data")
    assert str(folder) in os.environ["NLTK_DATA"].split(os.pathsep)
    assert nltk.data.path[0] == str(folder) or str(folder) in nltk.data.path
    before = list(nltk.data.path)
    assert register_nltk_data() == folder and nltk.data.path == before          # idempotent
    assert register_nltk_data({"paths": {}}) is None
