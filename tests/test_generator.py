"""Tests for the FLAN-T5 response generator and its use by the response engine (P-G4, spec §18.8).

Course topic: Transformers — encoder-decoder (Seq2Seq) generation. Source /
target construction, the tokenizer fix for placeholders, the training code
(on a tiny T5 on the CPU) and the guarded use by the response engine are
tested without the trained model; the ``slow`` + ``gpu`` tests use the
trained generator.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chatbot.config import load_config
from chatbot.response.engine import ResponseEngine
from chatbot.response.generator import (ADDED_TOKENS, GuardedGenerator, build_pairs, build_source, clean_generated,
                                        format_known, placeholders_in, template_slots)
from chatbot.response.guardrails import Guardrails
from chatbot.response.retriever import ResponseRetriever


# --- source / target ----------------------------------------------------------------------------------

def test_build_source_format() -> None:
    assert build_source("cancel_order", "  cancel   ORD-100234 ", {"order_number": "ORD-100234", "city": ""}) == \
        "intent: cancel_order | customer: cancel ORD-100234 | known: order_number=ORD-100234"
    assert build_source("delivery_period", "how long?", None).endswith("| known: none")
    assert format_known({"b": "2", "a": "1"}) == "a=1; b=2"


def test_template_slots_aligns_instruction_and_template() -> None:
    assert template_slots("question about cancelling order ORD-100298",
                          "question about cancelling order {{Order Number}}") == {"order_number": "ORD-100298"}
    assert template_slots("I need invoice INV-2026-00012 for Sara Ali", "I need invoice {{Invoice Number}} for {{Person Name}}") \
        == {"invoice_number": "INV-2026-00012", "customer_name": "Sara Ali"}
    assert template_slots("help with my account", "help with my {{Account Type}} account") == {}   # no match
    assert template_slots("plain text", "plain text") == {}


def test_build_pairs_keeps_placeholders_and_trims() -> None:
    eng = ResponseEngine(copy.deepcopy(load_config()), retriever=None, generator=None)
    long = " ".join(f"Sentence {i} about {{{{Order Number}}}}." for i in range(12))
    df = pd.DataFrame({"text": ["cancel ORD-100001"], "intent": ["cancel_order"], "category": ["ORDER"],
                       "template": ["cancel {{Order Number}}"], "response": [long]})
    (pair,) = build_pairs(df, eng)
    assert pair["source"] == "intent: cancel_order | customer: cancel ORD-100001 | known: order_number=ORD-100001"
    assert "{{Order Number}}" in pair["target"] and pair["target"].count("Sentence") == eng.max_sentences


def test_clean_generated_fixes_spacing_around_added_tokens() -> None:
    raw = 'Sure!{{ Order Number}} is ready\n 1. Go to{{ Website URL}}\n 2. Click "{{Settings}} ".{{Salutation}}{{Client Last Name}}'
    out = clean_generated(raw)
    assert out == 'Sure! {{Order Number}} is ready\n1. Go to {{Website URL}}\n2. Click "{{Settings}}". {{Salutation}} {{Client Last Name}}'
    assert placeholders_in(out) == ["Order Number", "Website URL", "Settings", "Salutation", "Client Last Name"]


@pytest.mark.slow
def test_tokenizer_round_trip_keeps_braces_and_newlines() -> None:
    from transformers import AutoTokenizer

    from chatbot.response.generator import add_generator_tokens

    try:
        tok = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("flan-t5-base tokenizer not cached")
    text = "Cancel {{Order Number}} as follows:\n\n1. Open {{Online Order Interaction}}.\n2. Confirm."
    plain = clean_generated(tok.decode(tok(text_target=text).input_ids, skip_special_tokens=True))
    assert "{{" not in plain and "\n" not in plain                 # the problem: braces and newlines are lost
    assert add_generator_tokens(tok) == len(ADDED_TOKENS)
    assert clean_generated(tok.decode(tok(text_target=text).input_ids, skip_special_tokens=True)) == text
    assert max(tok.convert_tokens_to_ids(list(ADDED_TOKENS))) < 32128   # fits in T5's unused embedding rows


# --- training code on a tiny T5 -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_t5_dir(tmp_path_factory) -> Path:
    import torch
    from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

    try:
        tok = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("flan-t5-base tokenizer not cached")
    d = tmp_path_factory.mktemp("tiny_t5")
    tok.save_pretrained(d)
    torch.manual_seed(0)
    T5ForConditionalGeneration(T5Config(vocab_size=32128, d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=2,
                                        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
                                        tie_word_embeddings=False)).save_pretrained(d)
    return d


def test_finetune_generator_runs_saves_and_generates(tiny_t5_dir: Path, tmp_path: Path) -> None:
    from chatbot.response.generator import ResponseGenerator, finetune_generator

    cfg = copy.deepcopy(load_config())
    cfg["hardware"] = {**cfg["hardware"], "device": "cpu", "precision": "fp32"}
    cfg["paths"] = {**cfg["paths"], "models": str(tmp_path)}
    cfg["gpu"]["generator"] = {**cfg["gpu"]["generator"], "model": str(tiny_t5_dir), "epochs": 1, "batch_size": 2,
                               "grad_accum": 1, "val_generate_samples": 2, "max_new_tokens": 8, "num_beams": 1,
                               "gradient_checkpointing": False}
    pairs = [{"source": build_source("cancel_order", f"cancel order ORD-10000{i}", {}),
              "target": "Sure, I will cancel {{Order Number}}.\n1. Open {{Online Order Interaction}}."} for i in range(6)]
    info = finetune_generator(cfg, pairs, pairs[:3])
    out = tmp_path / "generator"
    assert (out / "config.json").exists() and (out / "generator_meta.json").exists()
    assert not (tmp_path / "generator_runs").exists()            # checkpoints removed
    assert info["epochs_run"] == 1 and info["precision"] == "fp32"
    assert info["training_placeholders"] == ["Online Order Interaction", "Order Number"]
    gen = ResponseGenerator(cfg)
    assert gen.load() and gen.training_placeholders == {"Online Order Interaction", "Order Number"}
    texts = gen.generate([pairs[0]["source"], pairs[1]["source"]])
    assert len(texts) == 2 and all(isinstance(t, str) for t in texts)


def test_prepare_added_rows_does_not_shrink_or_tie(tiny_t5_dir: Path) -> None:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from chatbot.response.generator import add_generator_tokens, prepare_added_rows

    tok = AutoTokenizer.from_pretrained(tiny_t5_dir)
    add_generator_tokens(tok)
    model = AutoModelForSeq2SeqLM.from_pretrained(tiny_t5_dir)
    ids = prepare_added_rows(model, tok)
    emb = model.get_input_embeddings().weight
    assert ids == [32100, 32101, 32102] and emb.shape[0] == 32128          # unused rows used, nothing resized
    assert np.allclose(emb[ids[0]].detach().numpy(), emb[: ids[0]].mean(0).detach().numpy(), atol=1e-5)


@pytest.mark.slow
def test_prepare_added_rows_keeps_flan_t5_working() -> None:
    """Regression: resize_token_embeddings shrank FLAN-T5 and tied its LM head (loss 3 -> 360)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from chatbot.response.generator import add_generator_tokens, prepare_added_rows

    try:
        tok = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base", local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("flan-t5-base not cached")
    add_generator_tokens(tok)
    x = tok("translate English to German: How old are you?", return_tensors="pt")
    y = tok(text_target="Wie alt bist du?", return_tensors="pt").input_ids
    with torch.no_grad():
        before = float(model(**x, labels=y).loss)
        prepare_added_rows(model, tok)
        after = float(model(**x, labels=y).loss)
    assert model.get_output_embeddings().weight.data_ptr() != model.get_input_embeddings().weight.data_ptr()
    assert after == pytest.approx(before, abs=1e-4) and after < 10


def test_missing_generator_is_unavailable(tmp_path: Path) -> None:
    from chatbot.response.generator import ResponseGenerator

    gen = ResponseGenerator(copy.deepcopy(load_config()), path=tmp_path / "nothing")
    assert gen.load() is False
    with pytest.raises(RuntimeError):
        gen.generate(["intent: x | customer: y | known: none"])


# --- guarded use by the engine ------------------------------------------------------------------------

PAIRS = pd.DataFrame({
    "text": ["what payment methods do you accept", "how long does delivery take", "cancel my order"],
    "intent": ["check_payment_methods", "delivery_period", "cancel_order"],
    "response": ["We accept several payment methods; see {{Online Payment Interaction}}.",
                 "Delivery takes 2–5 business days in Egypt.",
                 "I can help you cancel order {{Order Number}}."],
})


class StubGenerator:
    """Returns a fixed reply per intent; records the calls."""

    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.calls: list[str] = []
        self.cfg = copy.deepcopy(load_config())
        self.training_placeholders = {"Online Payment Interaction"}

    def generate_for(self, intent: str, text: str, slots: dict | None = None) -> str:
        self.calls.append(intent)
        return self.replies[intent]


class StubEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        v = [[1.0, 0.0] if ("pay" in t.lower() or "deliver" in t.lower()) else [0.0, 1.0] for t in texts]
        return np.asarray(v, dtype=np.float32)


@pytest.fixture()
def engine_with_stub() -> tuple[ResponseEngine, StubGenerator]:
    cfg = copy.deepcopy(load_config())
    eng = ResponseEngine(cfg, retriever=ResponseRetriever().fit(PAIRS), seed=0, generator=None,
                         intent_classifier=lambda t: "check_payment_methods")
    stub = StubGenerator({"check_payment_methods": "You can pay by credit card, PayPal or Fawry in {{Online Payment Interaction}}.",
                          "delivery_period": "Delivery takes 3 business days, guaranteed!",   # 3 days: not a fact
                          "cancel_order": "Cancelled {{Order Number}}."})
    guards = Guardrails(cfg, engine=eng, encoder=StubEncoder(), classify=lambda t: "check_payment_methods",
                        training_placeholders=stub.training_placeholders)
    eng._generator = GuardedGenerator(stub, guards, cfg)       # type: ignore[arg-type]
    return eng, stub


def test_engine_uses_the_generator_when_guardrails_pass(engine_with_stub) -> None:
    eng, stub = engine_with_stub
    text, _ = eng.respond("check_payment_methods", "what payment methods do you accept")
    assert eng.last_source == "generator" and "PayPal or Fawry" in text and "Payments section" in text
    assert eng._generator.stats()["used"] == 1


def test_engine_falls_back_to_retrieval_on_rejection(engine_with_stub) -> None:
    eng, stub = engine_with_stub
    text, _ = eng.respond("delivery_period", "how long does delivery take")
    assert eng.last_source == "retrieval" and text == "Delivery takes 2–5 business days in Egypt."
    assert eng._generator.rejections["unsupported_number"] == 1


def test_action_intents_never_use_the_generator(engine_with_stub) -> None:
    eng, stub = engine_with_stub
    text, _ = eng.respond("cancel_order", "cancel my order", {"order_number": "ORD-100234"})
    assert eng.last_source == "retrieval" and "ORD-100234" in text and stub.calls == []


def test_no_classifier_means_no_generation() -> None:
    cfg = copy.deepcopy(load_config())
    eng = ResponseEngine(cfg, retriever=ResponseRetriever().fit(PAIRS), seed=0)      # generator "auto", no classifier
    eng.respond("check_payment_methods", "what payment methods do you accept")
    assert eng.last_source == "retrieval" and eng._generator == "auto"


def test_generator_failure_keeps_the_retrieved_reply(engine_with_stub) -> None:
    eng, stub = engine_with_stub

    def boom(*a, **k):
        raise RuntimeError("CUDA error")

    stub.generate_for = boom      # type: ignore[method-assign]
    text, _ = eng.respond("check_payment_methods", "what payment methods do you accept")
    assert eng.last_source == "retrieval" and text.startswith("We accept several payment methods")


def test_generator_cuda_failure_moves_to_cpu_and_retries(engine_with_stub) -> None:
    """P-G5: a CUDA failure switches CUDA off, moves the models to the CPU and the generation is retried once."""
    from chatbot import hw

    eng, stub = engine_with_stub
    real = stub.generate_for
    calls = []

    def once(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return real(*a, **k)

    stub.generate_for = once      # type: ignore[method-assign]
    eng.respond("check_payment_methods", "what payment methods do you accept")
    assert eng.last_source == "generator" and len(calls) == 2 and hw.cuda_disabled() is not None


def test_cpu_profile_never_builds_the_generator(monkeypatch) -> None:
    cfg = copy.deepcopy(load_config())
    cfg["hardware"]["profile"] = "cpu"
    eng = ResponseEngine(cfg, retriever=ResponseRetriever().fit(PAIRS), seed=0, intent_classifier=lambda t: "x")
    eng.respond("check_payment_methods", "what payment methods do you accept")
    assert eng._generator is None and eng.last_source == "retrieval"


def test_train_all_has_pg4_steps() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_all", Path(__file__).resolve().parents[1] / "scripts" / "train_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    steps = list(mod.STEPS)
    assert steps.index("response") < steps.index("generator") < steps.index("response_eval")
    assert "summary_eval" in steps


# --- trained generator --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def trained() -> tuple:
    from chatbot import hw
    from chatbot.response.generator import ResponseGenerator, is_trained

    cfg = copy.deepcopy(load_config())
    if not hw.cuda_available() or not is_trained(cfg):
        pytest.skip("trained generator / CUDA not available")
    gen = ResponseGenerator(cfg)
    assert gen.load()
    return cfg, gen


@pytest.mark.slow
@pytest.mark.gpu
def test_trained_generator_writes_placeholders_not_numbers(trained) -> None:
    cfg, gen = trained
    out = gen.generate([build_source("cancel_order", "I want to cancel order ORD-100234", {"order_number": "ORD-100234"}),
                        build_source("check_payment_methods", "what payment options do you have", {}),
                        build_source("recover_password", "I forgot my password", {})])
    assert all(o.strip() for o in out)
    assert "{{Order Number}}" in out[0] and "100234" not in out[0]      # placeholders, not copied values
    assert gen.meta["val_rougeL"] > 0.3


@pytest.mark.slow
@pytest.mark.gpu
def test_no_guardrail_leaks_on_trained_generator_outputs(trained) -> None:
    """Every ACCEPTED reply satisfies every guardrail invariant, checked independently (zero leaks)."""
    from chatbot.response.generator import intent_types
    from chatbot.response.guardrails import EMAIL_RE, URL_RE, count_sentences, quantities_in
    from chatbot.response.retriever import load_bitext_pairs

    cfg, gen = trained
    eng = ResponseEngine(cfg, generator=None)
    if eng.retriever is None:
        pytest.skip("response retriever not trained")
    guards = Guardrails(cfg, engine=eng, encoder=StubEncoderAlways(), classify=lambda t: "out_of_scope",
                        training_placeholders=gen.training_placeholders)
    info = {i for i, t in intent_types(cfg).items() if t == "INFO"}
    rows = load_bitext_pairs(cfg, "val")
    rows = rows[rows["intent"].isin(info)].sample(60, random_state=0)
    sources = [build_source(i, t, {}) for i, t in zip(rows["intent"], rows["text"])]
    accepted = 0
    for (intent, text), out in zip(zip(rows["intent"], rows["text"]), gen.generate(sources)):
        res = guards.check(out, intent, eng.retriever.best_response(intent, text), {})
        if not res.ok:
            continue
        accepted += 1
        assert all(name in guards.known_placeholders for name in placeholders_in(out))
        assert not [q for q in quantities_in(res.filled) if q not in guards.fact_quantities]
        assert 1 <= count_sentences(res.filled) <= 8
        assert all(e.endswith("@novatech.example") for e in (m.group(0) for m in EMAIL_RE.finditer(res.filled)))
        assert all("novatech.example" in m.group(0).lower() for m in URL_RE.finditer(EMAIL_RE.sub(" ", res.filled)))
    assert accepted > 0


class StubEncoderAlways:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)
