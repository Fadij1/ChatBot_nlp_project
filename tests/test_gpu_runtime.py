"""Tests for the GPU inference integration (P-G5, spec §18.10) and E9 (latency).

Course topic: NLP with Deep Learning — running the trained models at chat
time on the GPU (inference mode, mixed precision, warm-up) with an automatic
CPU fallback; Chatbots — measuring the per-turn latency of a dialogue system.
Fast tests use stub components and tiny PyTorch modules; the ``slow`` tests
load the real GPU-profile models (``gpu`` marker: they need CUDA).
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from chatbot import hw
from chatbot.config import load_config
from chatbot.nlu.pipeline import NLU, component_device
from chatbot.nlu.sentiment import SentimentAnalyzer

CUDA_FAILURE = "CUDA error: an illegal memory access was encountered"


def _chatbot_class(name: str, **attrs):
    """A class that :func:`hw.move_to_cpu` walks into (it only enters ``chatbot.*`` classes)."""
    return type(name, (), {"__module__": "chatbot.test_fake", **attrs})


Holder = _chatbot_class("Holder")


def _holder(device: str = "cpu") -> object:
    h = Holder()
    h.net = nn.Linear(4, 2).to(device).to(torch.bfloat16)
    h._device = device if device == "cpu" else "cuda"
    h.inner = Holder()
    h.inner.device = torch.device("cuda")              # a cached device that must become the CPU
    h.inner.cache = {"emb": torch.ones(2, device=device)}
    h.items = [nn.Linear(2, 2), "text", 3]
    return h


class FlakyOnce:
    """Raises ``exc`` on the first call, then returns ``value``."""

    def __init__(self, exc: BaseException, value: object) -> None:
        self.exc, self.value, self.calls = exc, value, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise self.exc
        return self.value


# --- hw: failure detection, CUDA switch, move to the CPU ------------------------------------------------

def test_is_cuda_failure() -> None:
    assert hw.is_cuda_failure(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    assert hw.is_cuda_failure(RuntimeError(CUDA_FAILURE))
    assert hw.is_cuda_failure(RuntimeError("CUBLAS_STATUS_EXECUTION_FAILED when calling cublasGemmEx"))
    assert hw.is_cuda_failure(RuntimeError("cuDNN error: CUDNN_STATUS_INTERNAL_ERROR"))
    assert not hw.is_cuda_failure(RuntimeError("shape mismatch"))
    assert not hw.is_cuda_failure(ValueError("CUDA is not a valid label"))


def test_disable_cuda_switches_every_device_choice_to_cpu(caplog) -> None:
    assert hw.cuda_disabled() is None
    assert hw.disable_cuda("test failure") is True
    assert hw.disable_cuda("again") is False                           # only the first reason is kept
    assert hw.cuda_disabled() == "test failure" and hw.cuda_available() is False
    block = {"device": "auto", "profile": "gpu"}
    assert hw.get_device(block).type == "cpu" and block["profile"] == "cpu"
    assert any("CUDA disabled after a failure" in r.message for r in caplog.records)


def test_move_to_cpu_walks_project_objects() -> None:
    h = _holder("cpu")
    moved = hw.move_to_cpu(h)
    assert moved == 2                                                    # h.net and the module in h.items
    assert h.net.weight.dtype == torch.float32 and h.net.weight.device.type == "cpu"
    assert h._device == "cpu" and h.inner.device == torch.device("cpu")
    assert h.items[1:] == ["text", 3]


def test_move_to_cpu_ignores_third_party_objects() -> None:
    other = SimpleNamespace(_device="cuda", net=nn.Linear(2, 2).to(torch.bfloat16))
    assert hw.move_to_cpu(other) == 0 and other._device == "cuda"


def test_recover_moves_registered_objects_once() -> None:
    h = _holder("cpu")
    hw.register_for_cpu_fallback(h, None)
    assert hw.recover_from_cuda_failure(ValueError("not CUDA")) is False and hw.cuda_disabled() is None
    assert hw.recover_from_cuda_failure(RuntimeError(CUDA_FAILURE)) is True
    assert hw.cuda_disabled() is not None and h._device == "cpu" and h.net.weight.dtype == torch.float32
    assert hw.recover_from_cuda_failure(RuntimeError(CUDA_FAILURE)) is False        # already on the CPU


def test_registered_objects_are_weak_references() -> None:
    import gc

    hw.register_for_cpu_fallback(_holder("cpu"))
    gc.collect()
    assert len(hw._FALLBACK_TARGETS) == 0


def test_with_cpu_fallback_retries_only_cuda_failures() -> None:
    fn = FlakyOnce(RuntimeError(CUDA_FAILURE), "ok")
    assert hw.with_cpu_fallback(fn) == "ok" and fn.calls == 2
    with pytest.raises(KeyError):
        hw.with_cpu_fallback(FlakyOnce(KeyError("x"), "ok"))

    def always():
        raise RuntimeError(CUDA_FAILURE)

    with pytest.raises(RuntimeError):                                   # CUDA already off: no second retry
        hw.with_cpu_fallback(always)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_move_to_cpu_real_cuda_module() -> None:
    h = _holder("cuda")
    hw.move_to_cpu(h)
    assert h.net.weight.device.type == "cpu" and h.inner.cache["emb"].device.type == "cpu"
    assert h.net(torch.ones(1, 4)).shape == (1, 2)


# --- NLU: stage retry, load fallback, warm-up, devices ---------------------------------------------------

class StubPre:
    def process(self, text):
        return SimpleNamespace(raw=text, cleaned=text, text_for_neural=text.lower())


class StubExtractor:
    def extract_full(self, text, pre=None, expected_slot=None, intent=None):
        return SimpleNamespace(entities={}, invalid_entities=[])


def _nlu(classifier) -> NLU:
    cfg = copy.deepcopy(load_config())
    return NLU(cfg, StubPre(), classifier, StubExtractor(), SentimentAnalyzer(cfg, use_transformer=False))


def test_parse_retries_a_stage_after_a_cuda_failure() -> None:
    pred = SimpleNamespace(intent="track_order", confidence=0.93, top_k=[("track_order", 0.93)], is_oos=False)
    clf = SimpleNamespace(predict_one=FlakyOnce(RuntimeError(CUDA_FAILURE), pred))
    r = _nlu(clf).parse("where is my order")
    assert r.intent == "track_order" and r.errors == [] and clf.predict_one.calls == 2
    assert hw.cuda_disabled() is not None


def test_classify_retries_after_a_cuda_failure() -> None:
    pred = SimpleNamespace(intent="track_order", confidence=0.9, top_k=[], is_oos=False)
    nlu = _nlu(SimpleNamespace(predict_one=FlakyOnce(torch.cuda.OutOfMemoryError("CUDA out of memory"), pred)))
    assert nlu.classify("where is my order") == ("track_order", 0.9)


def test_load_retries_on_the_cpu_after_a_cuda_failure(monkeypatch) -> None:
    stub = _nlu(SimpleNamespace(predict_one=lambda pre: None))
    stub.loaded = {"profile": "gpu"}
    build = FlakyOnce(RuntimeError(CUDA_FAILURE), stub)
    monkeypatch.setattr(NLU, "_build", classmethod(lambda cls, *a: build(*a)))
    nlu = NLU.load(cfg=copy.deepcopy(load_config()), profile="gpu")
    assert nlu is stub and build.calls == 2 and hw.cuda_disabled() is not None and "load_seconds" in nlu.loaded


def test_load_does_not_hide_other_errors(monkeypatch) -> None:
    def broken(cls, *a):
        raise FileNotFoundError("models/intent missing")

    monkeypatch.setattr(NLU, "_build", classmethod(broken))
    with pytest.raises(FileNotFoundError):
        NLU.load(cfg=copy.deepcopy(load_config()))


def test_warm_up_runs_two_parses_and_never_raises() -> None:
    seen: list[str] = []

    def predict(pre):
        seen.append(pre.raw)
        raise RuntimeError("model crashed")

    nlu = _nlu(SimpleNamespace(predict_one=predict))
    ms = nlu.warm_up()
    assert ms >= 0 and len(seen) == 2 and nlu.loaded["warm_up_ms"]


def test_component_device() -> None:
    Comp = _chatbot_class("Comp")
    c = Comp()
    assert component_device(c) == "-"                                  # no PyTorch model (TF-IDF, lexicon)
    c.members = {"a": nn.Linear(2, 2)}
    assert component_device(c) == "cpu"
    assert component_device(None) == "-"
    nlu = _nlu(SimpleNamespace(predict_one=lambda pre: None))
    assert nlu.devices() == {"intent": "-", "slot_tagger": "-", "sentiment": "-"}


def test_sentiment_retries_the_transformer_after_a_cuda_failure() -> None:
    sa = SentimentAnalyzer(copy.deepcopy(load_config()), use_transformer=False)
    sa.available = True
    sa.transformer_neg_prob = FlakyOnce(RuntimeError(CUDA_FAILURE), 0.8)       # type: ignore[method-assign]
    r = sa.score("my order never arrived and nobody answers")
    assert r.source == "transformer" and r.neg_prob == 0.8


# --- dialogue manager and response engine -----------------------------------------------------------------

def _manager(tmp_path: Path, kb=None, engine=None):
    from chatbot.backend.mock_api import MockBackend
    from chatbot.dialogue.manager import DialogueManager
    from chatbot.handoff.tickets import TicketStore

    cfg = copy.deepcopy(load_config())
    return DialogueManager(None, cfg, engine=engine or SimpleNamespace(), backend=MockBackend(cfg, persist=False),
                           kbqa=kb, tickets=TicketStore(tmp_path, cfg=cfg), sessions_dir=None,
                           abstractive_summary=False)


def test_manager_warm_up_exercises_kb_and_retriever(tmp_path: Path) -> None:
    kb = SimpleNamespace(answer=FlakyOnce(RuntimeError(CUDA_FAILURE), None))
    asked: list[tuple[str, str]] = []
    retriever = SimpleNamespace(has_intent=lambda i: True, best_response=lambda i, t: asked.append((i, t)))
    mgr = _manager(tmp_path, kb=kb, engine=SimpleNamespace(retriever=retriever))
    assert mgr.warm_up() >= 0
    assert kb.answer.calls == 2 and asked == [("delivery_options", "how long does delivery take")]


def test_manager_warm_up_never_raises(tmp_path: Path) -> None:
    def boom(*a):
        raise RuntimeError("index missing")

    mgr = _manager(tmp_path, kb=SimpleNamespace(answer=boom), engine=SimpleNamespace(retriever=None))
    assert mgr.warm_up() >= 0


def test_turn_level_cuda_failure_moves_the_models_to_the_cpu(tmp_path: Path, monkeypatch) -> None:
    from chatbot.dialogue.manager import _empty_nlu

    from chatbot.response.engine import ResponseEngine

    engine = ResponseEngine(copy.deepcopy(load_config()), retriever=None, generator=None, seed=0)
    engine._device = "cuda"                                   # stands for a model the engine holds on the GPU
    mgr = _manager(tmp_path, engine=engine)
    state, _ = mgr.new_session()

    def boom(*a):
        raise RuntimeError(CUDA_FAILURE)

    monkeypatch.setattr(mgr, "_turn", boom)
    mgr.handle(_empty_nlu("hello"), state)
    assert hw.cuda_disabled() is not None and engine._device == "cpu"          # registered by the manager


# --- CLI report --------------------------------------------------------------------------------------------

def test_runtime_report_lines(monkeypatch) -> None:
    from chatbot.cli.customer import runtime_report

    nlu = _nlu(SimpleNamespace(predict_one=lambda pre: None))
    mgr = SimpleNamespace(kbqa=None, engine=None)
    monkeypatch.setattr(hw, "cuda_available", lambda: False)
    lines = runtime_report(nlu, mgr)
    assert "devices" in lines[0] and "kb_qa" in lines[0] and "no CUDA device" in lines[1]
    hw.disable_cuda("boom")
    assert "CUDA disabled after a failure: boom" in runtime_report(nlu, mgr)[1]


# --- E9 helpers --------------------------------------------------------------------------------------------

def test_latency_stats_and_summary() -> None:
    from chatbot.evaluation.eval_latency import TurnTiming, latency_stats, summarize_timings

    s = latency_stats([10.0, 20.0, 30.0, 40.0])
    assert s["n"] == 4 and s["mean"] == 25.0 and s["max"] == 40.0 and 35.0 <= s["p95"] <= 40.0
    assert latency_stats([])["n"] == 0
    rep = summarize_timings([TurnTiming("E01", 0, 50.0, 10.0, "standard"),
                             TurnTiming("E01", 1, 450.0, 12.0, "summary")])
    assert rep["all"]["mean"] == 250.0 and rep["nlu"]["mean"] == 11.0
    assert set(rep["by_kind"]) == {"standard", "summary"}


def test_e9_configurations(tmp_path: Path) -> None:
    from chatbot.evaluation.eval_latency import CONFIGS, TARGETS_MS, config_for

    cfg = copy.deepcopy(load_config())
    cpu = config_for("cpu", cfg, tmp_path)
    assert cpu["hardware"]["profile"] == "cpu" and cpu["hardware"]["device"] == "cpu"
    off, on = config_for("gpu_no_generator", cfg, tmp_path), config_for("gpu_generator", cfg, tmp_path)
    assert off["gpu"]["generator"]["enabled"] is False and on["gpu"]["generator"]["enabled"] is True
    assert Path(on["paths"]["handoff"]).parent == tmp_path / "gpu_generator"
    assert cfg["gpu"]["generator"]["enabled"] is True                             # the input is not changed
    assert set(CONFIGS) == set(TARGETS_MS) and TARGETS_MS["gpu_no_generator"] == 250.0


def test_play_dialogues_tags_turns(tmp_path: Path) -> None:
    from datetime import datetime

    from chatbot.evaluation.eval_latency import FakeClock, play_dialogues

    class Mgr:
        engine = SimpleNamespace(_generator=SimpleNamespace(n_checked=0))

        def new_session(self):
            return SimpleNamespace(phase="IDLE", active_intent=None, events=[]), ["hi"]

        def expected_slot(self, state):
            return None

        def handle(self, nlu, state):
            if nlu == "gen":
                self.engine._generator.n_checked += 1
            elif nlu == "ticket":
                state.events.append({"type": "ticket"})
            elif nlu == "bye":
                state.phase = "CLOSED"

    nlu = SimpleNamespace(parse=lambda text, **k: text)
    clock = FakeClock(datetime(2026, 12, 14, 11, 0))
    out = play_dialogues(nlu, Mgr(), [{"id": "E01", "turns": ["hello", "gen", "ticket", "bye", "ignored"]}], clock)
    assert [t.kind for t in out] == ["standard", "generator", "summary", "standard"]
    assert clock() > datetime(2026, 12, 14, 11, 0)


def test_train_all_has_the_e9_step() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_all", Path(__file__).resolve().parents[1] / "scripts" / "train_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    steps = list(mod.STEPS)
    assert steps[-1] == "latency_eval" and steps.index("summary_eval") < steps.index("latency_eval")


# --- slow: the real GPU profile ----------------------------------------------------------------------------

@pytest.fixture()
def gpu_nlu():
    """A GPU-profile NLU, freed after the test (the E9 test measures the process-wide peak VRAM)."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    nlu = NLU.load(cfg=copy.deepcopy(load_config()), profile="gpu")
    yield nlu
    del nlu
    hw.free_gpu()


@pytest.mark.slow
@pytest.mark.gpu
def test_real_gpu_nlu_everything_on_cuda_and_warm(gpu_nlu) -> None:
    import time

    assert set(gpu_nlu.devices().values()) == {"cuda"}
    gpu_nlu.warm_up()
    t0 = time.perf_counter()
    r = gpu_nlu.parse("I want to cancel my order ORD-100234")
    assert r.intent == "cancel_order" and r.entities["order_number"].normalized == "ORD-100234"
    assert (time.perf_counter() - t0) * 1000 < 250                       # no cold start after the warm-up


@pytest.mark.slow
@pytest.mark.gpu
def test_real_gpu_nlu_falls_back_to_cpu_mid_chat(monkeypatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    nlu = NLU.load(cfg=copy.deepcopy(load_config()), profile="gpu")     # its own copy: it ends on the CPU
    before = nlu.parse("where is my package, order ORD-100023")
    real = nlu.classifier.predict_one
    calls = []

    def once_then_real(pre):                                  # the GPU "fails" once in the middle of a chat
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError(CUDA_FAILURE)
        return real(pre)

    monkeypatch.setattr(nlu.classifier, "predict_one", once_then_real)
    after = nlu.parse("where is my package, order ORD-100023")
    assert hw.cuda_disabled() is not None and after.errors == []
    assert set(nlu.devices().values()) <= {"cpu", "-"}
    assert after.intent == before.intent and after.entities.keys() == before.entities.keys()
    assert after.confidence == pytest.approx(before.confidence, abs=0.05)
    del nlu
    hw.free_gpu()


@pytest.mark.slow
@pytest.mark.gpu
def test_e9_small_run_meets_the_vram_budget() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from chatbot.evaluation.eval_latency import VRAM_TARGET_GB, run_e9

    hw.free_gpu()
    rep = run_e9(configs=("gpu_generator",), n_dialogues=3, write=False)["configs"]["gpu_generator"]
    assert rep["n_turns"] > 10 and rep["preloaded"] == {"generator": True, "summarizer": True}
    assert set(rep["devices"].values()) == {"cuda"}
    assert rep["vram_peak_gb"] < VRAM_TARGET_GB
    assert rep["generator_probe"]["generator_turns"] > 0
    assert rep["by_kind"]["standard"]["mean"] < 250
