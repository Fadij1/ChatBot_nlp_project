"""E9 — latency per dialogue turn (mean / p95) and peak inference VRAM.

Course topic: Chatbots — evaluating a dialogue system's efficiency: the
response time a customer waits for, per turn, measured end to end (NLU
pipeline + dialogue manager + KB QA / response generation), and the GPU
memory the resident models need (spec §9 E9 and the GPU addition).

Protocol (:func:`run_e9`): the scripted conversations of
``data/eval/dialogues_eval.json`` (the E8 dialogues; only timed here, never
used to tune anything) are played through ``NLU.parse`` +
``DialogueManager.handle``, one fresh session each, with the file's fake
clock (Monday 11:00, inside support hours), the mock backend in memory and
tickets / sessions in a temporary folder. Models are loaded and warmed up
first (``NLU.warm_up``, ``DialogueManager.warm_up``), and the lazily loaded
generator and abstractive summarizer are loaded before the timer starts:
E9 excludes model loading. Configurations:

* ``gpu_no_generator`` — GPU profile, ``gpu.generator.enabled`` off.
  Target: mean < 250 ms per turn.
* ``gpu_generator`` — GPU profile, generator on (INFO intents without a KB
  answer). Target: mean < 900 ms per turn.
* ``cpu`` — CPU profile with ``hardware.device = "cpu"`` (Transformer
  sentence encoders on). Target: mean < 500 ms per turn.

Each turn is tagged ``generator`` (the generator ran, accepted or rejected
by the guardrails), ``summary`` (a ticket / handoff was created, so the
handoff summary was written) or ``standard``; the report gives statistics
for all turns and per tag. In those dialogues the KB QA answers every INFO
question, so the generator configuration adds a probe (:func:`probe_generator`):
INFO instructions of the E6 TEST sample sent to a manager without KB QA, so
that the generator answers; its turns are reported separately against the
900 ms target. Peak VRAM is ``torch.cuda.max_memory_allocated``
during the turns, all models resident (target < 5 GB). Output:
``reports/latency_eval.json``. Run it with ``scripts/train_all.py --only
latency_eval`` (it prints :func:`format_report`).
"""

from __future__ import annotations

import copy
import logging
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

WARM_UP_INTENT = "delivery_options"

E9_FILE = "latency_eval.json"
CONFIGS = ("gpu_no_generator", "gpu_generator", "cpu")
TARGETS_MS = {"gpu_no_generator": 250.0, "gpu_generator": 900.0, "cpu": 500.0}
VRAM_TARGET_GB = 5.0
SECONDS_BETWEEN_TURNS = 20.0
N_GENERATOR_PROBES = 40
ONBOARDING_TURNS = ("Sara Ali", "sara.ali@gmail.com", "skip")       # a pinned mock-backend customer


@dataclass
class TurnTiming:
    dialogue_id: str
    turn: int
    ms: float
    nlu_ms: float
    kind: str                     # generator | summary | standard


class FakeClock:
    """A clock that only moves when told to (the dialogues' timestamps)."""

    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def latency_stats(ms: Sequence[float]) -> dict[str, float]:
    """n, mean, p50, p95 and max of a list of latencies (ms, rounded to 0.1)."""
    if not len(ms):
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    a = np.asarray(ms, dtype=float)
    return {"n": int(a.size), "mean": round(float(a.mean()), 1), "p50": round(float(np.percentile(a, 50)), 1),
            "p95": round(float(np.percentile(a, 95)), 1), "max": round(float(a.max()), 1)}


def summarize_timings(timings: Sequence[TurnTiming]) -> dict[str, Any]:
    """Statistics over all turns, the NLU share and per turn kind."""
    kinds = sorted({t.kind for t in timings})
    return {"all": latency_stats([t.ms for t in timings]),
            "nlu": latency_stats([t.nlu_ms for t in timings]),
            "by_kind": {k: latency_stats([t.ms for t in timings if t.kind == k]) for k in kinds}}


def load_dialogues(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], datetime]:
    """The scripted E8 dialogues and their clock."""
    from chatbot.config import get_path
    from chatbot.utils.io import read_json

    data = read_json(get_path("eval", cfg) / "dialogues_eval.json")
    return list(data["dialogues"]), datetime.fromisoformat(data["clock"])


def _generations(mgr: Any) -> int:
    gen = getattr(mgr.engine, "_generator", None)
    return int(getattr(gen, "n_checked", 0)) if gen not in (None, "auto") else 0


def _tickets(state: Any) -> int:
    return sum(1 for e in getattr(state, "events", []) if e.get("type") in ("ticket", "handoff"))


def play_dialogues(nlu: Any, mgr: Any, dialogues: Sequence[dict[str, Any]], clock: FakeClock,
                   sync: Any = None) -> list[TurnTiming]:
    """Time every user turn of every dialogue (fresh session each); ``sync`` waits for the GPU."""
    out: list[TurnTiming] = []
    for d in dialogues:
        state, _ = mgr.new_session()
        for i, text in enumerate(d["turns"]):
            if state.phase == "CLOSED":
                break
            clock.advance(SECONDS_BETWEEN_TURNS)
            gens, tickets = _generations(mgr), _tickets(state)
            t0 = time.perf_counter()
            parsed = nlu.parse(text, expected_slot=mgr.expected_slot(state), active_intent=state.active_intent)
            t1 = time.perf_counter()
            mgr.handle(parsed, state)
            if sync is not None:
                sync()
            t2 = time.perf_counter()
            kind = ("generator" if _generations(mgr) > gens else "summary" if _tickets(state) > tickets
                    else "standard")
            out.append(TurnTiming(str(d["id"]), i, (t2 - t0) * 1000.0, (t1 - t0) * 1000.0, kind))
    return out


def config_for(name: str, cfg: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """The configuration of one E9 run (profile, device, generator flag, temporary runtime folders)."""
    c = copy.deepcopy(cfg)
    hwc = c.setdefault("hardware", {})
    if name == "cpu":
        hwc.update(profile="cpu", device="cpu")
    else:
        hwc["profile"] = "gpu"
        c.setdefault("gpu", {}).setdefault("generator", {})["enabled"] = name == "gpu_generator"
    c.setdefault("paths", {}).update(handoff=str(workdir / name / "handoff"), sessions=str(workdir / name / "sessions"))
    c.setdefault("handoff", {})["ignore_support_hours"] = True
    return c


def _preload_lazy(mgr: Any) -> dict[str, bool]:
    """Load and run once the generator and the abstractive summarizer (E9 excludes model loading)."""
    from chatbot.handoff import summarizer as summ

    loaded = {"generator": False, "summarizer": False}
    gen = mgr.engine.generator_for(WARM_UP_INTENT)
    if gen is not None and gen.generator.load():
        gen.generator.generate_for(WARM_UP_INTENT, "what shipping options do you have")
        loaded["generator"] = True
    if mgr.abstractive_summary:
        model = summ._ABSTRACTIVE.setdefault(id(mgr.cfg), summ.AbstractiveSummarizer(mgr.cfg))
        if model.load():
            model.summarize([{"sender": "user", "text": "My new laptop arrived with a cracked screen."}], {})
            loaded["summarizer"] = True
    return loaded


def _unload_lazy(mgr: Any) -> None:
    """Free the generator and the summarizer of one configuration, so the next one is measured alone."""
    from chatbot.handoff import summarizer as summ

    model = summ._ABSTRACTIVE.pop(id(mgr.cfg), None)
    if model is not None:
        model.unload()
    gen = getattr(mgr.engine, "_generator", None)
    if gen not in (None, "auto"):
        gen.generator.unload()


def generator_probe_texts(cfg: dict[str, Any], n: int = N_GENERATOR_PROBES) -> list[str]:
    """The first ``n`` instructions of the E6 TEST sample whose intent may use the generator (INFO)."""
    from chatbot.evaluation.eval_response import sample_test_rows
    from chatbot.response.generator import hyper_parameters, intent_types

    types = intent_types(cfg)
    use = {str(t).upper() for t in hyper_parameters(cfg).get("use_for_types", ["INFO"])}
    rows = sample_test_rows(cfg)
    return rows[rows.intent.map(lambda i: types.get(i, "").upper() in use)].text.head(n).tolist()


def probe_generator(nlu: Any, mgr: Any, texts: Sequence[str], clock: FakeClock,
                    sync: Any = None) -> tuple[list[TurnTiming], int]:
    """Time full turns that the generator answers: one INFO request each, from an onboarded session.

    In the E8 dialogues the KB QA answers every INFO question, so the generator never runs there; ``mgr``
    has no KB QA, so these requests reach the response engine. Returns the generator turns and the number
    of requests sent (requests classified as a non-INFO intent do not use the generator).
    """
    import copy as _copy

    base, _ = mgr.new_session("e9-probe")
    for text in ONBOARDING_TURNS:
        mgr.respond(text, base)
    out: list[TurnTiming] = []
    for i, text in enumerate(texts):
        state = _copy.deepcopy(base)
        clock.advance(SECONDS_BETWEEN_TURNS)
        gens = _generations(mgr)
        t0 = time.perf_counter()
        parsed = nlu.parse(text, expected_slot=mgr.expected_slot(state), active_intent=state.active_intent)
        t1 = time.perf_counter()
        mgr.handle(parsed, state)
        if sync is not None:
            sync()
        t2 = time.perf_counter()
        if _generations(mgr) > gens:
            out.append(TurnTiming("probe", i, (t2 - t0) * 1000.0, (t1 - t0) * 1000.0, "generator"))
    return out, len(texts)


def run_config(name: str, cfg: dict[str, Any], dialogues: Sequence[dict[str, Any]], start: datetime,
               workdir: Path, nlu: Any = None) -> tuple[dict[str, Any], Any]:
    """One E9 configuration: load (or reuse ``nlu``), warm up, time the dialogues. Returns (report, nlu)."""
    from chatbot import hw
    from chatbot.backend.mock_api import MockBackend
    from chatbot.dialogue.manager import DialogueManager
    from chatbot.handoff.tickets import TicketStore
    from chatbot.nlu.pipeline import NLU, component_device

    c = config_for(name, cfg, workdir)
    cuda = name != "cpu" and hw.cuda_available()
    if cuda:
        hw.free_gpu()
    t0 = time.perf_counter()
    if nlu is None:
        nlu = NLU.load(cfg=c, profile=c["hardware"]["profile"])
    clock = FakeClock(start)
    mgr = DialogueManager(nlu, c, backend=MockBackend(c, persist=False),
                          tickets=TicketStore(c["paths"]["handoff"], cfg=c, clock=clock), clock=clock)
    _ = mgr.kbqa
    warm_ms = nlu.warm_up() + mgr.warm_up()
    lazy = _preload_lazy(mgr)
    load_s = time.perf_counter() - t0
    resident_gb = round(hw.vram_report(f"E9 {name} loaded")["allocated_gb"], 3) if cuda else 0.0
    if cuda:
        import torch

        torch.cuda.reset_peak_memory_stats()
        sync = torch.cuda.synchronize
    else:
        sync = None
    timings = play_dialogues(nlu, mgr, dialogues, clock, sync)
    probe: dict[str, Any] | None = None
    if lazy["generator"]:
        no_kb = DialogueManager(nlu, c, engine=mgr.engine, kbqa=None, backend=MockBackend(c, persist=False),
                                tickets=mgr.tickets, clock=clock, sessions_dir=None)
        gen_turns, sent = probe_generator(nlu, no_kb, generator_probe_texts(c), clock, sync)
        probe = {"requests": sent, "generator_turns": len(gen_turns), **summarize_timings(gen_turns),
                 "target_mean_ms": TARGETS_MS["gpu_generator"]}
        probe["meets_target"] = bool(gen_turns) and probe["all"]["mean"] < TARGETS_MS["gpu_generator"]
    report = {"config": name, "profile": c["hardware"]["profile"], "device": "cuda" if cuda else "cpu",
              "n_dialogues": len(dialogues), "n_turns": len(timings), "load_seconds": round(load_s, 1),
              "warm_up_ms": round(warm_ms, 1), "preloaded": lazy, **summarize_timings(timings),
              "target_mean_ms": TARGETS_MS[name]}
    report["meets_target"] = report["all"]["mean"] < TARGETS_MS[name]
    report["devices"] = {**nlu.devices(), "kb_qa": component_device(mgr.kbqa),
                         "response": component_device(mgr.engine)}
    if cuda:
        report["vram_resident_gb"] = resident_gb
        report["vram_peak_gb"] = hw.peak_vram_gb()
        report["vram_target_gb"] = VRAM_TARGET_GB
        report["vram_meets_target"] = report["vram_peak_gb"] < VRAM_TARGET_GB
    if probe is not None:
        report["generator_probe"] = probe
    gen = getattr(mgr.engine, "_generator", None)
    if gen not in (None, "auto"):
        report["generator_stats"] = gen.stats()
    report["turns"] = [asdict(t) for t in timings]
    _unload_lazy(mgr)
    logger.info("E9 %s: mean %.1f ms, p95 %.1f ms over %d turns", name, report["all"]["mean"],
                report["all"]["p95"], report["n_turns"])
    return report, nlu


def run_e9(cfg: dict[str, Any] | None = None, configs: Sequence[str] = CONFIGS,
           n_dialogues: int | None = None, write: bool = True) -> dict[str, Any]:
    """The E9 report (see module docstring); writes ``reports/latency_eval.json``."""
    from chatbot import hw
    from chatbot.config import get_path, load_config
    from chatbot.utils.io import write_json

    cfg = cfg if cfg is not None else load_config()
    dialogues, start = load_dialogues(cfg)
    if n_dialogues:
        dialogues = dialogues[:n_dialogues]
    results: dict[str, Any] = {}
    gpu_nlu = None
    with tempfile.TemporaryDirectory(prefix="e9_") as tmp:
        for name in configs:
            if name != "cpu" and not hw.cuda_available():
                results[name] = {"config": name, "skipped": "no CUDA device"}
                continue
            if name == "cpu" and gpu_nlu is not None:
                gpu_nlu = None                      # the GPU models leave the VRAM before the CPU run
                hw.free_gpu()
            rep, loaded = run_config(name, cfg, dialogues, start, Path(tmp), nlu=gpu_nlu if name != "cpu" else None)
            if name != "cpu":
                gpu_nlu = loaded                    # both GPU configurations share the loaded NLU
            del loaded
            results[name] = rep
    report = {"protocol": "E8 dialogues, fresh session each, fake clock; models loaded, warmed up and the lazy "
                          "generator / summarizer preloaded before timing (load time excluded)",
              "targets_ms": TARGETS_MS, "vram_target_gb": VRAM_TARGET_GB, "configs": results}
    if write:
        write_json(get_path("reports", cfg) / E9_FILE, report)
    return report


def format_report(report: dict[str, Any]) -> list[str]:
    """Console lines: one per configuration and turn kind."""
    lines = []
    for name, rep in report["configs"].items():
        if "skipped" in rep:
            lines.append(f"  {name:<17} skipped ({rep['skipped']})")
            continue
        a = rep["all"]
        ok = "meets" if rep["meets_target"] else "MISSES"
        vram = f", peak VRAM {rep['vram_peak_gb']:.2f} GB" if "vram_peak_gb" in rep else ""
        lines.append(f"  {name:<17} mean {a['mean']:7.1f} ms  p95 {a['p95']:7.1f} ms  ({rep['n_turns']} turns; "
                     f"target < {rep['target_mean_ms']:.0f} ms: {ok}){vram}")
        for kind, s in rep["by_kind"].items():
            lines.append(f"      {kind:<10} n={s['n']:<4} mean {s['mean']:7.1f} ms  p95 {s['p95']:7.1f} ms")
        probe = rep.get("generator_probe")
        if probe and probe["generator_turns"]:
            g = probe["all"]
            ok = "meets" if probe["meets_target"] else "MISSES"
            lines.append(f"      generator turns (probe, {probe['generator_turns']}/{probe['requests']} TEST INFO "
                         f"requests, no KB QA): mean {g['mean']:7.1f} ms  p95 {g['p95']:7.1f} ms "
                         f"(target < {probe['target_mean_ms']:.0f} ms: {ok})")
    return lines
