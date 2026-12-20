"""Run the evaluations E1–E10 and write reports/SUMMARY.md (spec §9).

Course topic: Evaluation of NLP systems (supporting script). The metrics live
in ``chatbot/evaluation/``.

What it does, in order:
  0. isolation  checks that no evaluation data trains, tunes or selects a model
                (chatbot/evaluation/isolation.py) -> reports/isolation.json
  1. E1..E10    each evaluation is either RUN here from the saved models or
                COLLECTED from the report its training step wrote (the models
                are scored on TEST right after training; re-running those means
                re-training: scripts/train_all.py --only <step>):

     E1  POS taggers                 collected   reports/pos.json               (train_all: pos)
     E2  intent (CPU + GPU)          collected   reports/intent_eval*.json,     (train_all: intent, ensemble,
                                                 intent_models.csv                ensemble_gpu, GPU intent steps)
     E3  slots                       --rerun E3  reports/slots_eval.json, slot_comparison.csv
     E4  similarity                  collected   reports/similarity_eval.json   (train_all: similarity)
     E5  KB QA (CPU / GPU)           --rerun E5  reports/kb_qa_eval_gpu.json (GPU; the CPU E5 is written by
                                                 train_all: similarity)
     E6  response text               --rerun E6  reports/response_eval.json (~20 min with the generator)
     E7  handoff summaries           --rerun E7  reports/summary_eval.json
     E8  end-to-end dialogues        always run  reports/e2e_eval.json (GPU and CPU profiles)
     E9  latency                     --rerun E9  reports/latency_eval.json
     E10 GPU training table          collected   reports/gpu_training.csv       (every GPU training step)
  2. SUMMARY    reports/SUMMARY.md: every table, CPU vs GPU side by side, the
                targets with PASS / FAIL, the production configuration and the
                isolation checks.

Usage:
    python scripts/evaluate_all.py                       # isolation + E8 + SUMMARY.md
    python scripts/evaluate_all.py --rerun E3 E5 E6 E7 E9
    python scripts/evaluate_all.py --rerun all           # every evaluation that can run without training
    python scripts/evaluate_all.py --only E8 --configs cpu
    python scripts/evaluate_all.py --summary-only        # rebuild SUMMARY.md from the reports on disk

Exit code 1 when the isolation check fails or an evaluation crashes (a missed
target is a result, not an error).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chatbot.config import get_path, load_config, set_global_seed  # noqa: E402
from chatbot.evaluation import eval_dialogues, eval_latency  # noqa: E402
from chatbot.evaluation.isolation import check_eval_isolation  # noqa: E402
from chatbot.evaluation.summary import JSON_REPORTS, load_reports, write_summary  # noqa: E402
from chatbot.hw import free_gpu  # noqa: E402
from chatbot.utils.io import write_json  # noqa: E402
from chatbot.utils.logging_setup import setup_logging  # noqa: E402

logger = logging.getLogger("evaluate_all")

EVALS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10")
RERUNNABLE = ("E3", "E5", "E6", "E7", "E9")          # evaluation-only: no training involved
COLLECTED_FROM = {"E1": ["pos"], "E2": ["intent_cpu", "intent_gpu", "intent_models"], "E3": ["slots", "slot_comparison"],
                  "E4": ["similarity", "similarity_ablation"], "E5": ["kb_cpu", "kb_gpu"], "E6": ["response"],
                  "E7": ["summary"], "E8": ["e2e"], "E9": ["latency"], "E10": ["gpu_training"]}


def _train_all() -> Any:
    import train_all   # scripts/train_all.py: its evaluation-only steps are reused as they are

    return train_all


def _manifested(cfg: dict[str, Any], step: str) -> Callable[[], Any]:
    def run() -> Any:
        ta = _train_all()
        t0 = time.perf_counter()
        info = ta.STEPS[step](cfg)
        ta.update_manifest(cfg, step, {**info, "seconds": round(time.perf_counter() - t0, 1)})
        return info
    return run


def runner(name: str, cfg: dict[str, Any], configs: list[str]) -> Callable[[], Any]:
    """The function that computes evaluation ``name`` from the saved models."""
    if name == "E3":
        return lambda: _train_all().slot_comparison(cfg)
    if name == "E5":
        return _manifested(cfg, "kb_qa_gpu")
    if name == "E6":
        return _manifested(cfg, "response_eval")
    if name == "E7":
        return _manifested(cfg, "summary_eval")
    if name == "E8":
        def e8() -> Any:
            report = eval_dialogues.run_e8(cfg, configs=configs)
            print("\n".join(eval_dialogues.format_report(report)))
            return report
        return e8
    if name == "E9":
        def e9() -> Any:
            report = eval_latency.run_e9(cfg)
            print("\n".join(eval_latency.format_report(report)))
            return report
        return e9
    raise ValueError(f"{name} cannot be re-run without training")


def run_isolation(cfg: dict[str, Any]) -> bool:
    report = check_eval_isolation(cfg)
    write_json(get_path("reports", cfg) / JSON_REPORTS["isolation"], report)
    for name, c in report["checks"].items():
        extra = f" ({len(c['coincidences'])} coincidence(s) of {c['n']}, tolerated)" if c.get("coincidences") and c["ok"] else ""
        print(f"  {name:<14} {'ok' if c['ok'] else 'FAILED'}{extra}")
        for v in (c.get("violations") or [])[:10]:
            print(f"      {v}")
    return bool(report["ok"])


def collected_status(name: str, reports: dict[str, Any]) -> str:
    keys = COLLECTED_FROM[name]
    have = [k for k in keys if reports.get(k) is not None]
    if not have:
        return "MISSING (" + ", ".join(keys) + ")"
    return f"collected ({', '.join(have)})" + (f"; missing {', '.join(k for k in keys if k not in have)}"
                                               if len(have) < len(keys) else "")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=EVALS, help="evaluate only these (SUMMARY.md still covers all)")
    p.add_argument("--rerun", nargs="+", choices=[*RERUNNABLE, "all"], default=[],
                   help="also recompute these from the saved models (default: only E8 runs)")
    p.add_argument("--configs", nargs="+", choices=list(eval_dialogues.CONFIGS), default=list(eval_dialogues.CONFIGS),
                   help="E8 configurations (default: gpu cpu)")
    p.add_argument("--summary-only", action="store_true", help="only rebuild reports/SUMMARY.md")
    p.add_argument("--skip-isolation", action="store_true", help="do not run the evaluation-data isolation check")
    p.add_argument("--debug", action="store_true", help="DEBUG logging on the console")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(debug=args.debug, console_level=logging.INFO)
    cfg = load_config()
    set_global_seed(cfg.get("seed", 42))
    failures = 0
    if not args.summary_only:
        if not args.skip_isolation:
            print("[isolation] evaluation data never trains, tunes or selects")
            if not run_isolation(cfg):
                failures += 1
                print("  isolation check FAILED: see reports/isolation.json")
        rerun = set(RERUNNABLE) if "all" in args.rerun else set(args.rerun)
        selected = args.only or list(EVALS)
        for name in selected:
            run_it = name == "E8" or name in rerun
            if not run_it:
                print(f"[{name}] {collected_status(name, load_reports(get_path('reports', cfg)))}")
                continue
            print(f"[{name}] running")
            t0 = time.perf_counter()
            try:
                runner(name, cfg, args.configs)()
            except Exception as exc:
                logger.exception("Evaluation %s failed", name)
                print(f"  {name} FAILED: {exc}")
                failures += 1
            finally:
                free_gpu()
            print(f"  done in {time.perf_counter() - t0:.1f}s")
    path = write_summary(cfg)
    print(f"[summary] {path}")
    print("Done." if failures == 0 else f"Done with {failures} failure(s); see logs/chatbot.log.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
