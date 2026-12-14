"""Train every model of the project, step by step (spec §8).

Course topic: Practical tools — the training pipeline (supporting script). The
techniques live in the modules each step calls.

Steps implemented so far (later phases add theirs to ``STEPS``):
   1. pos         POS taggers (Default, Regexp, Unigram, Bigram, Trigram, Brill)
                  + the from-scratch HMM -> reports/pos.json,
                  models/pos_backoff.pkl, models/pos_hmm.pkl
   2. spell       spelling-corrector vocabulary -> models/spell_vocab.json
   3. preprocess  run the final Preprocessor on the intent splits and the noisy
                  test set -> data/processed/pre_{train,val,test,noisy}.pkl

Every step logs its time and records its artefacts in models/MANIFEST.json
(date, config hash, metric).

Usage:
    python scripts/train_all.py                      # all steps
    python scripts/train_all.py --only pos spell
    python scripts/train_all.py --skip preprocess
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from chatbot.config import get_path, load_config, set_global_seed  # noqa: E402
from chatbot.preprocessing.preprocessor import SPELL_VOCAB_FILE, Preprocessor  # noqa: E402
from chatbot.preprocessing.spell import SpellCorrector, default_corpus  # noqa: E402
from chatbot.tagging.backoff_tagger import train_and_evaluate  # noqa: E402
from chatbot.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from chatbot.utils.logging_setup import setup_logging  # noqa: E402

logger = logging.getLogger("train_all")

PREPROCESS_INPUTS = {
    "train": ("processed", "intent_train.csv"),
    "val": ("processed", "intent_val.csv"),
    "test": ("processed", "intent_test.csv"),
    "noisy": ("eval", "noisy_test.csv"),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def config_hash(cfg: dict[str, Any]) -> str:
    """Short SHA-256 of the canonical config JSON (records which settings built an artefact)."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def update_manifest(cfg: dict[str, Any], step: str, info: dict[str, Any]) -> Path:
    """Write ``info`` under ``models/MANIFEST.json["artefacts"][step]``."""
    path = get_path("models", cfg) / "MANIFEST.json"
    manifest: dict[str, Any] = read_json(path) if path.exists() else {}
    manifest.setdefault("artefacts", {})[step] = {"date": _now(), "config_hash": config_hash(cfg), **info}
    manifest["updated_at"] = _now()
    return write_json(path, manifest)


# --- steps ----------------------------------------------------------------------------

def step_pos(cfg: dict[str, Any]) -> dict[str, Any]:
    report = train_and_evaluate(cfg)
    print("  POS accuracy (universal tagset, 10% test):")
    for name, acc in report["accuracy"].items():
        print(f"    {name:<8} {acc:.4f}")
    print(f"  best: {report['best']}  (saved backoff-family tagger: {report['best_backoff']})")
    return {"files": ["pos_backoff.pkl", "pos_hmm.pkl", "../reports/pos.json"],
            "metric": {"test_accuracy": report["accuracy"], "best": report["best"]}}


def step_spell(cfg: dict[str, Any]) -> dict[str, Any]:
    sc = SpellCorrector.from_config(cfg).fit(default_corpus(cfg))
    sc.save(get_path("models", cfg) / SPELL_VOCAB_FILE)
    print(f"  spell vocabulary: {len(sc.vocab)} words")
    return {"files": [SPELL_VOCAB_FILE], "metric": {"vocab_size": len(sc.vocab)}}


def step_preprocess(cfg: dict[str, Any]) -> dict[str, Any]:
    pre = Preprocessor.from_config(cfg)
    out_dir = ensure_dir(get_path("processed", cfg))
    files, stats = [], {}
    for split, (path_key, name) in PREPROCESS_INPUTS.items():
        src = get_path(path_key, cfg) / name
        if not src.exists():
            logger.warning("%s missing (run scripts/prepare_data.py); skipped", src)
            continue
        df = pd.read_csv(src)
        t0 = time.perf_counter()
        processed = pre.process_many(df["text"].astype(str).tolist())
        elapsed = time.perf_counter() - t0
        dest = out_dir / f"pre_{split}.pkl"
        with open(dest, "wb") as fh:
            pickle.dump({"texts": df["text"].tolist(), "intents": df["intent"].tolist(), "pre": processed}, fh)
        n_corr = sum(p.n_spell_corrections for p in processed)
        stats[split] = {"rows": len(df), "spell_corrections": n_corr, "seconds": round(elapsed, 1)}
        files.append(f"../data/processed/{dest.name}")
        print(f"  {split:<5} {len(df):>6} rows  {n_corr:>5} spell corrections  {elapsed:6.1f}s  -> {dest.name}")
    return {"files": files, "metric": stats, "pos_tagger": pre.pos_service.name}


STEPS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "pos": step_pos,
    "spell": step_spell,
    "preprocess": step_preprocess,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(STEPS), help="run only these steps")
    p.add_argument("--skip", nargs="+", choices=list(STEPS), default=[], help="skip these steps")
    p.add_argument("--profile", choices=["cpu", "gpu"], default=None,
                   help="training profile (default: config hardware.profile); no GPU step yet")
    p.add_argument("--debug", action="store_true", help="DEBUG logging on the console")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(debug=args.debug, console_level=logging.INFO)
    cfg = load_config()
    if args.profile:
        cfg.setdefault("hardware", {})["profile"] = args.profile
    set_global_seed(cfg.get("seed", 42))
    steps = [s for s in (args.only or list(STEPS)) if s not in args.skip]
    failures = 0
    for i, name in enumerate(steps, start=1):
        print(f"[{i}/{len(steps)}] {name}")
        t0 = time.perf_counter()
        try:
            info = STEPS[name](cfg)
        except Exception as exc:
            logger.exception("Step %s failed", name)
            print(f"  {name} FAILED: {exc}")
            failures += 1
            continue
        elapsed = time.perf_counter() - t0
        update_manifest(cfg, name, {**info, "seconds": round(elapsed, 1)})
        logger.info("Step %s done in %.1fs", name, elapsed)
        print(f"  done in {elapsed:.1f}s")
    print("Done." if failures == 0 else f"Done with {failures} failure(s); see logs/chatbot.log.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
