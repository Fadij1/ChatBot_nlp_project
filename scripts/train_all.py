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
   4. w2v         word2vec skip-gram + CBOW (+ the 300-d skip-gram on the GPU
                  profile), co-occurrence + PPMI + SVD baseline, pretrained
                  sample, sentence-vector demo -> models/w2v_*.model,
                  reports/w2v.json
   5. intent      intent models nb, tfidf_lr, tfidf_svm, w2v_lr, simple_rnn,
                  bigru, sbert_lr (+ distilbert if enabled and CUDA is present,
                  or with --force-distilbert) -> models/intent/<name>/,
                  clean + noisy test scores -> reports/intent_models.csv
   6. ensemble    soft-voting ensemble: weights + OOS thresholds tuned on val
                  -> models/intent/ensemble/, reports/thresholds.json,
                  reports/intent_eval.json, reports/intent_confusion.csv

   7. slots       BIO slot taggers: HMM (Viterbi) and BiLSTM (+ bilstm_gpu on the
                  GPU profile) -> models/slots/<name>/; E3 per-slot entity P/R/F1
                  on slots_test (+ the joint model's slot head when trained)
                  -> reports/slot_models.csv, reports/slots_eval.json

GPU profile (spec §18; skipped on the CPU profile or without CUDA):
   G-M4 intent_bigru_gpu  BiGRU with gpu.bigru (300-d skip-gram init), seeds,
                          temperature -> models/intent/bigru_gpu/
   11.  intent_roberta    RoBERTa-base: LR search on seed 42, then the other
                          seeds, augmentation, temperature -> models/intent/roberta/
   11b. intent_deberta    DeBERTa-v3-base, same recipe (only with --max-quality
                          or gpu.intent_deberta.enabled) -> models/intent/deberta/
   13.  joint             joint intent + slot model (BERT-base-cased), seeds
                          -> models/intent/joint/
   17.  ensemble_gpu      calibrated soft voting (transformer + tfidf_svm +
                          bigru_gpu), weights + OOS thresholds re-tuned on val
                          -> models/intent/ensemble_gpu/, reports/thresholds_gpu.json,
                          reports/intent_eval_gpu.json, reports/intent_confusion_gpu.csv,
                          reports/intent_errors.csv
   Every GPU run is logged to reports/gpu_training.csv (E10).

Every step logs its time and records its artefacts in models/MANIFEST.json
(date, config hash, metric).

Usage:
    python scripts/train_all.py                      # all steps
    python scripts/train_all.py --only pos spell
    python scripts/train_all.py --skip preprocess
    python scripts/train_all.py --profile gpu --only intent_roberta --seeds 3
    python scripts/train_all.py --profile gpu --max-quality      # + DeBERTa-v3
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
from chatbot.evaluation.eval_intent import (  # noqa: E402
    confusion_dataframe,
    evaluate_model,
    intent_errors_frame,
    per_intent_report,
    proba_ece,
    top_confused_pairs,
    upsert_report,
)
from chatbot.hw import cuda_available, free_gpu, get_device  # noqa: E402
from chatbot.nlu.intent_base import IntentData, create_intent_model, intent_models_dir, load_split  # noqa: E402
from chatbot.nlu.intent_ensemble import GPU_ENSEMBLE, EnsembleIntentModel, load_intent_classifier  # noqa: E402
from chatbot.nlu.intent_gpu import (  # noqa: E402
    E2_GPU_MAX_ECE,
    E2_GPU_TARGETS,
    gpu_ensemble_spec,
    seeds_for,
    train_intent_multiseed,
)
from chatbot.nlu.intent_transformer import distilbert_plan  # noqa: E402
from chatbot.preprocessing.preprocessor import SPELL_VOCAB_FILE, Preprocessor  # noqa: E402
from chatbot.preprocessing.spell import SpellCorrector, default_corpus  # noqa: E402
from chatbot.representation import word2vec as w2v  # noqa: E402
from chatbot.representation.cooccurrence import svd_word_vectors  # noqa: E402
from chatbot.representation.sentence_vectors import SBERTEncoder, cosine, fit_idf, mean_vector, tfidf_weighted_vector  # noqa: E402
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
    public = {k: v for k, v in cfg.items() if not k.startswith("_")}   # "_cli": run options, not settings
    return hashlib.sha256(json.dumps(public, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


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


# Word order demo (course limitation of averaged vectors) + a paraphrase / unrelated pair.
SENTENCE_DEMO_PAIRS = [
    ("man bites dog", "dog bites man"),
    ("i want my money back", "how do i get a refund"),
    ("i want my money back", "my laptop screen is broken"),
]


def _sentence_demo(cfg: dict[str, Any], kv: Any, idf: dict[str, float]) -> dict[str, Any]:
    enc = SBERTEncoder(cfg=cfg)
    rows = []
    for a, b in SENTENCE_DEMO_PAIRS:
        ta, tb = w2v.tokenize_for_w2v(a), w2v.tokenize_for_w2v(b)
        row = {"a": a, "b": b,
               "w2v_mean": round(cosine(mean_vector(ta, kv), mean_vector(tb, kv)), 4),
               "w2v_tfidf": round(cosine(tfidf_weighted_vector(ta, kv, idf), tfidf_weighted_vector(tb, kv, idf)), 4)}
        if enc.load():
            ea, eb = enc.encode([a, b])
            row["sbert"] = round(float(ea @ eb), 4)
        rows.append(row)
    out = {"pairs": rows, "sbert_available": bool(enc.available), "sbert_device": enc.device if enc.available else None}
    enc.unload()
    return out


def step_w2v(cfg: dict[str, Any]) -> dict[str, Any]:
    wc = cfg.get("word2vec", {})
    models_dir = ensure_dir(get_path("models", cfg))
    corpus, corpus_stats = w2v.build_corpus(cfg)
    print(f"  corpus: {corpus_stats['total']['sentences']:,} sentences, {corpus_stats['total']['tokens']:,} tokens")
    gpu_profile = cfg.get("hardware", {}).get("profile") == "gpu"
    trained = w2v.train_all(cfg, corpus, models_dir, gpu_profile=gpu_profile)
    for name, info in trained.items():
        print(f"  {name:<13} dim={info['vector_size']:<4} vocab={info['vocab_size']:,}  {info['seconds']}s "
              f"[{info['backend']} on {info['device']}] -> {info['file']}")

    kvs: dict[str, Any] = {name: info["kv"] for name, info in trained.items()}
    cc = cfg.get("representation", {}).get("cooccurrence", {})
    t0 = time.perf_counter()
    kvs["cooc_svd"] = svd_word_vectors(corpus, window=int(cc.get("window", 2)), vocab_size=int(cc.get("vocab_size", 5000)),
                                       k=int(cc.get("svd_components", 100)), use_ppmi=bool(cc.get("ppmi", True)),
                                       seed=int(cfg.get("seed", 42)), device=str(get_device(cfg)))
    cooc_seconds = round(time.perf_counter() - t0, 1)
    try:
        kvs["pretrained_sample"] = w2v.load_pretrained_sample()
    except LookupError as exc:
        logger.warning("word2vec_sample unavailable: %s", exc)

    topn = int(wc.get("report_topn", 10))
    report: dict[str, Any] = {
        "corpus": corpus_stats,
        "config": {k: wc.get(k) for k in ("backend", "vector_size", "window", "min_count", "negative", "epochs")},
        "training": {name: {k: v for k, v in info.items() if k != "kv"} for name, info in trained.items()},
        "cooccurrence": {**cc, "seconds": cooc_seconds},
        "models": w2v.intrinsic_report(kvs, wc.get("probe_words", []), wc.get("doesnt_match", []), topn=topn),
    }
    checks = {name: {word: w2v.neighbour_check(kvs[name], word, expected, topn=topn)
                     for word, expected in wc.get("acceptance_neighbours", {}).items()}
              for name in ("skipgram", "cbow") if name in kvs}
    report["acceptance"] = checks
    idf = fit_idf(corpus)
    report["sentence_demo"] = _sentence_demo(cfg, kvs["skipgram"], idf)
    write_json(get_path("reports", cfg) / "w2v.json", report)

    for name in ("skipgram", "cbow", "cooc_svd", "pretrained_sample"):
        if name in kvs and "refund" in kvs[name]:
            print(f"  {name:<17} refund -> {', '.join(t for t, _ in kvs[name].most_similar('refund', topn=6))}")
    for name, rep in report["models"].items():
        print(f"  {name:<17} doesnt_match{tuple(rep['doesnt_match']['words'])} -> {rep['doesnt_match']['answer']}")
    for row in report["sentence_demo"]["pairs"]:
        print(f"  cos({row['a']!r}, {row['b']!r}): mean={row['w2v_mean']} tfidf={row['w2v_tfidf']} sbert={row.get('sbert')}")
    sg_pass = checks.get("skipgram", {}).get("refund", {}).get("pass")
    print(f"  acceptance most_similar('refund') sensible: {sg_pass}")
    files = [info["file"] for info in trained.values()] + ["../reports/w2v.json"]
    return {"files": files, "metric": {name: {"vocab_size": info["vocab_size"], "vector_size": info["vector_size"]}
                                       for name, info in trained.items()} | {"refund_check_pass": sg_pass}}


# --- intent classification (P4) ---------------------------------------------------------

INTENT_REPORT = "intent_models.csv"
E2_TARGETS = {"clean_macro_f1": 0.95, "noisy_macro_f1": 0.85, "oos_recall": 0.80}


def _intent_splits(cfg: dict[str, Any]) -> dict[str, IntentData]:
    return {split: load_split(split, cfg) for split in ("train", "val", "test", "noisy")}


def intent_model_names(cfg: dict[str, Any]) -> list[str]:
    ic = cfg.get("intent", {})
    names = list(ic.get("train_models", ["nb", "tfidf_lr", "tfidf_svm", "w2v_lr", "simple_rnn", "bigru", "sbert_lr"]))
    names = [n for n in names if n != "distilbert"]
    train_it, why = distilbert_plan(cfg, force=bool(ic.get("distilbert", {}).get("force", False)))
    if train_it:
        names.append("distilbert")
    elif ic.get("distilbert", {}).get("enabled", False):
        logger.warning("distilbert skipped: %s", why)
        print(f"  distilbert  SKIPPED: {why}")
    return names


def _report_row(name: str, model: Any, data: dict[str, IntentData], train_time: float) -> tuple[dict[str, Any], dict[str, Any]]:
    clean = evaluate_model(model, data["test"].pre, data["test"].labels)
    noisy = evaluate_model(model, data["noisy"].pre, data["noisy"].labels)
    info = model.train_info
    row = {"model": name, "family": model.family, "val_macro_f1": info.get("val_macro_f1"),
           **{f"clean_{k}": clean[k] for k in ("accuracy", "macro_f1", "weighted_f1")},
           **{f"noisy_{k}": noisy[k] for k in ("accuracy", "macro_f1", "weighted_f1")},
           "oos_precision": clean["oos_precision"], "oos_recall": clean["oos_recall"],
           "train_time_sec": round(train_time, 1), "infer_ms_per_utt": clean["ms_per_utt"],
           "device": info.get("device", "cpu")}
    return row, {"clean": clean, "noisy": noisy}


def step_intent(cfg: dict[str, Any]) -> dict[str, Any]:
    data = _intent_splits(cfg)
    out_dir = ensure_dir(intent_models_dir(cfg))
    rows, files, failed = [], [], []
    print(f"  {'model':<11} {'val F1':>7} {'clean F1':>9} {'noisy F1':>9} {'OOS R':>6} {'train s':>8} {'ms/utt':>7}  device")
    for name in intent_model_names(cfg):
        set_global_seed(cfg.get("seed", 42))
        t0 = time.perf_counter()
        try:
            model = create_intent_model(name, cfg).fit(data["train"], data["val"])
        except Exception as exc:  # noqa: BLE001 - one failing model must not stop the others (R6)
            logger.exception("Intent model %s failed", name)
            print(f"  {name:<11} SKIPPED: {exc}")
            failed.append(name)
            continue
        train_time = time.perf_counter() - t0
        model.save(out_dir / name)
        row, _ = _report_row(name, model, data, train_time)
        rows.append(row)
        files.append(f"intent/{name}/")
        print(f"  {name:<11} {row['val_macro_f1']:>7.4f} {row['clean_macro_f1']:>9.4f} {row['noisy_macro_f1']:>9.4f} "
              f"{row['oos_recall']:>6.3f} {row['train_time_sec']:>8.1f} {row['infer_ms_per_utt']:>7.3f}  {row['device']}")
        del model
        free_gpu()
    table = upsert_report(get_path("reports", cfg) / INTENT_REPORT, rows)
    files.append(f"../reports/{INTENT_REPORT}")
    return {"files": files, "failed": failed,
            "metric": {r["model"]: {"val_macro_f1": r["val_macro_f1"], "clean_macro_f1": r["clean_macro_f1"],
                                    "noisy_macro_f1": r["noisy_macro_f1"]} for r in rows},
            "report_rows": len(table)}


def step_ensemble(cfg: dict[str, Any]) -> dict[str, Any]:
    data = _intent_splits(cfg)
    t0 = time.perf_counter()
    ens = EnsembleIntentModel(cfg=cfg).fit(data["train"], data["val"])
    train_time = time.perf_counter() - t0
    ens.save(intent_models_dir(cfg) / "ensemble")
    ens.save_thresholds_report()
    info = ens.train_info
    print(f"  members {info['members']} (missing: {info['missing_members'] or 'none'})  weights {info['weights']}")
    print(f"  OOS thresholds: confidence < {ens.thresholds.confidence} and {info['similarity_kind']} similarity "
          f"< {ens.thresholds.similarity}  (val macro-F1 {info['val_macro_f1']:.4f}, val OOS recall {info['val_oos_recall']:.3f})")

    # spec §7.5: the ensemble may trail the best single member by at most 0.5 F1 points on val
    best_member, best_f1 = max(info["member_val_macro_f1"].items(), key=lambda kv: kv[1])
    gap = best_f1 - info["val_macro_f1"]
    max_gap = float(cfg.get("intent", {}).get("ensemble", {}).get("max_gap_to_best_member", 0.005))
    ensemble_ok = gap <= max_gap
    print(f"  val macro-F1: ensemble {info['val_macro_f1']:.4f} vs best member {best_member} {best_f1:.4f} "
          f"(gap {gap:+.4f}, allowed {max_gap}) -> {'keep ensemble' if ensemble_ok else 'SWITCH production_model'}")
    if not ensemble_ok:
        logger.warning("Ensemble trails %s by %.4f macro-F1 on val: set intent.production_model to %s and log it "
                       "in docs/DECISIONS.md", best_member, gap, best_member)

    row, res = _report_row("ensemble", ens, data, train_time)
    row["device"] = "+".join(sorted({str(m.train_info.get("device", "cpu")) for m in ens.members.values()}))
    upsert_report(get_path("reports", cfg) / INTENT_REPORT, [row])

    prod = load_intent_classifier(cfg)
    prod_name = cfg.get("intent", {}).get("production_model", "ensemble")
    prod_res = res if prod_name == "ensemble" else _report_row(prod_name, prod, data, 0.0)[1]
    gold = data["test"].labels
    confusion_dataframe(gold, prod_res["clean"]["pred"]).to_csv(get_path("reports", cfg) / "intent_confusion.csv")
    targets = {"clean_macro_f1": prod_res["clean"]["macro_f1"], "noisy_macro_f1": prod_res["noisy"]["macro_f1"],
               "oos_recall": prod_res["clean"]["oos_recall"]}
    passed = {k: bool(targets[k] >= v) for k, v in E2_TARGETS.items()}
    report = {
        "production_model": prod_name,
        "ensemble": {k: v for k, v in info.items()},
        "ensemble_vs_best_member": {"best_member": best_member, "best_member_val_macro_f1": best_f1,
                                    "ensemble_val_macro_f1": info["val_macro_f1"], "gap": round(gap, 5), "ok": ensemble_ok},
        "test": {split: {k: v for k, v in prod_res[split].items() if k != "pred"} for split in ("clean", "noisy")},
        "targets": {"thresholds": E2_TARGETS, "values": targets, "pass": passed},
        "per_intent_clean": per_intent_report(gold, prod_res["clean"]["pred"]),
        "top_confused_pairs_clean": top_confused_pairs(gold, prod_res["clean"]["pred"], 20),
        "top_confused_pairs_noisy": top_confused_pairs(data["noisy"].labels, prod_res["noisy"]["pred"], 20),
    }
    write_json(get_path("reports", cfg) / "intent_eval.json", report)
    print(f"  production ({prod_name}) test: clean macro-F1 {targets['clean_macro_f1']:.4f}, noisy "
          f"{targets['noisy_macro_f1']:.4f}, OOS P/R {prod_res['clean']['oos_precision']:.3f}/{targets['oos_recall']:.3f}"
          f"  E2 targets {'PASS' if all(passed.values()) else 'FAIL ' + str(passed)}")
    free_gpu()
    return {"files": ["intent/ensemble/", "../reports/thresholds.json", "../reports/intent_eval.json",
                      "../reports/intent_confusion.csv"],
            "metric": {"val_macro_f1": info["val_macro_f1"], "thresholds": {"confidence": ens.thresholds.confidence,
                                                                            "similarity": ens.thresholds.similarity},
                       "e2": targets, "e2_pass": all(passed.values()), "ensemble_ok": ensemble_ok}}


# --- GPU intent models (P-G1, spec §18.5) -------------------------------------------------

def _gpu_skip_reason(cfg: dict[str, Any]) -> str | None:
    """Why a GPU step cannot run (CPU profile or no CUDA), or None."""
    if cfg.get("hardware", {}).get("profile") != "gpu":
        return "CPU profile (use --profile gpu)"
    if not cuda_available():
        return "no CUDA device (CPU profile fallback)"
    return None


def _skipped(reason: str) -> dict[str, Any]:
    print(f"  SKIPPED: {reason}")
    return {"skipped": reason, "files": []}


def _gpu_model_step(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    reason = _gpu_skip_reason(cfg)
    if reason:
        return _skipped(reason)
    data = _intent_splits(cfg)
    seeds = seeds_for(cfg, cfg.get("_cli", {}).get("seeds"))
    print(f"  {name}: seeds {seeds}")
    t0 = time.perf_counter()
    model, report = train_intent_multiseed(name, cfg, data, seeds=seeds)
    train_time = time.perf_counter() - t0
    row, _ = _report_row(name, model, data, train_time)
    clean_t, noisy_t = data["test"], data["noisy"]
    row.update({"n_seeds": len(report.runs),
                "clean_macro_f1_mean": round(report.test_mean.get("clean_macro_f1", float("nan")), 5),
                "clean_macro_f1_std": round(report.test_std.get("clean_macro_f1", float("nan")), 5),
                "noisy_macro_f1_mean": round(report.test_mean.get("noisy_macro_f1", float("nan")), 5),
                "noisy_macro_f1_std": round(report.test_std.get("noisy_macro_f1", float("nan")), 5),
                "ece_test": proba_ece(model.predict_proba(clean_t.pre), model.labels, clean_t.labels)})
    upsert_report(get_path("reports", cfg) / INTENT_REPORT, [row])
    if report.lr_search:
        for r in sorted([*report.lr_search, *[r for r in report.runs if r.seed == seeds[0]]], key=lambda r: r.lr or 0):
            print(f"    lr {r.lr:g}  seed {r.seed}: val {r.val_metric:.4f}")
    for r in report.runs:
        tm = r.test_metrics
        print(f"    seed {r.seed:<5} val {r.val_metric:.4f}  clean F1 {tm.get('clean_macro_f1', float('nan')):.4f}  "
              f"noisy F1 {tm.get('noisy_macro_f1', float('nan')):.4f}  ECE {tm.get('clean_ece', float('nan')):.4f} "
              f"(T=1: {tm.get('clean_ece_uncalibrated', float('nan')):.4f})  {r.train_time_sec:.0f}s  "
              f"peak {r.peak_vram_gb:.2f} GB")
    print(f"  {name}: lr {report.lr}, best seed {report.best_seed}; test clean macro-F1 {report.summary('clean_macro_f1')}, "
          f"noisy {report.summary('noisy_macro_f1')}, ECE {report.summary('clean_ece')}"
          + (f", slot entity-F1 {report.summary('slot_entity_f1')}" if "slot_entity_f1" in report.test_mean else ""))
    free_gpu(model)
    return {"files": [f"intent/{name}/", "../reports/gpu_training.csv", f"../reports/{INTENT_REPORT}"],
            "metric": {"val_metric_mean": round(report.val_mean, 5), "lr": report.lr, "best_seed": report.best_seed,
                       "test_mean": {k: round(v, 5) for k, v in report.test_mean.items()},
                       "test_std": {k: round(v, 5) for k, v in report.test_std.items()}}}


def step_intent_bigru_gpu(cfg: dict[str, Any]) -> dict[str, Any]:
    return _gpu_model_step(cfg, "bigru_gpu")


def step_intent_roberta(cfg: dict[str, Any]) -> dict[str, Any]:
    return _gpu_model_step(cfg, "roberta")


def step_intent_deberta(cfg: dict[str, Any]) -> dict[str, Any]:
    enabled = cfg.get("gpu", {}).get("intent_deberta", {}).get("enabled", False) or cfg.get("_cli", {}).get("max_quality")
    if not enabled:
        return _skipped("gpu.intent_deberta.enabled is false (pass --max-quality)")
    return _gpu_model_step(cfg, "deberta")


def step_joint(cfg: dict[str, Any]) -> dict[str, Any]:
    return _gpu_model_step(cfg, "joint")


def step_ensemble_gpu(cfg: dict[str, Any]) -> dict[str, Any]:
    reason = _gpu_skip_reason(cfg)
    if reason:
        return _skipped(reason)
    data = _intent_splits(cfg)
    members, weights = gpu_ensemble_spec(cfg)
    t0 = time.perf_counter()
    ens = EnsembleIntentModel(name=GPU_ENSEMBLE, cfg=cfg, member_names=members, weights=weights)
    ens.fit(data["train"], data["val"])
    train_time = time.perf_counter() - t0
    ens.save(intent_models_dir(cfg) / GPU_ENSEMBLE)
    ens.save_thresholds_report()
    info = ens.train_info
    print(f"  members {info['members']} (missing: {info['missing_members'] or 'none'})  start weights "
          f"{info['initial_weights']} -> tuned {info['weights']}")
    print(f"  OOS thresholds: confidence < {ens.thresholds.confidence} and {info['similarity_kind']} similarity "
          f"< {ens.thresholds.similarity}  (val macro-F1 {info['val_macro_f1']:.4f}, val OOS recall {info['val_oos_recall']:.3f})")
    best_member, best_f1 = max(info["member_val_macro_f1"].items(), key=lambda kv: kv[1])
    gap = best_f1 - info["val_macro_f1"]
    max_gap = float(cfg.get("intent", {}).get("ensemble", {}).get("max_gap_to_best_member", 0.005))
    ensemble_ok = gap <= max_gap
    print(f"  val macro-F1: ensemble_gpu {info['val_macro_f1']:.4f} vs best member {best_member} {best_f1:.4f} "
          f"(gap {gap:+.4f}, allowed {max_gap}) -> {'keep ensemble_gpu' if ensemble_ok else 'SWITCH gpu_production_model'}")
    if not ensemble_ok:
        logger.warning("ensemble_gpu trails %s by %.4f macro-F1 on val: set intent.gpu_production_model to %s and log "
                       "it in docs/DECISIONS.md", best_member, gap, best_member)

    row, res = _report_row(GPU_ENSEMBLE, ens, data, train_time)
    test, noisy = data["test"], data["noisy"]
    proba_test = ens.predict_proba(test.pre)
    ece = proba_ece(proba_test, ens.labels, test.labels)
    row["device"] = "+".join(sorted({str(m.train_info.get("device", "cpu")) for m in ens.members.values()}))
    row["ece_test"] = ece
    upsert_report(get_path("reports", cfg) / INTENT_REPORT, [row])

    prod = load_intent_classifier(cfg, profile="gpu")
    prod_name = cfg.get("intent", {}).get("gpu_production_model", GPU_ENSEMBLE)
    if prod.name != GPU_ENSEMBLE or prod.member_names != ens.member_names:
        res = _report_row(prod_name, prod, data, 0.0)[1]
        proba_test = prod.predict_proba(test.pre)
        ece = proba_ece(proba_test, prod.labels, test.labels)
    reports = get_path("reports", cfg)
    confusion_dataframe(test.labels, res["clean"]["pred"]).to_csv(reports / "intent_confusion_gpu.csv")
    intent_errors_frame(test.texts, test.labels, res["clean"]["pred"], proba_test, prod.labels).to_csv(
        reports / "intent_errors.csv", index=False)
    values = {"clean_macro_f1": res["clean"]["macro_f1"], "noisy_macro_f1": res["noisy"]["macro_f1"],
              "oos_recall": res["clean"]["oos_recall"], "ece": ece}
    passed = {k: bool(values[k] >= v) for k, v in E2_GPU_TARGETS.items()} | {"ece": bool(ece <= E2_GPU_MAX_ECE)}
    write_json(reports / "intent_eval_gpu.json", {
        "production_model": prod_name, "ensemble": info,
        "ensemble_vs_best_member": {"best_member": best_member, "best_member_val_macro_f1": best_f1,
                                    "ensemble_val_macro_f1": info["val_macro_f1"], "gap": round(gap, 5), "ok": ensemble_ok},
        "test": {split: {k: v for k, v in res[split].items() if k != "pred"} for split in ("clean", "noisy")},
        "ece_test": ece,
        "targets": {"thresholds": {**E2_GPU_TARGETS, "ece_max": E2_GPU_MAX_ECE}, "values": values, "pass": passed},
        "per_intent_clean": per_intent_report(test.labels, res["clean"]["pred"]),
        "top_confused_pairs_clean": top_confused_pairs(test.labels, res["clean"]["pred"], 20),
        "top_confused_pairs_noisy": top_confused_pairs(noisy.labels, res["noisy"]["pred"], 20),
    })
    n_err = sum(g != p for g, p in zip(test.labels, res["clean"]["pred"]))
    print(f"  production ({prod_name}) test: clean macro-F1 {values['clean_macro_f1']:.4f}, noisy "
          f"{values['noisy_macro_f1']:.4f}, OOS P/R {res['clean']['oos_precision']:.3f}/{values['oos_recall']:.3f}, "
          f"ECE {ece:.4f}  E2 GPU targets {'PASS' if all(passed.values()) else 'FAIL ' + str(passed)}")
    print(f"  {n_err} misclassified test examples -> reports/intent_errors.csv")
    free_gpu()
    return {"files": [f"intent/{GPU_ENSEMBLE}/", "../reports/thresholds_gpu.json", "../reports/intent_eval_gpu.json",
                      "../reports/intent_confusion_gpu.csv", "../reports/intent_errors.csv"],
            "metric": {"val_macro_f1": info["val_macro_f1"], "weights": info["weights"],
                       "thresholds": {"confidence": ens.thresholds.confidence, "similarity": ens.thresholds.similarity},
                       "e2_gpu": values, "e2_gpu_pass": all(passed.values()), "ensemble_ok": ensemble_ok}}


# --- slot taggers (P5, spec §7.6, E3) -----------------------------------------------------

SLOT_REPORT = "slot_models.csv"
E3_TARGET = {"bilstm": 0.90}


def slot_tagger_names(cfg: dict[str, Any]) -> list[str]:
    sc = cfg.get("slots", {})
    names = list(sc.get("train_models", ["hmm", "bilstm"]))
    if _gpu_skip_reason(cfg) is None:
        names += [n for n in sc.get("gpu_train_models", []) if n not in names]
    return names


def step_slots(cfg: dict[str, Any]) -> dict[str, Any]:
    from chatbot.evaluation.eval_slots import REPORT_COLUMNS, evaluate_tagger, report_rows
    from chatbot.nlu.slot_base import create_slot_tagger, load_slot_split, slot_models_dir

    train, val, test = (load_slot_split(s, cfg) for s in ("train", "val", "test"))
    out_dir = ensure_dir(slot_models_dir(cfg))
    rows: list[dict[str, Any]] = []
    results: dict[str, Any] = {}
    print(f"  {'tagger':<11} {'val F1':>7} {'test P':>7} {'test R':>7} {'test F1':>8} {'tok acc':>8} {'train s':>8} {'ms/sent':>8}  device")
    for name in slot_tagger_names(cfg):
        set_global_seed(cfg.get("seed", 42))
        t0 = time.perf_counter()
        try:
            tagger = create_slot_tagger(name, cfg).fit(train, val)
        except Exception as exc:  # noqa: BLE001 - one failing tagger must not stop the others (R6)
            logger.exception("Slot tagger %s failed", name)
            print(f"  {name:<11} SKIPPED: {exc}")
            continue
        train_time = time.perf_counter() - t0
        tagger.save(out_dir / name)
        res = evaluate_tagger(tagger, test)
        device = str(tagger.train_info.get("device", "cpu"))
        results[name] = {"val_entity_f1": tagger.train_info.get("val_entity_f1"), "train_time_sec": round(train_time, 1),
                         "device": device, "test": res}
        rows += report_rows(name, res, device)
        print(f"  {name:<11} {tagger.train_info.get('val_entity_f1', float('nan')):>7.4f} {res['precision']:>7.4f} "
              f"{res['recall']:>7.4f} {res['f1']:>8.4f} {res['token_accuracy']:>8.4f} {train_time:>8.1f} "
              f"{res['ms_per_sentence']:>8.3f}  {device}")
        del tagger
        free_gpu()
    joint_dir = intent_models_dir(cfg) / "joint"
    if (joint_dir / "meta.json").exists():   # GPU joint model's slot head, for the comparison (P-G2)
        try:
            from chatbot.nlu.intent_base import load_intent_model

            joint = load_intent_model(joint_dir, cfg=cfg)
            res = evaluate_tagger(joint, test)
            results["joint"] = {"test": res, "device": str(joint.train_info.get("device", "cuda"))}
            rows += report_rows("joint", res, results["joint"]["device"])
            print(f"  {'joint':<11} {'':>7} {res['precision']:>7.4f} {res['recall']:>7.4f} {res['f1']:>8.4f} "
                  f"{res['token_accuracy']:>8.4f} {'':>8} {res['ms_per_sentence']:>8.3f}  (slot head)")
            free_gpu(joint)
        except Exception as exc:  # noqa: BLE001
            logger.warning("joint slot head not evaluated: %s", exc)
    pd.DataFrame(rows, columns=REPORT_COLUMNS).to_csv(get_path("reports", cfg) / SLOT_REPORT, index=False)
    passed = {n: bool(results[n]["test"]["f1"] >= t) for n, t in E3_TARGET.items() if n in results}
    write_json(get_path("reports", cfg) / "slots_eval.json", {"models": results, "targets": E3_TARGET, "pass": passed})
    print(f"  E3 target (BiLSTM entity F1 >= 0.90): {'PASS' if passed and all(passed.values()) else 'FAIL ' + str(passed)}")
    return {"files": [f"slots/{n}/" for n in results if n != "joint"] + [f"../reports/{SLOT_REPORT}", "../reports/slots_eval.json"],
            "metric": {n: {"test_entity_f1": r["test"]["f1"], "val_entity_f1": r.get("val_entity_f1")}
                       for n, r in results.items()}, "e3_pass": passed}


STEPS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "pos": step_pos,
    "spell": step_spell,
    "preprocess": step_preprocess,
    "w2v": step_w2v,
    "intent": step_intent,
    "ensemble": step_ensemble,
    "slots": step_slots,
    "intent_bigru_gpu": step_intent_bigru_gpu,
    "intent_roberta": step_intent_roberta,
    "intent_deberta": step_intent_deberta,
    "joint": step_joint,
    "ensemble_gpu": step_ensemble_gpu,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(STEPS), help="run only these steps")
    p.add_argument("--skip", nargs="+", choices=list(STEPS), default=[], help="skip these steps")
    p.add_argument("--profile", choices=["cpu", "gpu"], default=None,
                   help="training profile (default: config hardware.profile); GPU steps are skipped on cpu")
    p.add_argument("--seeds", type=int, default=None,
                   help="GPU steps: use only the first N seeds of gpu.seeds (default: all)")
    p.add_argument("--max-quality", action="store_true",
                   help="also fine-tune DeBERTa-v3-base (intent_deberta step), bf16 only")
    p.add_argument("--force-distilbert", action="store_true",
                   help="intent step: also fine-tune DistilBERT, even if disabled in the config or without a GPU")
    p.add_argument("--debug", action="store_true", help="DEBUG logging on the console")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(debug=args.debug, console_level=logging.INFO)
    cfg = load_config()
    if args.profile:
        cfg.setdefault("hardware", {})["profile"] = args.profile
    if args.force_distilbert:
        cfg.setdefault("intent", {}).setdefault("distilbert", {})["force"] = True
    cfg["_cli"] = {"seeds": args.seeds, "max_quality": bool(args.max_quality)}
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
