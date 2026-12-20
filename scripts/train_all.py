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
                  of every trained tagger (+ BERT and the joint model's slot head
                  when trained) -> reports/slot_models.csv,
                  reports/slot_comparison.csv, reports/slots_eval.json

   8. kb_index    TF-IDF + LSA (k=150) fitted on the KB passages, the KB training
                  questions and the TRAIN utterances; SBERT embeddings of the KB
                  passages -> models/similarity_resources.pkl, models/kb_sbert.npy
   9. similarity  similarity weights learned (logistic regression on the 7
                  measures) on the 50 FIT KB questions -> models/similarity_weights.json;
                  E4 (Pearson / MAE / QWK + ablation) and E5 (P@1, R@3, MRR,
                  sentence accuracy, ROUGE-L) on the 30 held-out questions ->
                  reports/similarity_eval.json, reports/similarity_ablation.csv,
                  reports/kb_qa_eval.json

  10. response    response retriever: TF-IDF over the TRAIN Bitext instructions, one
                  response per (instruction) -> models/response_retriever.pkl

GPU profile (spec §18; skipped on the CPU profile or without CUDA):
   G-M4 intent_bigru_gpu  BiGRU with gpu.bigru (300-d skip-gram init), seeds,
                          temperature -> models/intent/bigru_gpu/
   11.  intent_roberta    RoBERTa-base: LR search on seed 42, then the other
                          seeds, augmentation, temperature -> models/intent/roberta/
   11b. intent_deberta    DeBERTa-v3-base, same recipe (only with --max-quality
                          or gpu.intent_deberta.enabled) -> models/intent/deberta/
   12.  slots_bert        BERT-base-cased token-classification slot tagger: LR
                          search on seed 42, then the other seeds, dynamic
                          re-filling -> models/slots/bert/; refreshes the E3
                          slot comparison (HMM vs BiLSTM vs BERT vs joint)
   13.  joint             joint intent + slot model (BERT-base-cased), seeds
                          -> models/intent/joint/ (+ refreshes the E3 comparison)
   14.  biencoder         fine-tune all-mpnet-base-v2 (MNRL + hard negatives: paraphrase,
                          instruction->response, KB question->paragraph), best checkpoint
                          on a 20% hold-out of the KB training questions; hybrid dense
                          weight tuned on that hold-out -> models/biencoder/
   15.  reranker          fine-tune the MiniLM cross-encoder on KB TRAIN questions (kept
                          only if the hold-out improves) -> models/reranker/
        kb_tune           hybrid weight, re-ranker fusion alpha and reader threshold
                          tuned on the KB training hold-out -> models/kb_retrieval_tuned.json
        kb_qa_gpu         E5 (GPU): ablation TF-IDF | zero-shot MPNet | fine-tuned MPNet
                          | hybrid | hybrid + re-ranker, SQuAD2 reader answers ->
                          reports/kb_qa_eval_gpu.json, reports/retrieval_ablation.csv
   17.  ensemble_gpu      calibrated soft voting (transformer + tfidf_svm +
                          bigru_gpu), weights + OOS thresholds re-tuned on val
                          -> models/intent/ensemble_gpu/, reports/thresholds_gpu.json,
                          reports/intent_eval_gpu.json, reports/intent_confusion_gpu.csv,
                          reports/intent_errors.csv
   16.  generator         FLAN-T5-base response generator (TRAIN instruction -> response,
                          placeholders kept, bf16, gradient checkpointing), epoch chosen on
                          val ROUGE-L -> models/generator/
        response_eval     E6: retrieval vs generator vs guarded generator, predicted and
                          oracle intent, BLEU / ROUGE, guardrail rejections -> reports/response_eval.json
        summary_eval      E7: extractive vs DistilBART abstractive handoff summaries,
                          ROUGE-1/2/L vs 20 references -> reports/summary_eval.json
        latency_eval      E9: per-turn latency mean / p95 (GPU without / with the generator,
                          CPU) and peak inference VRAM -> reports/latency_eval.json
   Every GPU run is logged to reports/gpu_training.csv (E10).

Every step logs its time and records its artefacts in models/MANIFEST.json
(date, config hash, metric). The GPU memory is released after every step
(``hw.free_gpu``). With --resume, a step is skipped when MANIFEST.json shows it
done with the same config hash and its files are still there (an interrupted
run continues where it stopped); a changed config re-runs the step. Evaluation
only (E1-E10, SUMMARY.md): scripts/evaluate_all.py.

Usage:
    python scripts/train_all.py                      # all steps
    python scripts/train_all.py --only pos spell
    python scripts/train_all.py --skip preprocess
    python scripts/train_all.py --profile gpu --only intent_roberta --seeds 3
    python scripts/train_all.py --profile gpu --only slots_bert
    python scripts/train_all.py --profile gpu --max-quality      # + DeBERTa-v3
    python scripts/train_all.py --profile gpu --skip generator   # save ~45 min
    python scripts/train_all.py --profile gpu --resume           # continue an interrupted run
    python scripts/train_all.py --list                           # the steps, in order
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


def resume_reason(cfg: dict[str, Any], step: str, manifest: dict[str, Any]) -> str | None:
    """Why ``step`` must run under --resume; None when it is done with this config and its files exist."""
    entry = manifest.get("artefacts", {}).get(step)
    if not entry:
        return "not in MANIFEST.json"
    if entry.get("skipped"):
        return f"skipped last time ({entry['skipped']})"
    if entry.get("config_hash") != config_hash(cfg):
        return "config changed since the last run"
    models = get_path("models", cfg)
    missing = [f for f in entry.get("files", []) if not (models / f).exists()]
    return f"{missing[0]} is missing" if missing else None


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
    info = _gpu_model_step(cfg, "joint")
    if not info.get("skipped"):
        try:   # the joint slot head is one of the E3 taggers: refresh the comparison
            info["e3_pass"] = slot_comparison(cfg)["pass"]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Slot comparison not refreshed: %s", exc)
    return info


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
SLOT_COMPARISON = "slot_comparison.csv"
# Spec §9 E3: BiLSTM >= 0.90 (CPU profile); transformer & joint taggers >= 0.95 (GPU profile).
E3_TARGET = {"bilstm": 0.90, "bert": 0.95, "joint": 0.95}


def slot_tagger_names(cfg: dict[str, Any]) -> list[str]:
    sc = cfg.get("slots", {})
    names = list(sc.get("train_models", ["hmm", "bilstm"]))
    if _gpu_skip_reason(cfg) is None:
        names += [n for n in sc.get("gpu_train_models", []) if n not in names]
    return names


def _tagger_device(tagger: Any) -> str:
    dev = getattr(tagger, "device", None)
    return str(getattr(dev, "type", dev or "cpu"))


def slot_comparison(cfg: dict[str, Any], fit_info: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """E3: every trained tagger (HMM, BiLSTM, bilstm_gpu, BERT, joint slot head) on val and test.

    Writes ``reports/slot_models.csv`` (long: model x slot P/R/F1),
    ``reports/slot_comparison.csv`` (wide: entity-F1 per slot type and model)
    and ``reports/slots_eval.json``. Val scores use the same evaluator for every
    tagger; test scores are only reported.
    """
    from chatbot.evaluation.eval_slots import REPORT_COLUMNS, comparison_frame, evaluate_tagger, report_rows
    from chatbot.nlu.slot_base import COMPARISON_TAGGERS, load_slot_split, load_slot_tagger, production_tagger_name, \
        trained_tagger_val_f1

    fit_info = fit_info or {}
    val, test = load_slot_split("val", cfg), load_slot_split("test", cfg)
    rows: list[dict[str, Any]] = []
    results: dict[str, Any] = {}
    print(f"  {'tagger':<11} {'val F1':>7} {'test P':>7} {'test R':>7} {'test F1':>8} {'tok acc':>8} {'train s':>8} "
          f"{'ms/sent':>8}  device")
    for name in COMPARISON_TAGGERS:
        if trained_tagger_val_f1(cfg, name) is None:
            continue
        try:
            tagger = load_slot_tagger(name, cfg=cfg)
        except Exception as exc:  # noqa: BLE001 - one broken tagger must not stop the report (R6)
            logger.warning("Slot tagger %s not evaluated: %s", name, exc)
            continue
        val_res = evaluate_tagger(tagger, val)
        res = evaluate_tagger(tagger, test)
        device = _tagger_device(tagger)
        info = getattr(tagger, "train_info", {}) or {}
        train_s = fit_info.get(name, {}).get("train_time_sec", info.get("fit_seconds"))
        results[name] = {"val_entity_f1": val_res["f1"], "train_time_sec": train_s, "device": device, "test": res}
        ms = info.get("multiseed")
        if ms:
            key = "slot_entity_f1" if name == "joint" else "entity_f1"
            results[name]["multiseed"] = {"seeds": ms.get("seeds"), "lr": ms.get("lr"), "best_seed": ms.get("best_seed"),
                                          "test_entity_f1_mean": ms.get("test_mean", {}).get(key),
                                          "test_entity_f1_std": ms.get("test_std", {}).get(key)}
        rows += report_rows(name, res, device)
        train_txt = f"{train_s:>8.1f}" if isinstance(train_s, (int, float)) else f"{'':>8}"
        print(f"  {name:<11} {val_res['f1']:>7.4f} {res['precision']:>7.4f} {res['recall']:>7.4f} {res['f1']:>8.4f} "
              f"{res['token_accuracy']:>8.4f} {train_txt} {res['ms_per_sentence']:>8.3f}  {device}")
        del tagger
        free_gpu()
    reports = get_path("reports", cfg)
    pd.DataFrame(rows, columns=REPORT_COLUMNS).to_csv(reports / SLOT_REPORT, index=False)
    comparison_frame(rows).to_csv(reports / SLOT_COMPARISON)
    passed = {n: bool(results[n]["test"]["f1"] >= t) for n, t in E3_TARGET.items() if n in results}
    try:
        production = {"cpu": production_tagger_name(cfg, profile="cpu"), "gpu": production_tagger_name(cfg, profile="gpu")}
    except Exception as exc:  # noqa: BLE001
        production = {"error": str(exc)}
    write_json(reports / "slots_eval.json", {"models": results, "targets": E3_TARGET, "pass": passed,
                                             "production_tagger": production})
    for n, ok in passed.items():
        print(f"  E3 target ({n} entity F1 >= {E3_TARGET[n]:.2f}): {'PASS' if ok else 'FAIL'}")
    print(f"  production tagger: {production}")
    return {"results": results, "pass": passed, "production": production}


def step_slots(cfg: dict[str, Any]) -> dict[str, Any]:
    from chatbot.nlu.slot_base import create_slot_tagger, load_slot_split, slot_models_dir

    train, val = load_slot_split("train", cfg), load_slot_split("val", cfg)
    out_dir = ensure_dir(slot_models_dir(cfg))
    fit_info: dict[str, dict[str, Any]] = {}
    for name in slot_tagger_names(cfg):
        set_global_seed(cfg.get("seed", 42))
        t0 = time.perf_counter()
        try:
            tagger = create_slot_tagger(name, cfg).fit(train, val)
        except Exception as exc:  # noqa: BLE001 - one failing tagger must not stop the others (R6)
            logger.exception("Slot tagger %s failed", name)
            print(f"  {name:<11} SKIPPED: {exc}")
            continue
        fit_info[name] = {"train_time_sec": round(time.perf_counter() - t0, 1)}
        tagger.save(out_dir / name)
        print(f"  {name:<11} trained in {fit_info[name]['train_time_sec']:.1f}s "
              f"(val entity-F1 {tagger.train_info.get('val_entity_f1', float('nan')):.4f})")
        del tagger
        free_gpu()
    comp = slot_comparison(cfg, fit_info)
    results = comp["results"]
    return {"files": [f"slots/{n}/" for n in fit_info] + [f"../reports/{SLOT_REPORT}", f"../reports/{SLOT_COMPARISON}",
                                                          "../reports/slots_eval.json"],
            "metric": {n: {"test_entity_f1": r["test"]["f1"], "val_entity_f1": r.get("val_entity_f1")}
                       for n, r in results.items()}, "e3_pass": comp["pass"]}


def step_slots_bert(cfg: dict[str, Any]) -> dict[str, Any]:
    """Spec §14 step 12: BERT-base-cased slot tagger, LR search + seeds, then the E3 comparison."""
    from chatbot.nlu.slot_base import load_slot_split
    from chatbot.nlu.slot_transformer import train_bert_multiseed

    reason = _gpu_skip_reason(cfg)
    if reason:
        return _skipped(reason)
    train, val, test = (load_slot_split(s, cfg) for s in ("train", "val", "test"))
    seeds = seeds_for(cfg, cfg.get("_cli", {}).get("seeds"))
    print(f"  bert: seeds {seeds}")
    t0 = time.perf_counter()
    tagger, report = train_bert_multiseed(cfg, train, val, test, seeds=seeds)
    elapsed = time.perf_counter() - t0
    for r in sorted([*report.lr_search, *[r for r in report.runs if r.seed == seeds[0]]], key=lambda r: r.lr or 0):
        print(f"    lr {r.lr:g}  seed {r.seed}: val {r.val_metric:.4f}")
    for r in report.runs:
        print(f"    seed {r.seed:<5} val {r.val_metric:.4f}  test entity-F1 {r.test_metrics.get('entity_f1', float('nan')):.4f}"
              f"  {r.train_time_sec:.0f}s  peak {r.peak_vram_gb:.2f} GB")
    print(f"  bert: lr {report.lr}, best seed {report.best_seed}; test entity-F1 {report.summary('entity_f1')}")
    free_gpu(tagger)
    comp = slot_comparison(cfg, {"bert": {"train_time_sec": round(elapsed, 1)}})
    return {"files": ["slots/bert/", "../reports/gpu_training.csv", f"../reports/{SLOT_REPORT}",
                      f"../reports/{SLOT_COMPARISON}", "../reports/slots_eval.json"],
            "metric": {"val_metric_mean": round(report.val_mean, 5), "lr": report.lr, "best_seed": report.best_seed,
                       "test_mean": {k: round(v, 5) for k, v in report.test_mean.items()},
                       "test_std": {k: round(v, 5) for k, v in report.test_std.items()}},
            "e3_pass": comp["pass"]}


# --- KB index, similarity weights, E4 / E5 (P6, spec §7.7 / §7.8) -----------------------------

E5_TARGET = {"mrr": 0.80}


def step_kb_index(cfg: dict[str, Any]) -> dict[str, Any]:
    """Spec §8 step 8: TF-IDF + LSA (KB passages, KB training questions, TRAIN utterances) and the KB SBERT cache."""
    from chatbot.qa.kb_docs import all_paragraphs, load_kb
    from chatbot.qa.kb_index import SBERT_CACHE, KBIndex
    from chatbot.similarity.text_similarity import RESOURCES_FILE, SimilarityResources, SimilarityScorer

    scorer = SimilarityScorer(cfg, embedding="sbert")          # CPU baseline: MiniLM
    docs = load_kb(get_path("kb", cfg))
    kb_texts = [p.text for p in all_paragraphs(docs).values()]
    kb_questions = [q["question"] for q in read_json(get_path("kb", cfg) / "kb_train_questions.json")["questions"]]
    corpus = [scorer.tokenize(t)[0] for t in kb_texts + kb_questions]
    n_kb = len(corpus)
    train_path = get_path("processed", cfg) / "pre_train.pkl"
    if train_path.exists():
        with train_path.open("rb") as fh:
            corpus += [list(p.content_tokens) for p in pickle.load(fh)["pre"]]
    else:
        logger.warning("%s missing (run --only preprocess): TF-IDF fitted on the KB only", train_path)
    res = SimilarityResources.fit(corpus, int(cfg.get("similarity", {}).get("lsa_components", 150)), int(cfg.get("seed", 42)))
    res.save(get_path("models", cfg) / RESOURCES_FILE)
    scorer.resources = res
    index = KBIndex(cfg, scorer=scorer)
    variance = float(res.svd.explained_variance_ratio_.sum())
    print(f"  TF-IDF on {len(corpus):,} texts ({n_kb} KB passages + questions), {len(res.vectorizer.vocabulary_):,} terms; "
          f"LSA k={res.svd.n_components} ({100 * variance:.1f}% variance); {len(index.passages)} passages indexed")
    return {"files": [RESOURCES_FILE, SBERT_CACHE],
            "metric": {"n_texts": len(corpus), "n_terms": len(res.vectorizer.vocabulary_),
                       "lsa_components": int(res.svd.n_components), "lsa_variance": round(variance, 4),
                       "n_passages": len(index.passages), "sbert": scorer.sbert is not None}}


def step_similarity(cfg: dict[str, Any]) -> dict[str, Any]:
    """Spec §8 step 9: learn the similarity weights on the 50 FIT questions; E4 and E5 on the 30 held-out ones."""
    from chatbot.evaluation.eval_qa import (
        ablation_retrieval,
        evaluate_kb_qa,
        evaluate_similarity,
        load_kb_eval,
        split_questions,
        weight_pairs,
    )
    from chatbot.qa.kb_docs import all_paragraphs, load_kb
    from chatbot.qa.kb_index import KBIndex
    from chatbot.qa.kb_qa import KBQA
    from chatbot.similarity.text_similarity import FEATURES, WEIGHTS_FILE, SimilarityScorer

    scorer = SimilarityScorer.load(cfg, embedding="sbert")     # CPU baseline: MiniLM
    scorer.weights, scorer.learned = dict(scorer.config_weights), False      # learn from scratch
    passages = {pid: p.text for pid, p in all_paragraphs(load_kb(get_path("kb", cfg))).items()}
    questions = load_kb_eval(cfg)
    fit_qs, test_qs = split_questions(questions)
    index = KBIndex(cfg, scorer=scorer)

    pairs, labels = weight_pairs(fit_qs, passages, seed=int(cfg.get("seed", 42)))
    config_weights = dict(scorer.config_weights)
    e5_config = evaluate_kb_qa(KBQA(cfg, index), test_qs)["metrics"]
    learned = scorer.fit_weights(pairs, labels)
    scorer.save_weights(get_path("models", cfg) / WEIGHTS_FILE)
    print("  weights  " + "  ".join(f"{f} {config_weights[f]:.2f}->{scorer.weights[f]:.2f}" for f in FEATURES)
          + f"  (learned: {scorer.learned}; LR train acc {scorer.fit_info['train_accuracy']:.3f})")

    e4 = evaluate_similarity(scorer, fit_qs, test_qs, passages, config_weights)
    e4["retrieval_ablation"] = ablation_retrieval(scorer, test_qs, passages)
    reports = get_path("reports", cfg)
    write_json(reports / "similarity_eval.json", {**e4, "weights": {"config": config_weights, "learned": learned,
                                                                     "used": scorer.weights},
                                                  "fit_info": scorer.fit_info})
    pd.DataFrame(e4["rows"]).merge(pd.DataFrame(e4["retrieval_ablation"]), on="measure", how="outer") \
        .to_csv(reports / "similarity_ablation.csv", index=False)
    print(f"  E4 (held-out {e4['n_test']}): " + "; ".join(
        f"{r['measure']}: r {r['pearson']:.3f} MAE {r['mae']:.3f} QWK {r['qwk']:.3f}" for r in e4["rows"][:2]))

    kbqa = KBQA(cfg, index)
    e5 = {split: evaluate_kb_qa(kbqa, qs) for split, qs in (("heldout", test_qs), ("all", questions))}
    passed = {k: bool(e5["heldout"]["metrics"][k] >= v) for k, v in E5_TARGET.items()}
    write_json(reports / "kb_qa_eval.json", {"heldout": e5["heldout"], "all": e5["all"]["metrics"],
                                             "heldout_config_weights": e5_config, "targets": E5_TARGET, "pass": passed})
    for split in ("heldout", "all"):
        m = e5[split]["metrics"]
        print(f"  E5 {split:<7} (n={m['n']}): P@1 {m['precision_at_1']:.3f}  R@3 {m['recall_at_3']:.3f}  MRR {m['mrr']:.3f}  "
              f"sent-acc@1 {m['sentence_accuracy_at_1']:.3f}  ROUGE-L {m['rouge_l']:.3f}  answered {m['answered_rate']:.2f}")
    print(f"  E5 held-out with the config weights: MRR {e5_config['mrr']:.3f}")
    print(f"  E5 target (MRR >= 0.80): {'PASS' if all(passed.values()) else 'FAIL'}")
    return {"files": [WEIGHTS_FILE, "../reports/similarity_eval.json", "../reports/similarity_ablation.csv",
                      "../reports/kb_qa_eval.json"],
            "metric": {"e4": e4["rows"][1], "e5_heldout": e5["heldout"]["metrics"], "weights": scorer.weights},
            "e5_pass": passed}


def step_response(cfg: dict[str, Any]) -> dict[str, Any]:
    """Spec §8 step 10: the response retriever (TRAIN Bitext instruction -> response pairs)."""
    from chatbot.response.retriever import RETRIEVER_FILE, ResponseRetriever, load_training_pairs

    pairs = load_training_pairs(cfg)
    retriever = ResponseRetriever().fit(pairs)
    retriever.save(get_path("models", cfg) / RETRIEVER_FILE)
    print(f"  {len(pairs):,} TRAIN (instruction, response) pairs for {len(retriever.by_intent)} intents "
          f"-> models/{RETRIEVER_FILE}")
    return {"files": [RETRIEVER_FILE], "metric": {"pairs": len(pairs), "intents": len(retriever.by_intent)}}


# --- GPU response generator (P-G4, spec §18.8) ---------------------------------------------------

def step_generator(cfg: dict[str, Any]) -> dict[str, Any]:
    """Spec §8 step 16: fine-tune FLAN-T5-base on TRAIN (instruction -> response) pairs; val ROUGE-L picks the epoch."""
    from chatbot.response.engine import ResponseEngine
    from chatbot.response.generator import build_pairs, finetune_generator, hyper_parameters
    from chatbot.response.retriever import load_bitext_pairs
    from chatbot.training.multiseed import log_gpu_training

    reason = _gpu_skip_reason(cfg)
    if reason:
        return _skipped(reason)
    hp = hyper_parameters(cfg)
    if not hp.get("enabled", True):
        return _skipped("gpu.generator.enabled is false")
    engine = ResponseEngine(cfg, retriever=None)
    train = build_pairs(load_bitext_pairs(cfg, "train"), engine)     # TRAIN only; VAL picks the epoch
    val = build_pairs(load_bitext_pairs(cfg, "val"), engine)
    print(f"  {len(train):,} TRAIN pairs, {len(val):,} VAL pairs ({hp['val_generate_samples']} generated per epoch)")
    info = finetune_generator(cfg, train, val)
    for h in info["history"]:
        print(f"    epoch {h['epoch']:g}: val ROUGE-L {h['rougeL']:.4f}  (loss {h['loss']:.3f})")
    print(f"  best epoch {info['best_epoch']:g}: val ROUGE-L {info['val_rougeL']:.4f}; {info['train_time_sec']:.0f}s, "
          f"peak {info['peak_vram_gb']:.2f} GB, batch {info['batch_size']} x {info['grad_accum']} ({info['precision']})")
    log_gpu_training({"model": "generator", "phase": "finetune", "seed": info["seed"], "lr": info["lr"],
                      "epochs_run": info["epochs_run"], "best_epoch": info["best_epoch"],
                      "train_time_sec": info["train_time_sec"], "peak_vram_gb": info["peak_vram_gb"],
                      "val_metric": info["val_rougeL"], "device": info["device"],
                      "notes": f"val ROUGE-L on {info['n_val_generated']} generated replies; {info['precision']}"})
    return {"files": ["generator/", "../reports/gpu_training.csv"],
            "metric": {k: info[k] for k in ("val_rougeL", "best_epoch", "epochs_run", "train_time_sec", "peak_vram_gb")}}


def step_response_eval(cfg: dict[str, Any]) -> dict[str, Any]:
    """E6: retrieval vs generator vs guarded generator (BLEU / ROUGE, oracle intent, guardrail rejections)."""
    from chatbot.evaluation.eval_response import E6_FILE, run_e6
    from chatbot.response.generator import is_trained

    reason = _gpu_skip_reason(cfg)
    if reason:
        return _skipped(reason)
    if not is_trained(cfg):
        return _skipped("generator not trained (--only generator)")
    rep = run_e6(cfg)
    print(f"  {rep['n']} TEST instructions; intent accuracy {rep['intent_accuracy']:.4f}")
    for variant, systems in rep["systems"].items():
        for name in ("retrieval", "generator", "guarded", "production"):
            m = systems[name]
            print(f"    {variant:<9} {name:<10} BLEU {m['bleu']:.4f}  ROUGE-1 {m['rouge1']:.4f}  "
                  f"ROUGE-2 {m['rouge2']:.4f}  ROUGE-L {m['rougeL']:.4f}")
    g = rep["guardrails"]["predicted"]
    print(f"  guardrails (predicted intent): rejection rate {g['rejection_rate']:.3f} (INFO intents "
          f"{g['info_rejection_rate']:.3f}); reasons {g['reasons']}")
    cal = rep["guardrail_calibration_val_gold"]
    print(f"  guardrails on VAL gold responses: false rejection {cal['false_rejection_rate']:.3f} {cal['reasons']}")
    p = rep["systems"]["predicted"]
    return {"files": [f"../reports/{E6_FILE}"],
            "metric": {"retrieval_rougeL": p["retrieval"]["rougeL"], "generator_rougeL": p["generator"]["rougeL"],
                       "guarded_rougeL": p["guarded"]["rougeL"], "rejection_rate": g["rejection_rate"]}}


def step_summary_eval(cfg: dict[str, Any]) -> dict[str, Any]:
    """E7: extractive vs DistilBART abstractive handoff summaries (ROUGE-1/2/L vs 20 references)."""
    from chatbot.evaluation.eval_summary import E7_FILE, run_e7

    rep = run_e7(cfg)
    for name, m in rep["systems"].items():
        print(f"    {name:<22} ROUGE-1 {m['rouge1']:.4f}  ROUGE-2 {m['rouge2']:.4f}  ROUGE-L {m['rougeL']:.4f}")
    print(f"  {rep['n']} reference summaries; abstractive model on {rep['summarizer']['device']}")
    return {"files": [f"../reports/{E7_FILE}"], "metric": rep["systems"]}


def step_latency_eval(cfg: dict[str, Any]) -> dict[str, Any]:
    """E9: per-turn latency (mean / p95) on GPU without / with the generator and on CPU; peak inference VRAM."""
    from chatbot.evaluation.eval_latency import CONFIGS, E9_FILE, format_report, run_e9

    configs = CONFIGS if _gpu_skip_reason(cfg) is None else ("cpu",)
    rep = run_e9(cfg, configs)
    for line in format_report(rep):
        print(line)
    metric: dict[str, Any] = {}
    for name, r in rep["configs"].items():
        if "all" in r:
            metric[f"{name}_mean_ms"] = r["all"]["mean"]
            metric[f"{name}_p95_ms"] = r["all"]["p95"]
            if "vram_peak_gb" in r:
                metric[f"{name}_peak_vram_gb"] = r["vram_peak_gb"]
    return {"files": [f"../reports/{E9_FILE}"], "metric": metric}


# --- GPU retrieval: bi-encoder, re-ranker, E5 (P-G3, spec §18.7 / §18.8) ---------------------------------

E5_GPU_TARGETS = {"mrr": 0.90, "recall_at_3": 0.95}


def _kb_retrieval_setup(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    from chatbot.qa.biencoder import selection_split
    from chatbot.qa.kb_docs import all_paragraphs, load_kb

    passages = all_paragraphs(load_kb(get_path("kb", cfg)))
    train_qs, holdout = selection_split(cfg)
    return passages, train_qs, holdout


def _dense_index(cfg: dict[str, Any]) -> Any:
    from chatbot.qa.biencoder import BiEncoder
    from chatbot.qa.kb_index import KBIndex

    return KBIndex(cfg).attach_dense(BiEncoder.load(cfg))


def step_biencoder(cfg: dict[str, Any]) -> dict[str, Any]:
    """Spec §8 step 14: fine-tune MPNet (MNRL + hard negatives), then tune the hybrid dense weight on the hold-out."""
    from chatbot.qa.biencoder import biencoder_dir, build_training_data, finetune_biencoder, hyper_parameters
    from chatbot.qa.kb_index import HYBRID_FILE, tune_hybrid_weight
    from chatbot.training.multiseed import log_gpu_training

    reason = _gpu_skip_reason(cfg)
    if reason:
        return _skipped(reason)
    passages, train_qs, holdout = _kb_retrieval_setup(cfg)
    data = build_training_data(cfg, train_qs, passages)
    print("  training examples: " + ", ".join(f"{k} {len(v):,}" for k, v in data.items())
          + f"; hold-out {len(holdout)} KB training questions")
    info = finetune_biencoder(cfg, data, holdout, passages)
    print(f"  hold-out MRR@10 {info['holdout_before']['mrr@10']:.4f} (zero-shot) -> {info['holdout_after']['mrr@10']:.4f} "
          f"(fine-tuned); {info['global_steps']} steps, {info['train_time_sec']:.0f}s, peak {info['peak_vram_gb']:.2f} GB")
    index = _dense_index(cfg)
    default = float(hyper_parameters(cfg)["hybrid_weight_dense"])
    w, table = tune_hybrid_weight(index, holdout, default)
    write_json(biencoder_dir(cfg) / HYBRID_FILE, {"weight": w, "default": default, "holdout_questions": len(holdout),
                                                  "grid": table})
    print("  hybrid weight (hold-out MRR): " + "  ".join(f"{r['weight']:g}:{r['mrr']:.3f}" for r in table) + f"  -> w = {w:g}")
    log_gpu_training({"model": "biencoder", "phase": "finetune", "seed": cfg.get("seed", 42),
                      "lr": hyper_parameters(cfg)["lr"], "epochs_run": hyper_parameters(cfg)["epochs"],
                      "train_time_sec": info["train_time_sec"], "peak_vram_gb": info["peak_vram_gb"],
                      "val_metric": info["holdout_after"]["mrr@10"], "device": info["device"],
                      "notes": f"hold-out MRR@10 zero-shot {info['holdout_before']['mrr@10']}; hybrid w={w}"})
    return {"files": ["biencoder/", "../reports/gpu_training.csv"], "metric": {**info, "hybrid_weight": w}}


def step_reranker(cfg: dict[str, Any]) -> dict[str, Any]:
    """Spec §8 step 15: fine-tune the cross-encoder on KB TRAIN questions (kept only if the hold-out improves)."""
    from chatbot.qa.reranker import finetune_reranker, hyper_parameters, reranker_examples
    from chatbot.training.multiseed import log_gpu_training

    reason = _gpu_skip_reason(cfg)
    if reason:
        return _skipped(reason)
    hp = hyper_parameters(cfg)
    if not hp.get("finetune", True):
        return _skipped("gpu.reranker.finetune is false (zero-shot cross-encoder)")
    passages, train_qs, holdout = _kb_retrieval_setup(cfg)
    index = _dense_index(cfg)
    top_n = int(hp["rerank_top_n"])
    from chatbot.evaluation.eval_qa import assert_no_eval_questions

    assert_no_eval_questions(holdout, cfg, "re-ranker selection")
    examples = reranker_examples(train_qs, passages, lambda q: [r.passage_id for r in index.hybrid(q, top_n)],
                                 int(hp["n_hard_negatives"]))
    info = finetune_reranker(cfg, examples, holdout, lambda q: index.hybrid(q, top_n))
    print(f"  {len(examples):,} pairs; hold-out MRR after re-ranking {info['holdout_mrr_zero_shot']:.4f} (zero-shot) -> "
          f"{info['holdout_mrr_fine_tuned']:.4f} (fine-tuned): keeping {info['kept']}; {info['train_time_sec']:.0f}s")
    log_gpu_training({"model": "reranker", "phase": "finetune", "seed": cfg.get("seed", 42), "lr": hp["lr"],
                      "epochs_run": hp["epochs"], "train_time_sec": info["train_time_sec"],
                      "peak_vram_gb": info["peak_vram_gb"], "val_metric": info["holdout_mrr_fine_tuned"],
                      "device": info["device"], "notes": f"zero-shot {info['holdout_mrr_zero_shot']}; kept {info['kept']}"})
    return {"files": ["reranker/", "reranker_meta.json", "../reports/gpu_training.csv"], "metric": info}


def step_kb_tune(cfg: dict[str, Any]) -> dict[str, Any]:
    """Tune the hybrid weight, the re-ranker fusion alpha and the reader threshold on the hold-out of the KB
    training questions (spec §18.7); evaluation questions are refused."""
    from chatbot.evaluation.eval_qa import assert_no_eval_questions
    from chatbot.qa.biencoder import hyper_parameters as be_hp
    from chatbot.qa.kb_qa import KBQA, tune_kb_retrieval, tune_reader_threshold
    from chatbot.qa.reranker import TUNED_FILE

    reason = _gpu_skip_reason(cfg)
    if reason:
        return _skipped(reason)
    _, _, questions = _kb_retrieval_setup(cfg)
    assert_no_eval_questions(questions, cfg, "kb_tune")
    tuned_path = get_path("models", cfg) / TUNED_FILE
    tuned_path.unlink(missing_ok=True)                 # tune from the config defaults, not from an older tuning
    kbqa = KBQA(cfg, mode="gpu")
    if kbqa.mode != "gpu":
        raise RuntimeError("GPU KB QA could not be loaded (train the biencoder step first)")
    w_grid = [round(x, 1) for x in [i / 10 for i in range(11)]]
    alpha_grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    best, rows = tune_kb_retrieval(kbqa, questions, w_grid, alpha_grid, float(be_hp(cfg)["hybrid_weight_dense"]))
    kbqa.index.hybrid_weight, kbqa.fusion_alpha = best["hybrid_weight"], best["fusion_alpha"]
    plain = next(r for r in rows if r["hybrid_weight"] == best["hybrid_weight"] and r["fusion_alpha"] == 1.0)
    print(f"  retrieval on {len(questions)} KB hold-out questions: w = {best['hybrid_weight']:g}, "
          f"alpha = {best['fusion_alpha']:g} -> P@1 {best['precision_at_1']:.3f}  R@3 {best['recall_at_3']:.3f}  "
          f"MRR {best['mrr']:.3f} (plain re-ranking at that w: MRR {plain['mrr']:.3f})")
    threshold, reader_rows = tune_reader_threshold(kbqa, questions, [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4])
    r = next(x for x in reader_rows if x["min_span_score"] == threshold)
    print(f"  reader min_span_score = {threshold:g}: answer from the gold paragraph {r['passage_accuracy']:.3f}, "
          f"reader used for {r['reader_rate']:.0%} of the answers")
    out = {"hybrid_weight": best["hybrid_weight"], "fusion_alpha": best["fusion_alpha"], "tuned_on": "kb_holdout",
           "n_questions": len(questions), "retrieval": best, "retrieval_grid": rows, "reader_grid": reader_rows}
    out["min_span_score"] = threshold
    write_json(tuned_path, out)
    return {"files": [TUNED_FILE], "metric": {k: v for k, v in out.items() if not k.endswith("grid")}}


def step_kb_qa_gpu(cfg: dict[str, Any]) -> dict[str, Any]:
    """E5 (GPU): retrieval ablation + reader answers on the KB evaluation questions."""
    from chatbot.evaluation.eval_qa import evaluate_kb_qa_gpu, load_kb_eval, retrieval_ablation_gpu, split_questions
    from chatbot.qa.biencoder import BiEncoder
    from chatbot.qa.kb_qa import KBQA

    reason = _gpu_skip_reason(cfg)
    if reason:
        return _skipped(reason)
    questions = load_kb_eval(cfg)
    _, heldout = split_questions(questions)
    kbqa = KBQA(cfg, mode="gpu")
    if kbqa.mode != "gpu":
        raise RuntimeError("GPU KB QA could not be loaded (train the biencoder step first)")
    cpu = KBQA(cfg, mode="cpu")
    zero = BiEncoder.load(cfg, fine_tuned=False)
    results: dict[str, Any] = {}
    rows = []
    for split, qs in (("heldout", heldout), ("all", questions)):
        abl = retrieval_ablation_gpu(kbqa, qs, zero_shot=zero, cpu_kbqa=cpu)
        ev = evaluate_kb_qa_gpu(kbqa, qs)
        results[split] = {"ablation": abl, "metrics": ev["metrics"], "rows": ev["rows"]}
        rows += [{"split": split, **r} for r in abl]
        print(f"  {split} (n={len(qs)})")
        for r in abl:
            print(f"    {r['system']:<22} P@1 {r['precision_at_1']:.3f}  R@3 {r['recall_at_3']:.3f}  MRR {r['mrr']:.3f}")
        m = ev["metrics"]
        print(f"    answers: sentence acc {m['sentence_accuracy']:.3f}  EM {m['exact_match']:.3f}  token-F1 {m['token_f1']:.3f}"
              f"  ROUGE-L {m['rouge_l']:.3f}  reader {m['reader_rate']:.2f}  answered {m['answered_rate']:.2f}")
    m = results["heldout"]["metrics"]
    passed = {k: bool(m[k] >= v) for k, v in E5_GPU_TARGETS.items()}
    reports = get_path("reports", cfg)
    pd.DataFrame(rows).to_csv(reports / "retrieval_ablation.csv", index=False)
    write_json(reports / "kb_qa_eval_gpu.json", {**results, "targets": E5_GPU_TARGETS, "pass": passed,
                                                 "hybrid_weight": kbqa.index.hybrid_weight,
                                                 "reranker": kbqa.reranker.name, "biencoder": kbqa.index.biencoder.name})
    print(f"  E5 GPU targets (held-out MRR >= 0.90, R@3 >= 0.95): {'PASS' if all(passed.values()) else 'FAIL ' + str(passed)}")
    return {"files": ["../reports/kb_qa_eval_gpu.json", "../reports/retrieval_ablation.csv"],
            "metric": {"heldout": m, "all": results["all"]["metrics"]}, "e5_gpu_pass": passed}


STEPS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "pos": step_pos,
    "spell": step_spell,
    "preprocess": step_preprocess,
    "w2v": step_w2v,
    "intent": step_intent,
    "ensemble": step_ensemble,
    "slots": step_slots,
    "kb_index": step_kb_index,
    "similarity": step_similarity,
    "response": step_response,
    "intent_bigru_gpu": step_intent_bigru_gpu,
    "intent_roberta": step_intent_roberta,
    "intent_deberta": step_intent_deberta,
    "slots_bert": step_slots_bert,
    "joint": step_joint,
    "biencoder": step_biencoder,
    "reranker": step_reranker,
    "kb_tune": step_kb_tune,
    "kb_qa_gpu": step_kb_qa_gpu,
    "ensemble_gpu": step_ensemble_gpu,
    "generator": step_generator,
    "response_eval": step_response_eval,
    "summary_eval": step_summary_eval,
    "latency_eval": step_latency_eval,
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
    p.add_argument("--resume", action="store_true",
                   help="skip the steps MANIFEST.json shows done with the same config hash (files still there)")
    p.add_argument("--list", action="store_true", help="print the steps in order and exit")
    p.add_argument("--debug", action="store_true", help="DEBUG logging on the console")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        print("\n".join(f"{i:>2}. {name}" for i, name in enumerate(STEPS, start=1)))
        return 0
    setup_logging(debug=args.debug, console_level=logging.INFO)
    cfg = load_config()
    if args.profile:
        cfg.setdefault("hardware", {})["profile"] = args.profile
    if args.force_distilbert:
        cfg.setdefault("intent", {}).setdefault("distilbert", {})["force"] = True
    cfg["_cli"] = {"seeds": args.seeds, "max_quality": bool(args.max_quality)}
    set_global_seed(cfg.get("seed", 42))
    steps = [s for s in (args.only or list(STEPS)) if s not in args.skip]
    manifest_path = get_path("models", cfg) / "MANIFEST.json"
    manifest = read_json(manifest_path) if args.resume and manifest_path.exists() else {}
    failures = 0
    for i, name in enumerate(steps, start=1):
        print(f"[{i}/{len(steps)}] {name}")
        if args.resume:
            reason = resume_reason(cfg, name, manifest)
            if reason is None:
                print("  already done with this config (--resume): skipped")
                continue
            print(f"  runs: {reason}")
        t0 = time.perf_counter()
        try:
            info = STEPS[name](cfg)
        except Exception as exc:
            logger.exception("Step %s failed", name)
            print(f"  {name} FAILED: {exc}")
            failures += 1
            free_gpu()
            continue
        free_gpu()                                   # spec §18: release the VRAM between steps
        elapsed = time.perf_counter() - t0
        update_manifest(cfg, name, {**info, "seconds": round(elapsed, 1)})
        logger.info("Step %s done in %.1fs", name, elapsed)
        print(f"  done in {elapsed:.1f}s")
    print("Done." if failures == 0 else f"Done with {failures} failure(s); see logs/chatbot.log.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
