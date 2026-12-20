"""``reports/SUMMARY.md``: every evaluation (E1–E10) in one generated page.

Course topic: Evaluation — reporting results honestly: one table per
evaluation, the CPU and GPU profiles side by side, each target with its
measured value and PASS / FAIL, and the evaluation-data isolation checks
(spec §9 "reports/SUMMARY.md: auto-generated tables of all of the above +
chosen production configuration").

:func:`build_summary` only reads the report files written by
``scripts/train_all.py`` and ``scripts/evaluate_all.py`` (a missing report
gives a "not available" line naming the command that writes it);
:func:`write_summary` writes the page. Nothing here computes a metric.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd

JSON_REPORTS = {
    "pos": "pos.json", "intent_cpu": "intent_eval.json", "intent_gpu": "intent_eval_gpu.json",
    "slots": "slots_eval.json", "similarity": "similarity_eval.json", "kb_cpu": "kb_qa_eval.json",
    "kb_gpu": "kb_qa_eval_gpu.json", "response": "response_eval.json", "summary": "summary_eval.json",
    "e2e": "e2e_eval.json", "latency": "latency_eval.json", "isolation": "isolation.json",
}
CSV_REPORTS = {
    "intent_models": "intent_models.csv", "slot_comparison": "slot_comparison.csv", "slot_models": "slot_models.csv",
    "similarity_ablation": "similarity_ablation.csv", "retrieval_ablation": "retrieval_ablation.csv",
    "gpu_training": "gpu_training.csv",
}
WRITER = {   # the command that writes each report
    "pos": "train_all.py --only pos", "intent_cpu": "train_all.py --only intent ensemble",
    "intent_gpu": "train_all.py --profile gpu --only ensemble_gpu", "slots": "train_all.py --only slots",
    "similarity": "train_all.py --only similarity", "kb_cpu": "train_all.py --only similarity",
    "kb_gpu": "evaluate_all.py --rerun E5", "response": "evaluate_all.py --rerun E6",
    "summary": "evaluate_all.py --rerun E7", "e2e": "evaluate_all.py --only E8",
    "latency": "evaluate_all.py --rerun E9", "isolation": "evaluate_all.py",
    "intent_models": "train_all.py --only intent", "slot_comparison": "evaluate_all.py --rerun E3",
    "slot_models": "train_all.py --only slots", "similarity_ablation": "train_all.py --only similarity",
    "retrieval_ablation": "evaluate_all.py --rerun E5", "gpu_training": "train_all.py --profile gpu",
}


# --- formatting helpers ----------------------------------------------------------------------------

def fmt(value: Any, digits: int = 4) -> str:
    """A table cell: rounded floats, ``-`` for missing values."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.1f}" if abs(value) >= 10 else f"{value:.{digits}f}"
    return str(value)


def mean_std(mean: Any, std: Any) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "-"
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return fmt(mean)
    return f"{mean:.4f} ± {std:.4f}"


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """A GitHub-flavoured markdown table."""
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return out


def verdict(ok: Any) -> str:
    return "-" if ok is None else ("**PASS**" if ok else "**FAIL**")


def missing(key: str) -> list[str]:
    return [f"_Not available: run `python scripts/{WRITER.get(key, 'train_all.py')}`._"]


# --- loading ---------------------------------------------------------------------------------------

def load_reports(reports_dir: str | Path) -> dict[str, Any]:
    """Every known report of ``reports_dir`` (None when the file does not exist)."""
    d = Path(reports_dir)
    out: dict[str, Any] = {}
    for key, name in JSON_REPORTS.items():
        out[key] = json.loads((d / name).read_text(encoding="utf-8")) if (d / name).exists() else None
    for key, name in CSV_REPORTS.items():
        out[key] = pd.read_csv(d / name) if (d / name).exists() else None
    return out


# --- targets ---------------------------------------------------------------------------------------

def targets(r: dict[str, Any]) -> list[tuple[str, str, str, Any, bool | None]]:
    """(evaluation, what, target, measured, pass) for every spec target with a report."""
    out: list[tuple[str, str, str, Any, bool | None]] = []
    names = {"clean_macro_f1": ("macro-F1 clean", ">="), "noisy_macro_f1": ("macro-F1 noisy", ">="),
             "oos_recall": ("OOS recall", ">="), "ece_max": ("ECE", "<=")}
    for key, prof in (("intent_cpu", "CPU"), ("intent_gpu", "GPU")):
        rep = r.get(key)
        if not rep:
            continue
        t = rep["targets"]
        for name, thr in t["thresholds"].items():
            label, op = names.get(name, (name, ">="))
            value_key = "ece" if name == "ece_max" else name
            out.append(("E2", f"{prof} production intent ({rep['production_model']}) {label}", f"{op} {thr}",
                        t["values"].get(value_key), t["pass"].get(value_key)))
    if r.get("slots"):
        s = r["slots"]
        for model, thr in s["targets"].items():
            if model in s["models"]:
                out.append(("E3", f"{model} slot entity-F1 (test)", f">= {thr}", s["models"][model]["test"]["f1"],
                            s["pass"].get(model)))
    if r.get("kb_cpu"):
        k = r["kb_cpu"]
        out.append(("E5", "CPU KB QA MRR (30 held-out)", f">= {k['targets']['mrr']}", k["heldout"]["metrics"]["mrr"],
                    k["pass"]["mrr"]))
    if r.get("kb_gpu"):
        k = r["kb_gpu"]
        for name, thr in k["targets"].items():
            label = {"mrr": "MRR", "recall_at_3": "Recall@3", "precision_at_1": "Precision@1"}.get(name, name)
            out.append(("E5", f"GPU KB QA {label} (30 held-out)", f">= {thr}", k["heldout"]["metrics"][name],
                        k["pass"][name]))
    if r.get("response"):
        rr = r["response"]
        p = rr["systems"]["predicted"]
        out.append(("E6", "generator ROUGE-L > retrieval (predicted intent)",
                    f"> {p['retrieval']['rougeL']:.4f}", p["generator"]["rougeL"],
                    rr["generator_beats_retrieval_rougeL"]["predicted"]))
    if r.get("e2e"):
        for name, rep in r["e2e"]["configs"].items():
            if "skipped" not in rep:
                m = rep["metrics"]
                out.append(("E8", f"{name.upper()} task success rate (40 dialogues)",
                            f">= {m['target_success_rate']}", m["success_rate"], m["meets_target"]))
    if r.get("latency"):
        for name, rep in r["latency"]["configs"].items():
            if "skipped" in rep:
                continue
            out.append(("E9", f"{name} mean ms / turn", f"< {rep['target_mean_ms']:.0f}", rep["all"]["mean"],
                        rep["meets_target"]))
            if "vram_peak_gb" in rep:
                out.append(("E9", f"{name} peak inference VRAM (GB)", f"< {rep['vram_target_gb']}",
                            rep["vram_peak_gb"], rep["vram_meets_target"]))
            probe = rep.get("generator_probe")
            if probe and probe.get("generator_turns"):
                out.append(("E9", f"{name}: turns the generator answers, mean ms", f"< {probe['target_mean_ms']:.0f}",
                            probe["all"]["mean"], probe["meets_target"]))
    return out


# --- sections --------------------------------------------------------------------------------------

def section_targets(r: dict[str, Any]) -> list[str]:
    rows = targets(r)
    n_pass = sum(1 for *_, ok in rows if ok)
    lines = ["## Targets at a glance", "", f"{n_pass} of {len(rows)} targets met.", ""]
    return lines + table(["Eval", "What", "Target", "Measured", "Result"],
                         [(e, w, t, v, verdict(ok)) for e, w, t, v, ok in rows])


def section_production(r: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    gpu = cfg.get("gpu", {})
    rows: list[tuple[str, str, str]] = []
    for key, prof in (("intent_cpu", "CPU"), ("intent_gpu", "GPU")):
        rep = r.get(key)
        if rep:
            ens = rep["ensemble"]
            members = ", ".join(f"{m} {ens['weights'].get(m, 0):.2f}" for m in ens["members"])
            th = ens["thresholds"]
            rows.append((prof, "intent", f"{rep['production_model']} (weights: {members}; OOS confidence < "
                                         f"{th.get('confidence')} or {ens['similarity_kind']} similarity < "
                                         f"{th.get('similarity')})"))
    if r.get("slots"):
        for prof, tagger in r["slots"].get("production_tagger", {}).items():
            rows.append((prof.upper(), "slot tagger", tagger))
    sent = cfg.get("sentiment", {})
    rows.append(("CPU", "sentiment", f"{sent.get('hf_model', '-')} + frustration lexicon"
                                     if sent.get("use_transformer", True) else "frustration lexicon"))
    rows.append(("GPU", "sentiment", str(gpu.get("sentiment", {}).get("model", "-"))))
    if r.get("kb_gpu"):
        rows.append(("GPU", "KB retrieval", f"hybrid TF-IDF + fine-tuned MPNet (dense weight {r['kb_gpu'].get('hybrid_weight')})"
                                            + (" + cross-encoder re-ranker" if r["kb_gpu"].get("reranker") else "")
                                            + "; SQuAD2 reader"))
    rows.append(("CPU", "KB retrieval", "weighted similarity measures (models/similarity_weights.json)"))
    gen = gpu.get("generator", {})
    rows.append(("GPU", "response text", f"retrieval + FLAN-T5 generator ({'on' if gen.get('enabled') else 'off'}, "
                                         f"intent types {', '.join(gen.get('use_for_types', []))}) with 5 guardrails"))
    rows.append(("CPU", "response text", "TF-IDF retrieval of Bitext responses + templates"))
    rows.append(("GPU", "handoff summary", f"extractive + {gpu.get('summarizer', {}).get('model', 'DistilBART')}"))
    return ["## Production configuration", ""] + table(["Profile", "Component", "Choice"], rows)


def section_e1(r: dict[str, Any]) -> list[str]:
    lines = ["## E1 — POS tagging", ""]
    rep = r.get("pos")
    if not rep:
        return lines + missing("pos")
    lines += [f"{rep['corpus']}, {rep['tagset']} tagset, {rep['split']['test_sents']} test sentences "
              f"({rep['split']['test_tokens']} tokens). Best: **{rep['best']}**.", ""]
    low = rep.get("accuracy_lowercased_test", {})
    return lines + table(["Tagger", "Accuracy", "Accuracy (lower-cased test)"],
                         [(k, v, low.get(k)) for k, v in rep["accuracy"].items()])


def section_e2(r: dict[str, Any]) -> list[str]:
    lines = ["## E2 — Intent classification", ""]
    cpu, gpu = r.get("intent_cpu"), r.get("intent_gpu")
    if cpu or gpu:
        def col(rep: Any, split: str, key: str) -> Any:
            return rep["test"][split][key] if rep else None
        rows = [(label, col(cpu, split, key), col(gpu, split, key))
                for label, split, key in (("accuracy (clean)", "clean", "accuracy"),
                                          ("macro-F1 (clean)", "clean", "macro_f1"),
                                          ("weighted-F1 (clean)", "clean", "weighted_f1"),
                                          ("accuracy (noisy)", "noisy", "accuracy"),
                                          ("macro-F1 (noisy)", "noisy", "macro_f1"),
                                          ("OOS precision (clean)", "clean", "oos_precision"),
                                          ("OOS recall (clean)", "clean", "oos_recall"),
                                          ("ms / utterance", "clean", "ms_per_utt"))]
        rows.append(("ECE (15 bins, clean)", None, gpu.get("ece_test") if gpu else None))
        lines += ["Production classifiers on the TEST split (2,661 utterances) and its noisy copy:", ""]
        lines += table(["Metric", f"CPU ({cpu['production_model'] if cpu else '-'})",
                        f"GPU ({gpu['production_model'] if gpu else '-'})"], rows)
    else:
        lines += missing("intent_cpu")
    df = r.get("intent_models")
    if df is not None:
        lines += ["", "Every model (mean ± std over the seeds for the GPU models):", ""]
        rows = [(m.model, m.family, m.device, m.val_macro_f1, m.clean_macro_f1, m.noisy_macro_f1,
                 mean_std(m.clean_macro_f1_mean, m.clean_macro_f1_std), m.oos_precision, m.oos_recall, m.ece_test,
                 m.train_time_sec) for m in df.itertuples()]
        lines += table(["Model", "Family", "Device", "Val macro-F1", "Clean macro-F1", "Noisy macro-F1",
                        "Clean macro-F1 (seeds)", "OOS P", "OOS R", "ECE", "Train s"], rows)
    for key, prof in (("intent_cpu", "CPU"), ("intent_gpu", "GPU")):
        rep = r.get(key)
        if rep and rep.get("top_confused_pairs_clean"):
            pairs = ", ".join(f"{p['gold']} → {p['pred']} ({p['count']})" for p in rep["top_confused_pairs_clean"][:8])
            lines += ["", f"Most confused pairs, {prof} (clean): {pairs}. Full lists in `reports/{JSON_REPORTS[key]}`; "
                          f"confusion matrices in `reports/intent_confusion{'_gpu' if prof == 'GPU' else ''}.csv`."]
    return lines


def section_e3(r: dict[str, Any]) -> list[str]:
    lines = ["## E3 — Slot tagging", ""]
    rep = r.get("slots")
    if not rep:
        return lines + missing("slots")
    rows = []
    for name, m in rep["models"].items():
        ms = m.get("multiseed") or {}
        rows.append((name, m["device"], m["test"]["precision"], m["test"]["recall"], m["test"]["f1"],
                     mean_std(ms.get("test_entity_f1_mean"), ms.get("test_entity_f1_std")) if ms else "-",
                     m["test"]["token_accuracy"], m.get("train_time_sec")))
    lines += ["Entity-level (exact span + type) on the TEST split:", ""]
    lines += table(["Tagger", "Device", "Precision", "Recall", "F1", "F1 (seeds)", "Token acc.", "Train s"], rows)
    df = r.get("slot_comparison")
    if df is not None:
        lines += ["", "Entity-F1 per slot type:", ""]
        cols = list(df.columns)
        lines += table(cols, df.itertuples(index=False, name=None))
    return lines


def section_e4(r: dict[str, Any]) -> list[str]:
    lines = ["## E4 — Text similarity", ""]
    df = r.get("similarity_ablation")
    if df is None:
        return lines + missing("similarity_ablation")
    n = (r.get("similarity") or {}).get("n_test", 30)
    lines += [f"Grading the {n} held-out KB questions against their passage (scores 1–5), each measure alone and "
              "combined; retrieval columns only for single measures:", ""]
    return lines + table(["Measure", "Pearson", "MAE", "QWK", "P@1", "R@3", "MRR"],
                         [(m.measure, m.pearson, m.mae, m.qwk, m.precision_at_1, m.recall_at_3, m.mrr)
                          for m in df.itertuples()])


def section_e5(r: dict[str, Any]) -> list[str]:
    lines = ["## E5 — Knowledge-base question answering", ""]
    cpu = (r.get("kb_cpu") or {}).get("heldout", {}).get("metrics")
    gpu = (r.get("kb_gpu") or {}).get("heldout", {}).get("metrics")
    if not (cpu or gpu):
        return lines + missing("kb_cpu")
    keys = [("Precision@1", "precision_at_1", "precision_at_1"), ("Recall@3", "recall_at_3", "recall_at_3"),
            ("MRR", "mrr", "mrr"), ("answer sentence acc@1", "sentence_accuracy_at_1", "sentence_accuracy"),
            ("ROUGE-L vs answer sentence", "rouge_l", "rouge_l"), ("reader exact match", None, "exact_match"),
            ("reader token-F1", None, "token_f1"), ("answered", "answered_rate", "answered_rate")]
    lines += ["30 held-out evaluation questions:", ""]
    lines += table(["Metric", "CPU", "GPU"], [(label, (cpu or {}).get(c) if c else None, (gpu or {}).get(g))
                                             for label, c, g in keys])
    df = r.get("retrieval_ablation")
    if df is not None:
        part = df[df["split"] == "heldout"]
        lines += ["", "Retrieval ablation (held-out):", ""]
        lines += table(["System", "P@1", "R@3", "MRR"],
                       [(m.system, m.precision_at_1, m.recall_at_3, m.mrr) for m in part.itertuples()])
    return lines


def section_e6(r: dict[str, Any]) -> list[str]:
    lines = ["## E6 — Response text", ""]
    rep = r.get("response")
    if not rep:
        return lines + missing("response")
    lines += [f"{rep['n']} sampled TEST instructions, gold placeholders filled with the same values. "
              f"Intent accuracy of the sample: {rep['intent_accuracy']:.3f}.", ""]
    rows = []
    for variant in ("predicted", "oracle"):
        for system in ("retrieval", "generator", "guarded", "production"):
            m = rep["systems"][variant].get(system)
            if m:
                rows.append((variant, system, m["bleu"], m["rouge1"], m["rouge2"], m["rougeL"]))
    lines += table(["Intent", "System", "BLEU", "ROUGE-1", "ROUGE-2", "ROUGE-L"], rows)
    g = rep["guardrails"]["predicted"]
    reasons = ", ".join(f"{k} {v}" for k, v in g.get("reasons", {}).items())
    lines += ["", f"Guardrails rejected {g['rejected']} of {g['checked']} generated replies "
                  f"({g['rejection_rate']:.1%}; INFO intents {g.get('info_rejection_rate', float('nan')):.1%}). "
                  f"Reasons: {reasons}."]
    return lines


def section_e7(r: dict[str, Any]) -> list[str]:
    lines = ["## E7 — Handoff summaries", ""]
    rep = r.get("summary")
    if not rep:
        return lines + missing("summary")
    lines += [f"{rep['n']} reference summaries; abstractive model {rep['summarizer'].get('model')}.", ""]
    return lines + table(["System", "ROUGE-1", "ROUGE-2", "ROUGE-L"],
                         [(k, v["rouge1"], v["rouge2"], v["rougeL"]) for k, v in rep["systems"].items()])


def section_e8(r: dict[str, Any]) -> list[str]:
    lines = ["## E8 — End-to-end dialogues", ""]
    rep = r.get("e2e")
    if not rep:
        return lines + missing("e2e")
    configs = {k: v for k, v in rep["configs"].items() if "skipped" not in v}
    lines += [f"Protocol: {rep['protocol']}.", ""]
    names = list(configs)
    get: list[tuple[str, Callable[[dict[str, Any]], Any]]] = [
        ("task success rate", lambda m: m["success_rate"]), ("outcome accuracy", lambda m: m["outcome_accuracy"]),
        ("intent accuracy", lambda m: m["intent_accuracy"]), ("slot accuracy", lambda m: m["slot_accuracy"]),
        ("dialogues with every slot right", lambda m: m["slot_dialogue_accuracy"]),
        ("customer name + e-mail", lambda m: m["customer_accuracy"]),
        ("escalation precision", lambda m: m["escalation"]["precision"]),
        ("escalation recall", lambda m: m["escalation"]["recall"]),
        ("escalation reason accuracy", lambda m: m["escalation"]["reason_accuracy"]),
        ("backend action accuracy", lambda m: m["backend_action_accuracy"]),
        ("avg. turns to completion", lambda m: m["avg_turns_to_completion"]),
        ("avg. user turns", lambda m: m["avg_user_turns"]),
        ("dialogues with a simulated 'skip'", lambda m: m.get("dialogues_with_simulated_skips"))]
    lines += table(["Metric", *[n.upper() for n in names]],
                   [(label, *[f(configs[n]["metrics"]) for n in names]) for label, f in get])
    outcomes = sorted({o for n in names for o in configs[n]["metrics"]["by_outcome"]})
    lines += ["", "Success by expected outcome:", ""]
    lines += table(["Expected outcome", *[n.upper() for n in names]],
                   [(o, *[f"{configs[n]['metrics']['by_outcome'][o]['success_rate']:.3f} "
                          f"(n={configs[n]['metrics']['by_outcome'][o]['n']})" for n in names]) for o in outcomes])
    for n in names:
        failed = [d for d in configs[n]["dialogues"] if not d["success"]]
        if failed:
            lines += ["", f"Failed dialogues ({n.upper()}):", ""]
            lines += table(["Id", "Title", "Failed", "Outcome", "Intent", "Escalation reason"],
                           [(d["id"], d["title"], ", ".join(d["failed"]), d["outcome"], d["intent"],
                             d["escalation_reason"]) for d in failed])
    return lines


def section_e9(r: dict[str, Any]) -> list[str]:
    lines = ["## E9 — Latency", ""]
    rep = r.get("latency")
    if not rep:
        return lines + missing("latency")
    rows = []
    for name, c in rep["configs"].items():
        if "skipped" in c:
            rows.append((name, "-", "-", "-", "-", f"skipped: {c['skipped']}"))
            continue
        vram = f"{c['vram_peak_gb']:.2f}" if "vram_peak_gb" in c else None
        rows.append((name, c["all"]["mean"], c["all"]["p95"], vram, f"< {c['target_mean_ms']:.0f}",
                     verdict(c["meets_target"])))
        probe = c.get("generator_probe")
        if probe and probe.get("generator_turns"):
            rows.append((f"{name}: generator turns ({probe['generator_turns']})", probe["all"]["mean"],
                         probe["all"]["p95"], None, f"< {probe['target_mean_ms']:.0f}", verdict(probe["meets_target"])))
    lines += [f"Protocol: {rep['protocol']}.", ""]
    return lines + table(["Configuration", "Mean ms", "p95 ms", "Peak VRAM GB", "Target", "Result"], rows)


def section_e10(r: dict[str, Any]) -> list[str]:
    lines = ["## E10 — GPU training runs", ""]
    df = r.get("gpu_training")
    if df is None or df.empty:
        return lines + missing("gpu_training")
    rows = []
    for (model, phase), g in df.groupby(["model", "phase"], sort=False):
        val = g["val_metric"].astype(float)
        rows.append((model, phase, len(g), f"{float(g['epochs_run'].mean()):.1f}",
                     ", ".join(str(int(x)) for x in g["best_epoch"].dropna()), round(float(g["train_time_sec"].sum()), 1),
                     f"{float(g['peak_vram_gb'].max()):.2f}", mean_std(float(val.mean()), float(val.std()) if len(g) > 1 else None)))
    lines += ["One row per model and phase (`reports/gpu_training.csv` has one line per run):", ""]
    return lines + table(["Model", "Phase", "Runs", "Epochs run (mean)", "Best epochs", "Total train s",
                          "Peak VRAM GB", "Val metric"], rows)


def section_isolation(r: dict[str, Any]) -> list[str]:
    lines = ["## Evaluation-data isolation", ""]
    rep = r.get("isolation")
    if not rep:
        return lines + missing("isolation")
    rows = []
    for name, c in rep["checks"].items():
        detail = ""
        if c.get("violations"):
            detail = "; ".join(c["violations"][:3])
        elif c.get("coincidences"):
            detail = f"{len(c['coincidences'])} of {c['n']}: " + "; ".join(f"\"{t}\"" for t in c["coincidences"][:3])
        kind = "must hold" if c["hard"] else f"rate {c['rate']:.2%} (tolerated <= {c['max_rate']:.0%})"
        rows.append((name, c["what"], kind, verdict(c["ok"]), detail))
    lines += table(["Check", "What", "Kind", "Result", "Details"], rows)
    return lines


SECTIONS = (section_e1, section_e2, section_e3, section_e4, section_e5, section_e6, section_e7, section_e8,
            section_e9, section_e10, section_isolation)


def build_summary(reports: dict[str, Any], cfg: dict[str, Any], generated_at: str | None = None) -> str:
    """The whole page as markdown."""
    stamp = generated_at or datetime.now().astimezone().isoformat(timespec="seconds")
    lines = ["# Nova chatbot — evaluation summary", "",
             f"_Generated by `scripts/evaluate_all.py` on {stamp} from the files in `reports/`. Do not edit by hand._",
             "", "Targets and protocols: spec §9 (E1–E9) and §18 (GPU additions, E10). TEST splits and "
             "`data/eval/` are used only here: never to train, tune or select (see the last section).", ""]
    lines += section_targets(reports) + [""] + section_production(reports, cfg) + [""]
    for section in SECTIONS:
        lines += section(reports) + [""]
    return "\n".join(lines).rstrip() + "\n"


def write_summary(cfg: dict[str, Any], reports_dir: str | Path | None = None) -> Path:
    """Build ``reports/SUMMARY.md`` from the reports on disk."""
    from chatbot.config import get_path

    d = Path(reports_dir) if reports_dir else get_path("reports", cfg)
    path = d / "SUMMARY.md"
    path.write_text(build_summary(load_reports(d), cfg), encoding="utf-8")
    return path
