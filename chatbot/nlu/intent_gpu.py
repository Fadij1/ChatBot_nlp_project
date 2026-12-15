"""GPU-profile intent training driver: LR search, 3 seeds, calibration scores, model promotion.

Course topic: Evaluation of NLP systems — reproducible experiments (learning-rate
search and model selection on VALIDATION, mean ± std over random seeds) and
probability calibration (ECE before / after temperature scaling). Spec §18.3,
§18.5, §9 E2 (GPU).

:func:`train_intent_multiseed` trains one GPU intent model (``bigru_gpu``,
``roberta``, ``deberta``, ``joint``):

1. LR search on the first seed when the model's config block has an
   ``lr_grid`` with several values (RoBERTa / DeBERTa), then the other seeds
   with the best LR (:func:`chatbot.training.multiseed.lr_search_then_seeds`);
   otherwise every seed with the configured ``lr``.
2. Every run is saved to ``models/intent/<name>/runs/seed<s>_lr<lr>/`` and
   scored on the clean and noisy TEST sets (macro-F1, accuracy, argmax OOS
   recall, ECE with and without the temperature). Test scores are only
   reported (mean ± std); they never select anything.
3. The run with the best VALIDATION metric is moved to
   ``models/intent/<name>/``; the other checkpoints are deleted and their
   metrics stay in ``models/intent/<name>/seeds/``. Every run is logged to
   ``reports/gpu_training.csv`` (E10).
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from chatbot.evaluation.eval_intent import oos_precision_recall, proba_ece
from chatbot.nlu.intent_base import META_FILE, IntentData, IntentModel, create_intent_model, intent_models_dir, load_intent_model
from chatbot.training.calibration import apply_temperature
from chatbot.training.multiseed import MultiSeedReport, RunOutcome, lr_search_then_seeds, run_seeds
from chatbot.utils.io import ensure_dir, read_json, write_json

logger = logging.getLogger(__name__)

GPU_INTENT_MODELS: tuple[str, ...] = ("bigru_gpu", "roberta", "deberta", "joint")
TRANSFORMER_MEMBERS: tuple[str, ...] = ("roberta", "deberta")
CONFIG_BLOCK = {"bigru_gpu": "bigru", "roberta": "intent_roberta", "deberta": "intent_deberta", "joint": "joint"}

# Spec §9, E2 GPU-profile targets.
E2_GPU_TARGETS: dict[str, float] = {"clean_macro_f1": 0.985, "noisy_macro_f1": 0.93, "oos_recall": 0.90}
E2_GPU_MAX_ECE = 0.03


def model_block(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    return dict(cfg.get("gpu", {}).get(CONFIG_BLOCK.get(name, name), {}))


def lr_grid_for(cfg: dict[str, Any], name: str) -> list[float]:
    """``lr_grid`` of the model's block, or ``[lr]``, or ``[]`` (the model's own default)."""
    block = model_block(cfg, name)
    if block.get("lr_grid"):
        return [float(x) for x in block["lr_grid"]]
    return [float(block["lr"])] if "lr" in block else []


def seeds_for(cfg: dict[str, Any], n: int | None = None) -> list[int]:
    seeds = [int(s) for s in cfg.get("gpu", {}).get("seeds", [42, 1337, 2026])]
    return seeds[: max(1, n)] if n else seeds


# --- scoring --------------------------------------------------------------------------

def model_logits(model: IntentModel, pre: Sequence[Any]) -> tuple[np.ndarray, float]:
    """Raw logits and the model's temperature (models without ``logits`` -> log-probabilities, T = 1)."""
    if hasattr(model, "logits"):
        return np.asarray(model.logits(pre), dtype=np.float64), float(getattr(model, "temperature", 1.0))
    return np.log(np.clip(model.predict_proba(pre), 1e-12, 1.0)), 1.0


def score_split(model: IntentModel, data: IntentData) -> dict[str, float]:
    """Argmax metrics + ECE (calibrated and T = 1) of one model on one split."""
    from sklearn.metrics import accuracy_score, f1_score

    logits, temperature = model_logits(model, data.pre)
    proba = apply_temperature(logits, temperature)
    pred = [model.labels[j] for j in proba.argmax(axis=1)]
    _, oos_recall = oos_precision_recall(data.labels, pred)
    return {"macro_f1": round(float(f1_score(data.labels, pred, average="macro", zero_division=0)), 5),
            "accuracy": round(float(accuracy_score(data.labels, pred)), 5), "oos_recall": oos_recall,
            "ece": proba_ece(proba, model.labels, data.labels),
            "ece_uncalibrated": proba_ece(apply_temperature(logits, 1.0), model.labels, data.labels)}


def run_test_metrics(model: IntentModel, data: dict[str, IntentData], cfg: dict[str, Any]) -> dict[str, float]:
    """``clean_*`` / ``noisy_*`` scores (+ slot-head scores on ``slots_test`` for ``joint``)."""
    out: dict[str, float] = {}
    for split, key in (("clean", "test"), ("noisy", "noisy")):
        if key in data:
            out.update({f"{split}_{k}": v for k, v in score_split(model, data[key]).items()})
    if hasattr(model, "slot_scores"):
        try:
            from chatbot.nlu.joint_model import load_slot_split

            out.update(model.slot_scores(load_slot_split("test", cfg)))
        except FileNotFoundError as exc:
            logger.warning("slot test scores skipped: %s", exc)
    return out


# --- multi-seed training ------------------------------------------------------------------

def _run_dir(final_dir: Path, seed: int, lr: float | None) -> Path:
    return final_dir / "runs" / f"seed{seed}_lr{'cfg' if lr is None else f'{lr:g}'}"


def promote_run(best_dir: Path, final_dir: Path) -> None:
    """Replace the model files in ``final_dir`` by those of ``best_dir``; drop ``runs/``."""
    for item in list(final_dir.iterdir()):
        if item.name in ("runs", "seeds"):
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    for item in best_dir.iterdir():
        shutil.move(str(item), str(final_dir / item.name))
    shutil.rmtree(final_dir / "runs", ignore_errors=True)


def train_intent_multiseed(name: str, cfg: dict[str, Any], data: dict[str, IntentData], seeds: Sequence[int] | None = None,
                           lr_grid: Sequence[float] | None = None,
                           csv_path: str | Path | None = None) -> tuple[IntentModel, MultiSeedReport]:
    """LR search (if a grid is configured) + seeds; returns the best-VAL model (loaded) and the report.

    ``data`` holds ``train`` / ``val`` (training, selection) and ``test`` /
    ``noisy`` (reporting only).
    """
    from chatbot.hw import free_gpu

    seeds = list(seeds or seeds_for(cfg))
    final_dir = ensure_dir(intent_models_dir(cfg) / name)
    shutil.rmtree(final_dir / "runs", ignore_errors=True)
    grid = list(lr_grid) if lr_grid is not None else lr_grid_for(cfg, name)

    def train_fn(seed: int, lr: float | None) -> RunOutcome:
        run_cfg = {**cfg, "seed": seed}
        t0 = time.perf_counter()
        model = create_intent_model(name, run_cfg).fit(data["train"], data["val"], lr=lr)
        train_time = time.perf_counter() - t0
        ckpt = model.save(_run_dir(final_dir, seed, lr))
        tests = run_test_metrics(model, data, cfg)
        info = model.train_info
        outcome = RunOutcome(
            val_metric=float(info.get("val_metric", info["val_macro_f1"])), test_metrics=tests, checkpoint_dir=str(ckpt),
            epochs_run=int(info.get("epochs_run", 0)), best_epoch=int(info.get("best_epoch", 0)),
            train_time_sec=round(train_time, 1), peak_vram_gb=float(info.get("peak_vram_gb", 0.0)),
            device=str(info.get("device", "")),
            extra={k: info[k] for k in ("val_macro_f1", "val_slot_entity_f1", "temperature", "val_ece_before",
                                        "val_ece_after", "max_len", "final_batch_size") if k in info})
        logger.info("[%s] seed %d lr %s: val %.4f, test clean F1 %.4f, noisy F1 %.4f, ECE %.4f (T=1: %.4f)",
                    name, seed, lr, outcome.val_metric, tests.get("clean_macro_f1", float("nan")),
                    tests.get("noisy_macro_f1", float("nan")), tests.get("clean_ece", float("nan")),
                    tests.get("clean_ece_uncalibrated", float("nan")))
        del model
        free_gpu()
        return outcome

    metrics_dir = final_dir / "seeds"
    shutil.rmtree(metrics_dir, ignore_errors=True)
    if len(grid) > 1:
        report = lr_search_then_seeds(train_fn, grid, seeds, name=name, metrics_dir=metrics_dir, csv_path=csv_path)
    else:
        report = run_seeds(train_fn, seeds, name=name, lr=grid[0] if grid else None, metrics_dir=metrics_dir,
                           csv_path=csv_path)
    if not report.best_checkpoint:
        raise RuntimeError(f"{name}: no checkpoint was kept")
    promote_run(Path(report.best_checkpoint), final_dir)

    meta = read_json(final_dir / META_FILE)
    meta.setdefault("train_info", {})["multiseed"] = {
        "seeds": [r.seed for r in report.runs], "lr": report.lr, "best_seed": report.best_seed,
        "val_mean": round(report.val_mean, 5), "val_std": round(report.val_std, 5),
        "test_mean": {k: round(v, 5) for k, v in report.test_mean.items()},
        "test_std": {k: round(v, 5) for k, v in report.test_std.items()},
        "lr_search": [{"lr": r.lr, "val_metric": round(r.val_metric, 5)}
                      for r in sorted([*report.lr_search, *[r for r in report.runs if r.seed == seeds[0]]],
                                      key=lambda r: r.lr or 0.0)] if len(grid) > 1 else [],
    }
    write_json(final_dir / META_FILE, meta)
    return load_intent_model(final_dir, cfg=cfg), report


# --- GPU ensemble members -------------------------------------------------------------------

def trained_val_f1(cfg: dict[str, Any], name: str) -> float | None:
    """Val macro-F1 recorded in ``models/intent/<name>/meta.json``, or None if not trained."""
    path = intent_models_dir(cfg) / name / META_FILE
    if not path.exists():
        return None
    return float(read_json(path).get("train_info", {}).get("val_macro_f1", float("nan")))


def choose_transformer_member(cfg: dict[str, Any]) -> str | None:
    """``roberta`` or ``deberta``: whichever trained model has the better VAL macro-F1 (spec §18.5 G-M2)."""
    scores = {n: f for n in TRANSFORMER_MEMBERS if (f := trained_val_f1(cfg, n)) is not None and not np.isnan(f)}
    return max(scores, key=lambda n: scores[n]) if scores else None


def gpu_ensemble_spec(cfg: dict[str, Any]) -> tuple[list[str], dict[str, float]]:
    """Members and start weights of ``ensemble_gpu`` from ``intent.gpu_ensemble_members``.

    The ``roberta`` entry stands for "the transformer member" and becomes
    ``deberta`` when DeBERTa is trained and better on val.
    """
    members = dict(cfg.get("intent", {}).get("gpu_ensemble_members", {"roberta": 0.6, "tfidf_svm": 0.2, "bigru_gpu": 0.2}))
    best = choose_transformer_member(cfg)
    out: dict[str, float] = {}
    for name, weight in members.items():
        if name in TRANSFORMER_MEMBERS and best is not None:
            name = best
        out[name] = out.get(name, 0.0) + float(weight)
    return list(out), out
