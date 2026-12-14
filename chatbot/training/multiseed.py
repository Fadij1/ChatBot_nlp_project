"""Multi-seed runs, learning-rate search and the GPU training log.

Course topic: Evaluation of NLP systems — reproducible experiments (mean ± std
over random seeds, model selection on a validation set). Spec §18.3.

Protocol for each transformer model:
1. LR search: train seed 42 once per LR in the grid (full run, early
   stopping) and pick the LR with the best VALIDATION metric.
2. Train the remaining seeds with that LR. The seed-42 run from step 1 is
   reused.
3. Report test metrics as mean ± std over the seeds. Keep only the
   checkpoint of the seed with the best VALIDATION metric. Test metrics are
   never used to select anything.

Every run is appended to ``reports/gpu_training.csv`` (E10).
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from chatbot.utils.io import ensure_dir, write_json

logger = logging.getLogger(__name__)

DEFAULT_SEEDS: tuple[int, ...] = (42, 1337, 2026)

GPU_TRAINING_COLUMNS: tuple[str, ...] = (
    "timestamp", "model", "phase", "seed", "lr", "epochs_run", "best_epoch",
    "train_time_sec", "peak_vram_gb", "val_metric", "test_metrics", "device", "notes",
)


@dataclass
class RunOutcome:
    """What a ``train_fn(seed, lr)`` call returns.

    ``test_metrics`` are only reported (mean ± std); they never drive a choice.
    """

    val_metric: float
    test_metrics: dict[str, float] = field(default_factory=dict)
    checkpoint_dir: str | None = None
    epochs_run: int = 0
    best_epoch: int = 0
    train_time_sec: float = 0.0
    peak_vram_gb: float = 0.0
    device: str = ""
    seed: int = 0
    lr: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiSeedReport:
    """Result of :func:`run_seeds` / :func:`lr_search_then_seeds`."""

    name: str
    lr: float | None
    runs: list[RunOutcome]
    best_seed: int
    best_checkpoint: str | None
    test_mean: dict[str, float]
    test_std: dict[str, float]
    val_mean: float
    val_std: float
    lr_search: list[RunOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self, metric: str) -> str:
        """``"0.9871 ± 0.0012"`` for one test metric."""
        return f"{self.test_mean.get(metric, float('nan')):.4f} ± {self.test_std.get(metric, float('nan')):.4f}"


TrainFn = Callable[[int, float | None], RunOutcome]


def _std(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _pick_best(runs: Sequence[RunOutcome], greater_is_better: bool) -> RunOutcome:
    key = (lambda r: r.val_metric) if greater_is_better else (lambda r: -r.val_metric)
    return max(runs, key=key)


def log_gpu_training(row: dict[str, Any], path: str | Path | None = None) -> Path:
    """Append one row to ``reports/gpu_training.csv`` (header written on first use)."""
    if path is None:
        from chatbot.config import get_path

        path = get_path("reports") / "gpu_training.csv"
    path = Path(path)
    ensure_dir(path.parent)
    row = dict(row)
    row.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S"))
    if isinstance(row.get("test_metrics"), dict):
        row["test_metrics"] = json.dumps(row["test_metrics"], sort_keys=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=GPU_TRAINING_COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return path


def _log_run(name: str, phase: str, run: RunOutcome, csv_path: str | Path | None, notes: str = "") -> None:
    log_gpu_training(
        {
            "model": name, "phase": phase, "seed": run.seed, "lr": run.lr,
            "epochs_run": run.epochs_run, "best_epoch": run.best_epoch,
            "train_time_sec": run.train_time_sec, "peak_vram_gb": run.peak_vram_gb,
            "val_metric": run.val_metric, "test_metrics": run.test_metrics,
            "device": run.device, "notes": notes,
        },
        csv_path,
    )


def _train(train_fn: TrainFn, seed: int, lr: float | None) -> RunOutcome:
    from chatbot.config import set_global_seed

    set_global_seed(seed)
    run = train_fn(seed, lr)
    run.seed, run.lr = seed, lr
    return run


def _remove_checkpoint(run: RunOutcome, keep: str | None) -> None:
    ckpt = run.checkpoint_dir
    if not ckpt or ckpt == keep:
        return
    path = Path(ckpt)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
        logger.info("Removed checkpoint of seed %d: %s", run.seed, path)


def _summarise(
    name: str,
    lr: float | None,
    runs: list[RunOutcome],
    greater_is_better: bool,
    keep_best_only: bool,
    metrics_dir: str | Path | None,
    lr_runs: list[RunOutcome] | None = None,
) -> MultiSeedReport:
    best = _pick_best(runs, greater_is_better)
    metric_names = sorted({k for r in runs for k in r.test_metrics})
    test_mean = {m: statistics.fmean(r.test_metrics[m] for r in runs if m in r.test_metrics) for m in metric_names}
    test_std = {m: _std([r.test_metrics[m] for r in runs if m in r.test_metrics]) for m in metric_names}
    vals = [r.val_metric for r in runs]
    report = MultiSeedReport(
        name=name, lr=lr, runs=runs, best_seed=best.seed, best_checkpoint=best.checkpoint_dir,
        test_mean=test_mean, test_std=test_std, val_mean=statistics.fmean(vals), val_std=_std(vals),
        lr_search=list(lr_runs or []),
    )
    if metrics_dir is not None:
        out = ensure_dir(metrics_dir)
        for r in runs:
            write_json(out / f"seed_{r.seed}.json", asdict(r))
        write_json(out / "summary.json", report.to_dict())
    if keep_best_only:
        for r in [*runs, *(lr_runs or [])]:
            _remove_checkpoint(r, keep=best.checkpoint_dir)
    logger.info("[%s] best seed %d (val %.4f); test %s", name, best.seed, best.val_metric,
                {m: f"{test_mean[m]:.4f}±{test_std[m]:.4f}" for m in metric_names})
    return report


def run_seeds(
    train_fn: TrainFn,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    *,
    name: str = "model",
    lr: float | None = None,
    greater_is_better: bool = True,
    keep_best_only: bool = True,
    metrics_dir: str | Path | None = None,
    csv_path: str | Path | None = None,
    reuse: dict[int, RunOutcome] | None = None,
) -> MultiSeedReport:
    """Train once per seed, report test mean ± std, keep the best-VAL checkpoint.

    Args:
        train_fn: ``train_fn(seed, lr) -> RunOutcome``; the global seed is set first.
        seeds: seeds to run (config ``gpu.seeds``).
        lr: learning rate passed to every run.
        keep_best_only: delete the checkpoints of the other seeds (their metrics
            JSON stays in ``metrics_dir``).
        metrics_dir: where ``seed_<s>.json`` and ``summary.json`` go
            (default: no files).
        csv_path: E10 log; defaults to ``reports/gpu_training.csv``.
        reuse: already-finished runs by seed (e.g. seed 42 from the LR search).
    """
    if not seeds:
        raise ValueError("at least one seed is required")
    reuse = reuse or {}
    runs: list[RunOutcome] = []
    for seed in seeds:
        if seed in reuse:
            runs.append(reuse[seed])
            continue
        run = _train(train_fn, seed, lr)
        _log_run(name, "seed", run, csv_path)
        runs.append(run)
    return _summarise(name, lr, runs, greater_is_better, keep_best_only, metrics_dir)


def lr_search(
    train_fn: TrainFn,
    lr_grid: Sequence[float],
    *,
    seed: int = 42,
    name: str = "model",
    greater_is_better: bool = True,
    csv_path: str | Path | None = None,
) -> tuple[float, list[RunOutcome]]:
    """Train ``seed`` once per LR; return the LR with the best VALIDATION metric and all runs."""
    if not lr_grid:
        raise ValueError("lr_grid is empty")
    runs: list[RunOutcome] = []
    for lr in lr_grid:
        run = _train(train_fn, seed, lr)
        _log_run(name, "lr_search", run, csv_path)
        runs.append(run)
        logger.info("[%s] LR search lr=%g -> val %.4f", name, lr, run.val_metric)
    best = _pick_best(runs, greater_is_better)
    return float(best.lr), runs  # type: ignore[arg-type]


def lr_search_then_seeds(
    train_fn: TrainFn,
    lr_grid: Sequence[float],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    *,
    name: str = "model",
    greater_is_better: bool = True,
    metrics_dir: str | Path | None = None,
    csv_path: str | Path | None = None,
) -> MultiSeedReport:
    """Full protocol: LR search on ``seeds[0]``, then the other seeds with the best LR."""
    first = seeds[0]
    best_lr, lr_runs = lr_search(train_fn, lr_grid, seed=first, name=name,
                                 greater_is_better=greater_is_better, csv_path=csv_path)
    best_first = next(r for r in lr_runs if r.lr == best_lr)
    others = [r for r in lr_runs if r is not best_first]
    report = run_seeds(
        train_fn, seeds, name=name, lr=best_lr, greater_is_better=greater_is_better,
        keep_best_only=False, metrics_dir=None, csv_path=csv_path, reuse={first: best_first},
    )
    return _summarise(name, best_lr, report.runs, greater_is_better, True, metrics_dir, lr_runs=others)
