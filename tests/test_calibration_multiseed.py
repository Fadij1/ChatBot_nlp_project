"""Tests for calibration.py, multiseed.py and evaluation/metrics.py.

Course topic: Evaluation of NLP systems — calibration, multi-seed reporting,
entity-level F1.
"""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from chatbot.evaluation.metrics import bio_to_spans, entity_prf, token_accuracy
from chatbot.training.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    load_temperature,
    save_calibration,
)
from chatbot.training.multiseed import (
    GPU_TRAINING_COLUMNS,
    RunOutcome,
    log_gpu_training,
    lr_search,
    lr_search_then_seeds,
    run_seeds,
)


# --- calibration ----------------------------------------------------------------

def _overconfident(n: int = 2000, seed: int = 0, scale: float = 4.0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 5, n)
    true_logits = rng.normal(size=(n, 5))
    true_logits[np.arange(n), labels] += 1.5
    return true_logits * scale, labels  # scaled-up logits = over-confident


def test_fit_temperature_recovers_scale() -> None:
    # logits = N(0, 1) + 1.5 on the true class -> the Bayes posterior is
    # softmax(1.5 * logits), so for logits scaled by 4 the ideal T is 4 / 1.5.
    logits, labels = _overconfident(scale=4.0)
    t = fit_temperature(logits, labels)
    assert t == pytest.approx(4.0 / 1.5, rel=0.1)


def test_temperature_reduces_ece() -> None:
    logits, labels = _overconfident(scale=4.0)
    t = fit_temperature(logits, labels)
    before = expected_calibration_error(apply_temperature(logits, 1.0), labels)
    after = expected_calibration_error(apply_temperature(logits, t), labels)
    assert after < before
    assert after < 0.05


def test_ece_perfect_and_worst_cases() -> None:
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(probs, np.array([0, 1])) == pytest.approx(0.0)
    assert expected_calibration_error(probs, np.array([1, 0])) == pytest.approx(1.0)
    half = np.array([[0.5, 0.5]] * 4)
    assert expected_calibration_error(half, np.array([0, 0, 1, 1])) == pytest.approx(0.0)


def test_fit_temperature_validates_shapes() -> None:
    with pytest.raises(ValueError):
        fit_temperature(np.zeros((3, 2)), np.zeros(2))


def test_save_and_load_temperature(tmp_path) -> None:
    save_calibration(tmp_path, 1.7, ece_before=0.1, ece_after=0.02)
    assert load_temperature(tmp_path) == pytest.approx(1.7)
    assert json.loads((tmp_path / "calibration.json").read_text())["ece_after"] == 0.02
    assert load_temperature(tmp_path / "missing") == 1.0


# --- multiseed ------------------------------------------------------------------

def _fake_train(tmp_path, val_by_seed_lr):
    calls: list[tuple[int, float | None]] = []

    def train_fn(seed: int, lr: float | None) -> RunOutcome:
        calls.append((seed, lr))
        ckpt = tmp_path / f"ckpt_{seed}_{lr}"
        ckpt.mkdir()
        (ckpt / "model.pt").write_text("x")
        val = val_by_seed_lr(seed, lr)
        # test metric deliberately anti-correlated with val: selection must ignore it
        return RunOutcome(val_metric=val, test_metrics={"macro_f1": 1.0 - val}, checkpoint_dir=str(ckpt),
                          epochs_run=3, best_epoch=2, device="cpu")

    return train_fn, calls


def test_run_seeds_mean_std_and_best_by_val(tmp_path) -> None:
    vals = {42: 0.90, 1337: 0.95, 2026: 0.92}
    train_fn, calls = _fake_train(tmp_path, lambda s, lr: vals[s])
    csv_path = tmp_path / "gpu_training.csv"
    rep = run_seeds(train_fn, [42, 1337, 2026], name="m", lr=2e-5, metrics_dir=tmp_path / "metrics",
                    csv_path=csv_path)
    assert [c[0] for c in calls] == [42, 1337, 2026]
    assert rep.best_seed == 1337
    assert rep.test_mean["macro_f1"] == pytest.approx(np.mean([0.10, 0.05, 0.08]))
    assert rep.test_std["macro_f1"] == pytest.approx(np.std([0.10, 0.05, 0.08], ddof=1))
    assert "±" in rep.summary("macro_f1")
    # only the best-val checkpoint survives; metrics JSON is kept for all seeds
    assert (tmp_path / "ckpt_1337_2e-05").exists()
    assert not (tmp_path / "ckpt_42_2e-05").exists() and not (tmp_path / "ckpt_2026_2e-05").exists()
    assert {p.name for p in (tmp_path / "metrics").iterdir()} == {"seed_42.json", "seed_1337.json",
                                                                 "seed_2026.json", "summary.json"}
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 3 and rows[0]["phase"] == "seed" and rows[0]["model"] == "m"


def test_lr_search_picks_best_val(tmp_path) -> None:
    train_fn, _ = _fake_train(tmp_path, lambda s, lr: {1e-5: 0.8, 2e-5: 0.9, 3e-5: 0.85}[lr])
    best_lr, runs = lr_search(train_fn, [1e-5, 2e-5, 3e-5], name="m", csv_path=tmp_path / "e10.csv")
    assert best_lr == 2e-5 and len(runs) == 3


def test_lower_is_better_selection(tmp_path) -> None:
    train_fn, _ = _fake_train(tmp_path, lambda s, lr: {42: 0.3, 1337: 0.1}[s])
    rep = run_seeds(train_fn, [42, 1337], greater_is_better=False, csv_path=tmp_path / "e10.csv")
    assert rep.best_seed == 1337


def test_full_protocol_reuses_seed42_run(tmp_path) -> None:
    def val(seed, lr):
        return {1e-5: 0.80, 2e-5: 0.90}[lr] + {42: 0.0, 1337: 0.02, 2026: -0.01}[seed]

    train_fn, calls = _fake_train(tmp_path, val)
    csv_path = tmp_path / "e10.csv"
    rep = lr_search_then_seeds(train_fn, [1e-5, 2e-5], [42, 1337, 2026], name="roberta", csv_path=csv_path)
    assert calls == [(42, 1e-5), (42, 2e-5), (1337, 2e-5), (2026, 2e-5)]
    assert rep.lr == 2e-5 and rep.best_seed == 1337
    assert [r.seed for r in rep.runs] == [42, 1337, 2026]
    remaining = sorted(p.name for p in tmp_path.glob("ckpt_*"))
    assert remaining == ["ckpt_1337_2e-05"]
    phases = [r["phase"] for r in csv.DictReader(csv_path.open(encoding="utf-8"))]
    assert phases == ["lr_search", "lr_search", "seed", "seed"]


def test_log_gpu_training_header_once(tmp_path) -> None:
    path = tmp_path / "r.csv"
    log_gpu_training({"model": "a", "test_metrics": {"f1": 0.9}, "unknown": 1}, path)
    log_gpu_training({"model": "b"}, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == list(GPU_TRAINING_COLUMNS)
    assert len(lines) == 3


# --- entity metrics -----------------------------------------------------------------

def test_bio_to_spans() -> None:
    tags = ["O", "B-email", "I-email", "O", "I-name", "I-name", "B-name", "B-order"]
    assert bio_to_spans(tags) == [("email", 1, 3), ("name", 4, 6), ("name", 6, 7), ("order", 7, 8)]
    assert bio_to_spans(["B-x", "I-y"]) == [("x", 0, 1), ("y", 1, 2)]


def test_entity_prf_exact_boundaries() -> None:
    gold = [["B-name", "I-name", "O", "B-email"]]
    pred = [["B-name", "O", "O", "B-email"]]  # name boundary wrong
    overall, per_type = entity_prf(gold, pred)
    assert overall.precision == pytest.approx(0.5) and overall.recall == pytest.approx(0.5)
    assert per_type["email"].f1 == 1.0 and per_type["name"].f1 == 0.0
    assert token_accuracy(gold, pred) == pytest.approx(0.75)


def test_entity_prf_empty() -> None:
    overall, per_type = entity_prf([["O", "O"]], [["O", "O"]])
    assert overall.f1 == 0.0 and per_type == {}
