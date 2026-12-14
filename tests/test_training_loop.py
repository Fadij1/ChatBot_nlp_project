"""Tests for chatbot.training.loop (train_amp) on tiny models.

Course topic: NLP with Deep Learning — training neural networks.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from chatbot.training.loop import LoopConfig, build_optimizer, train_amp

CPU = torch.device("cpu")


def _data(n: int = 64, seed: int = 0) -> TensorDataset:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=g)
    y = (x[:, 0] > 0).long()
    return TensorDataset(x, y)


class TinyClassifier(nn.Module):
    """Linear classifier that returns its loss when given labels."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 2)
        self.norm = nn.LayerNorm(8)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None):
        logits = self.fc(self.norm(x))
        if y is None:
            return logits
        return {"loss": nn.functional.cross_entropy(logits, y), "logits": logits}


def accuracy(model: nn.Module, loader, device: torch.device) -> float:
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(-1)
        correct += int((pred == y).sum())
        total += len(y)
    return correct / total


def _cfg(tmp_path, **kw) -> LoopConfig:
    base = dict(name="tiny", batch_size=16, lr=0.05, epochs=8, patience=3, clip_grad_norm=1.0,
                warmup_ratio=0.1, output_dir=str(tmp_path / "tiny"))
    base.update(kw)
    return LoopConfig(**base)


def test_train_amp_learns_and_saves_best(tmp_path) -> None:
    torch.manual_seed(0)
    model = TinyClassifier()
    res = train_amp(model, _data(), _data(32, seed=1), None, _cfg(tmp_path), accuracy, device=CPU)
    assert res.best_metric >= 0.8
    assert 1 <= res.best_epoch <= res.epochs_run <= 8
    assert (tmp_path / "tiny" / "best" / "model.pt").exists()
    assert (tmp_path / "tiny" / "best" / "train_state.json").exists()
    assert res.history and {"train_loss", "val_metric", "lr", "epoch_time_sec", "peak_vram_gb"} <= set(res.history[0])
    # best weights are loaded at the end
    assert accuracy(model, torch.utils.data.DataLoader(_data(32, seed=1), batch_size=8), CPU) == pytest.approx(res.best_metric)


def test_early_stopping_with_constant_metric(tmp_path) -> None:
    res = train_amp(TinyClassifier(), _data(), _data(16), None, _cfg(tmp_path, epochs=20, patience=2),
                    lambda m, l, d: 0.5, device=CPU)
    assert res.best_epoch == 1
    assert res.epochs_run == 3  # best at 1, then 2 bad epochs


def test_lower_is_better_and_dict_metric(tmp_path) -> None:
    values = iter([3.0, 1.0, 2.0, 2.5, 2.5])
    res = train_amp(TinyClassifier(), _data(), _data(16), None,
                    _cfg(tmp_path, epochs=5, patience=2, metric_key="loss", save_best=False),
                    lambda m, l, d: {"loss": next(values), "acc": 0.0}, greater_is_better=False, device=CPU)
    assert res.best_epoch == 2 and res.best_metric == 1.0
    assert res.checkpoint_path is None


def test_max_steps_stops_after_two_steps(tmp_path) -> None:
    res = train_amp(TinyClassifier(), _data(64), _data(16), None,
                    _cfg(tmp_path, batch_size=8, max_steps=2), accuracy, device=CPU)
    assert res.epochs_run == 1
    assert len(res.history) == 1


def test_custom_loss_fn_and_accumulation(tmp_path) -> None:
    def loss_fn(model, batch):
        x, y = batch
        return nn.functional.cross_entropy(model(x), y)

    res = train_amp(TinyClassifier(), _data(), _data(16), None, _cfg(tmp_path, accum_steps=3, epochs=2),
                    accuracy, loss_fn=loss_fn, device=CPU)
    assert res.final_accum_steps == 3


def test_no_weight_decay_on_bias_and_norm() -> None:
    opt = build_optimizer(TinyClassifier(), lr=1e-3, weight_decay=0.01)
    decayed = {id(p) for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]}
    model_params = dict(TinyClassifier().named_parameters())
    assert len(decayed) == 1  # only fc.weight
    assert len(model_params) == 4


def test_set_epoch_called_each_epoch(tmp_path) -> None:
    class EpochDataset(TensorDataset):
        seen: list[int] = []

        def set_epoch(self, epoch: int) -> None:
            self.seen.append(epoch)

    base = _data()
    ds = EpochDataset(*base.tensors)
    train_amp(TinyClassifier(), ds, _data(16), None, _cfg(tmp_path, epochs=3, patience=5), accuracy, device=CPU)
    assert ds.seen == [1, 2, 3]


def test_non_oom_errors_propagate(tmp_path) -> None:
    class Broken(TinyClassifier):
        def forward(self, x, y=None):
            raise ValueError("bug")

    with pytest.raises(ValueError, match="bug"):
        train_amp(Broken(), _data(), _data(16), None, _cfg(tmp_path), accuracy, device=CPU)


class OOMAboveBatch(TinyClassifier):
    """Raises a CUDA OOM error whenever a training batch is larger than ``limit``."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit
        self.ckpt = False

    def gradient_checkpointing_enable(self) -> None:
        self.ckpt = True

    def forward(self, x, y=None):
        if self.training and x.size(0) > self.limit:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return super().forward(x, y)


def test_forced_oom_halves_batch_and_doubles_accumulation(tmp_path) -> None:
    model = OOMAboveBatch(limit=8)
    res = train_amp(model, _data(), _data(16), None, _cfg(tmp_path, batch_size=32, accum_steps=1, epochs=2),
                    accuracy, device=CPU)
    assert res.oom_events == 2
    assert res.final_batch_size == 8
    assert res.final_accum_steps == 4  # effective batch 32 kept
    assert res.gradient_checkpointing and model.ckpt  # enabled after the 2nd halving
    assert not res.fell_back_to_cpu
    assert res.epochs_run == 2


def test_oom_below_min_batch_falls_back_to_cpu(tmp_path) -> None:
    # batch 4 -> OOM -> 2 -> OOM -> 1 would be < 2 -> CPU profile settings (batch 1 fits)
    model = OOMAboveBatch(limit=1)
    res = train_amp(model, _data(32), _data(16), None, _cfg(tmp_path, batch_size=4, epochs=1),
                    accuracy, device=CPU, cpu_overrides={"batch_size": 1, "accum_steps": 1})
    assert res.oom_events == 2
    assert res.fell_back_to_cpu
    assert res.device == "cpu"
    assert (res.final_batch_size, res.final_accum_steps) == (1, 1)
    assert res.epochs_run == 1


def test_loop_config_from_dicts() -> None:
    cfg = LoopConfig.from_dicts("roberta", {"batch_size": 16, "grad_accum": 2, "lr_grid": [1e-5, 2e-5],
                                            "epochs": 6, "patience": 2},
                                {"dataloader_num_workers": 0})
    assert (cfg.batch_size, cfg.accum_steps, cfg.lr, cfg.epochs, cfg.patience) == (16, 2, 1e-5, 6, 2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_two_step_cuda_training_bf16(tmp_path) -> None:
    hw_cfg = {"device": "cuda", "precision": "bf16", "profile": "gpu"}
    model = TinyClassifier()
    res = train_amp(model, _data(64), _data(16), None, _cfg(tmp_path, batch_size=8, max_steps=2),
                    accuracy, hw_cfg=hw_cfg)
    assert res.device == "cuda"
    assert res.epochs_run == 1
    assert next(model.parameters()).device.type == "cuda"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_forced_oom_on_cuda(tmp_path) -> None:
    hw_cfg = {"device": "cuda", "precision": "bf16", "profile": "gpu"}
    res = train_amp(OOMAboveBatch(limit=8), _data(), _data(16), None,
                    _cfg(tmp_path, batch_size=16, epochs=1), accuracy, hw_cfg=hw_cfg)
    assert res.oom_events == 1 and res.final_batch_size == 8 and res.final_accum_steps == 2
    assert res.device == "cuda"


class RealOOM(TinyClassifier):
    """Asks CUDA for 100 GiB when a training batch is larger than ``limit`` (a real OOM)."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit

    def forward(self, x, y=None):
        if self.training and x.size(0) > self.limit:
            torch.empty(100 * 1024**3, dtype=torch.uint8, device=x.device)
        return super().forward(x, y)


@pytest.mark.gpu
@pytest.mark.slow  # the CUDA allocator takes ~25 s to give up on each 100 GiB request
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_real_cuda_oom_recovers(tmp_path) -> None:
    hw_cfg = {"device": "cuda", "precision": "bf16", "profile": "gpu"}
    res = train_amp(RealOOM(limit=4), _data(), _data(16), None,
                    _cfg(tmp_path, batch_size=16, epochs=1), accuracy, hw_cfg=hw_cfg)
    assert res.oom_events == 2
    assert (res.final_batch_size, res.final_accum_steps) == (4, 4)
    assert res.device == "cuda" and res.epochs_run == 1
