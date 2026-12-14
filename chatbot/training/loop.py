"""Custom PyTorch training loop with mixed precision and OOM recovery.

Course topic: NLP with Deep Learning — training neural networks (optimizers,
learning-rate schedules, gradient clipping against exploding gradients, early
stopping). Spec §18.3. Used for the BiGRU, the BiLSTM slot tagger and the
joint intent + slot model.

Recipe: AdamW (no weight decay on biases and normalisation weights), linear
warm-up then linear decay, ``torch.autocast`` (bf16, or fp16 + GradScaler),
gradient accumulation, ``clip_grad_norm_``, evaluation every epoch, best
checkpoint kept, early stopping with patience.

OOM recovery: every epoch starts from a CPU snapshot of the model, optimizer
and scheduler. On a CUDA out-of-memory error the snapshot is restored, the
batch size is halved and the accumulation steps doubled (the effective batch
stays the same) and the epoch is repeated. From the 2nd halving gradient
checkpointing is turned on as well. If the batch size would drop below 2 the
model is trained on the CPU instead (``cpu_overrides`` = CPU-profile settings).
"""

from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from chatbot import hw
from chatbot.utils.io import ensure_dir, write_json

logger = logging.getLogger(__name__)

MetricFn = Callable[[nn.Module, DataLoader, torch.device], float | Mapping[str, float]]
LossFn = Callable[[nn.Module, Any], torch.Tensor]

MIN_BATCH_SIZE = 2


@dataclass
class LoopConfig:
    """Hyper-parameters of one :func:`train_amp` run (read from config.json)."""

    name: str
    batch_size: int = 32
    accum_steps: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.0
    epochs: int = 10
    patience: int = 3
    clip_grad_norm: float = 1.0
    gradient_checkpointing: bool = False
    num_workers: int = 0
    seed: int = 42
    output_dir: str | None = None
    save_best: bool = True
    max_steps: int | None = None
    metric_key: str = "metric"
    max_oom_retries: int = 6

    @classmethod
    def from_dicts(
        cls,
        name: str,
        model_cfg: Mapping[str, Any],
        hw_cfg: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> "LoopConfig":
        """Build from a model block (e.g. ``gpu.bigru``) and the ``hardware`` block.

        Accepts both ``grad_accum`` and ``accum_steps``, and ``lr`` or the first
        value of ``lr_grid``.
        """
        hw_cfg = hw_cfg or {}
        lr = model_cfg.get("lr", (model_cfg.get("lr_grid") or [cls.lr])[0])
        values: dict[str, Any] = {
            "name": name,
            "batch_size": int(model_cfg.get("batch_size", cls.batch_size)),
            "accum_steps": int(model_cfg.get("grad_accum", model_cfg.get("accum_steps", 1))),
            "lr": float(lr),
            "weight_decay": float(model_cfg.get("weight_decay", cls.weight_decay)),
            "warmup_ratio": float(model_cfg.get("warmup_ratio", cls.warmup_ratio)),
            "epochs": int(model_cfg.get("epochs", cls.epochs)),
            "patience": int(model_cfg.get("patience", cls.patience)),
            "clip_grad_norm": float(model_cfg.get("clip_grad_norm", cls.clip_grad_norm)),
            "gradient_checkpointing": bool(model_cfg.get("gradient_checkpointing", False)),
            "num_workers": int(hw_cfg.get("dataloader_num_workers", 0)),
        }
        values.update(overrides)
        return cls(**values)


@dataclass
class TrainResult:
    """Outcome of :func:`train_amp` (one row of ``reports/gpu_training.csv``)."""

    name: str
    best_metric: float
    best_epoch: int
    epochs_run: int
    train_time_sec: float
    peak_vram_gb: float
    device: str
    final_batch_size: int
    final_accum_steps: int
    oom_events: int = 0
    fell_back_to_cpu: bool = False
    gradient_checkpointing: bool = False
    checkpoint_path: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- helpers ------------------------------------------------------------------

def move_to_device(batch: Any, device: torch.device) -> Any:
    """Recursively move tensors in dicts / lists / tuples to ``device``."""
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, Mapping):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        moved = [move_to_device(v, device) for v in batch]
        return type(batch)(moved) if isinstance(batch, list) else tuple(moved)
    return batch


def default_loss_fn(model: nn.Module, batch: Any) -> torch.Tensor:
    """Call the model and pull out its loss.

    Dict batches are passed as keyword arguments, tuples / lists as positional
    arguments. The model may return the loss tensor itself, a dict with a
    ``"loss"`` key or an object with a ``.loss`` attribute (Hugging Face).
    """
    out = model(**batch) if isinstance(batch, Mapping) else model(*batch)
    if torch.is_tensor(out):
        return out
    if isinstance(out, Mapping) and "loss" in out:
        return out["loss"]
    loss = getattr(out, "loss", None)
    if loss is None:
        raise ValueError("Model output has no loss; pass loss_fn to train_amp")
    return loss


def _no_decay(name: str, param: nn.Parameter) -> bool:
    """Biases and normalisation weights (1-D parameters) get no weight decay."""
    return param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower()


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with two parameter groups: with and without weight decay."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if _no_decay(name, param) else decay).append(param)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr)


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float) -> Any:
    """Linear warm-up for ``warmup_ratio`` of the steps, then linear decay to 0."""
    warmup = int(round(total_steps * warmup_ratio))
    try:
        from transformers import get_linear_schedule_with_warmup
    except ImportError:  # pragma: no cover - transformers is a hard dependency
        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / max(1, warmup)
            return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return get_linear_schedule_with_warmup(optimizer, warmup, max(1, total_steps))


def _cpu_clone(obj: Any) -> Any:
    """Deep copy with every tensor moved to the CPU (for snapshots)."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone(v) for v in obj)
    return copy.deepcopy(obj)


def _metric_value(raw: float | Mapping[str, float], key: str) -> tuple[float, dict[str, float]]:
    if isinstance(raw, Mapping):
        if key not in raw:
            raise KeyError(f"metric_fn returned {sorted(raw)}; expected key {key!r}")
        return float(raw[key]), {k: float(v) for k, v in raw.items()}
    return float(raw), {key: float(raw)}


def _is_better(value: float, best: float | None, greater_is_better: bool) -> bool:
    if best is None or math.isnan(best):
        return not math.isnan(value)
    return value > best if greater_is_better else value < best


# --- main entry point -----------------------------------------------------------

class _Trainer:
    """State machine behind :func:`train_amp` (kept private)."""

    def __init__(
        self,
        model: nn.Module,
        train_ds: Dataset,
        val_ds: Dataset,
        collate_fn: Callable[[list[Any]], Any] | None,
        cfg: LoopConfig,
        metric_fn: MetricFn,
        greater_is_better: bool,
        loss_fn: LossFn | None,
        hw_cfg: dict[str, Any] | None,
        device: torch.device | None,
        cpu_overrides: Mapping[str, Any] | None,
    ) -> None:
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.collate_fn = collate_fn
        self.cfg = cfg
        self.metric_fn = metric_fn
        self.greater_is_better = greater_is_better
        self.loss_fn = loss_fn or default_loss_fn
        self.cpu_overrides = dict(cpu_overrides or {})
        self.device = device if device is not None else hw.get_device(hw_cfg)
        self.amp_dtype = hw.get_amp_dtype(hw_cfg, self.device)
        self.batch_size = cfg.batch_size
        self.accum_steps = max(1, cfg.accum_steps)
        self.oom_events = 0
        self.halvings = 0
        self.fell_back_to_cpu = False
        self.grad_ckpt = False
        self.global_step = 0
        self.output_dir = Path(cfg.output_dir) if cfg.output_dir else _default_output_dir(cfg.name)

    # -- setup ---------------------------------------------------------------
    def _loader(self, ds: Dataset, shuffle: bool, batch_size: int) -> DataLoader:
        generator = torch.Generator().manual_seed(self.cfg.seed)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_fn,
            num_workers=self.cfg.num_workers,
            pin_memory=self.device.type == "cuda",
            generator=generator if shuffle else None,
        )

    def _steps_per_epoch(self) -> int:
        n_batches = math.ceil(len(self.train_ds) / self.batch_size)  # type: ignore[arg-type]
        return max(1, math.ceil(n_batches / self.accum_steps))

    def _build_optim(self) -> None:
        total = self._steps_per_epoch() * self.cfg.epochs
        if self.cfg.max_steps is not None:
            total = min(total, self.cfg.max_steps)
        self.optimizer = build_optimizer(self.model, self.cfg.lr, self.cfg.weight_decay)
        self.scheduler = build_scheduler(self.optimizer, total, self.cfg.warmup_ratio)
        use_scaler = hw.needs_grad_scaler(self.amp_dtype)
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    def _snapshot(self, epoch: int) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "model": _cpu_clone(self.model.state_dict()),
            "optimizer": _cpu_clone(self.optimizer.state_dict()),
            "scheduler": copy.deepcopy(self.scheduler.state_dict()),
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
        }

    def _restore(self, snap: dict[str, Any]) -> None:
        self.model.load_state_dict(snap["model"])
        self.model.to(self.device)
        self._build_optim()
        self.optimizer.load_state_dict(snap["optimizer"])
        self.scheduler.load_state_dict(snap["scheduler"])
        if self.scaler is not None and snap["scaler"] is not None:
            self.scaler.load_state_dict(snap["scaler"])
        self.global_step = snap["global_step"]

    # -- OOM handling --------------------------------------------------------
    def _handle_oom(self, message: str, epoch: int) -> None:
        """Shrink the batch (or move to the CPU) after an OOM error in ``epoch``."""
        self.oom_events += 1
        logger.warning("[%s] CUDA out of memory in epoch %d (batch=%d, accum=%d): %s",
                       self.cfg.name, epoch, self.batch_size, self.accum_steps, message)
        self.optimizer.zero_grad(set_to_none=True)
        hw.free_gpu()
        if self.oom_events > self.cfg.max_oom_retries:
            raise RuntimeError(f"[{self.cfg.name}] giving up after {self.oom_events} OOM errors")
        new_batch = self.batch_size // 2
        if new_batch < MIN_BATCH_SIZE:
            self._fallback_to_cpu()
            return
        self.batch_size = new_batch
        self.accum_steps *= 2
        self.halvings += 1
        logger.warning("[%s] OOM recovery: batch_size=%d, accum_steps=%d (effective batch kept)",
                       self.cfg.name, self.batch_size, self.accum_steps)
        if self.halvings >= 2 and not self.grad_ckpt:
            self.grad_ckpt = hw.enable_gradient_checkpointing(self.model)

    def _fallback_to_cpu(self) -> None:
        logger.error("[%s] batch size would drop below %d: training this model on the CPU instead",
                     self.cfg.name, MIN_BATCH_SIZE)
        self.fell_back_to_cpu = True
        self.device = torch.device("cpu")
        self.amp_dtype = None
        self.batch_size = int(self.cpu_overrides.get("batch_size", self.cfg.batch_size))
        self.accum_steps = int(self.cpu_overrides.get("accum_steps", self.cfg.accum_steps))
        self.model.to(self.device)
        hw.free_gpu()

    # -- epoch ---------------------------------------------------------------
    def _train_epoch(self, loader: DataLoader) -> tuple[float, bool]:
        """Run one epoch; returns (mean loss, reached max_steps)."""
        self.model.train()
        total_loss, n_batches = 0.0, 0
        self.optimizer.zero_grad(set_to_none=True)
        n_total = len(loader)
        for i, batch in enumerate(loader):
            batch = move_to_device(batch, self.device)
            with hw.autocast_ctx(self.device, self.amp_dtype):
                loss = self.loss_fn(self.model, batch)
            loss_value = float(loss.detach().float())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"[{self.cfg.name}] non-finite loss {loss_value}")
            scaled = loss.float() / self.accum_steps
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()
            total_loss += loss_value
            n_batches += 1
            if (i + 1) % self.accum_steps == 0 or (i + 1) == n_total:
                self._optimizer_step()
                if self.cfg.max_steps is not None and self.global_step >= self.cfg.max_steps:
                    return total_loss / max(1, n_batches), True
        return total_loss / max(1, n_batches), False

    def _optimizer_step(self) -> None:
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        if self.cfg.clip_grad_norm and self.cfg.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad_norm)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1

    def _evaluate(self) -> tuple[float, dict[str, float]]:
        loader = self._loader(self.val_ds, shuffle=False, batch_size=self.batch_size * 2)
        self.model.eval()
        with torch.inference_mode(), hw.autocast_ctx(self.device, self.amp_dtype):
            raw = self.metric_fn(self.model, loader, self.device)
        return _metric_value(raw, self.cfg.metric_key)

    def _save_best(self, state: dict[str, Any], record: dict[str, Any]) -> str | None:
        if not self.cfg.save_best:
            return None
        best_dir = ensure_dir(self.output_dir / "best")
        torch.save(state, best_dir / "model.pt")
        write_json(best_dir / "train_state.json", record)
        return str(best_dir)

    # -- run -----------------------------------------------------------------
    def run(self) -> TrainResult:
        cfg = self.cfg
        if self.cfg.gradient_checkpointing:
            self.grad_ckpt = hw.enable_gradient_checkpointing(self.model)
        self.model.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self._build_optim()
        logger.info("[%s] training on %s (amp=%s), %d train / %d val examples, batch=%d x accum=%d",
                    cfg.name, self.device, self.amp_dtype, len(self.train_ds), len(self.val_ds),  # type: ignore[arg-type]
                    self.batch_size, self.accum_steps)
        hw.vram_report(f"{cfg.name}:start", self.device)

        history: list[dict[str, Any]] = []
        best_metric: float | None = None
        best_epoch = 0
        best_state: dict[str, Any] | None = None
        checkpoint: str | None = None
        bad_epochs = 0
        epochs_run = 0
        start = time.perf_counter()
        peak = 0.0

        epoch = 1
        while epoch <= cfg.epochs:
            snap = self._snapshot(epoch)
            set_epoch = getattr(self.train_ds, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(epoch)
            t0 = time.perf_counter()
            oom_message: str | None = None
            try:
                loader = self._loader(self.train_ds, shuffle=True, batch_size=self.batch_size)
                train_loss, hit_max = self._train_epoch(loader)
                metric, metrics = self._evaluate()
            except Exception as exc:  # noqa: BLE001 - only OOM is recovered
                if not hw.is_oom_error(exc):
                    raise
                oom_message = (str(exc).splitlines() or ["CUDA out of memory"])[0]
            if oom_message is not None:
                # Handled outside the except block so the traceback (and the
                # activations its frames hold) is released before free_gpu().
                self._handle_oom(oom_message, epoch)
                self._restore(snap)
                continue
            epochs_run = epoch
            peak = max(peak, hw.peak_vram_gb() if self.device.type == "cuda" else 0.0)
            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_metric": metric,
                "val_metrics": metrics,
                "lr": self.scheduler.get_last_lr()[0],
                "epoch_time_sec": round(time.perf_counter() - t0, 3),
                "peak_vram_gb": peak,
                "batch_size": self.batch_size,
                "accum_steps": self.accum_steps,
                "device": self.device.type,
            }
            history.append(record)
            logger.info("[%s] epoch %d: train_loss=%.4f val=%.4f lr=%.2e time=%.1fs peak_vram=%.2fGB",
                        cfg.name, epoch, train_loss, metric, record["lr"], record["epoch_time_sec"], peak)
            if _is_better(metric, best_metric, self.greater_is_better):
                best_metric, best_epoch, bad_epochs = metric, epoch, 0
                best_state = _cpu_clone(self.model.state_dict())
                checkpoint = self._save_best(best_state, {"name": cfg.name, **record}) or checkpoint
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    logger.info("[%s] early stopping at epoch %d (best epoch %d)", cfg.name, epoch, best_epoch)
                    break
            if hit_max:
                logger.info("[%s] reached max_steps=%d", cfg.name, cfg.max_steps)
                break
            epoch += 1

        if best_state is not None:
            self.model.load_state_dict(best_state)
        hw.vram_report(f"{cfg.name}:end", self.device)
        return TrainResult(
            name=cfg.name,
            best_metric=float("nan") if best_metric is None else best_metric,
            best_epoch=best_epoch,
            epochs_run=epochs_run,
            train_time_sec=round(time.perf_counter() - start, 3),
            peak_vram_gb=peak,
            device=self.device.type,
            final_batch_size=self.batch_size,
            final_accum_steps=self.accum_steps,
            oom_events=self.oom_events,
            fell_back_to_cpu=self.fell_back_to_cpu,
            gradient_checkpointing=self.grad_ckpt,
            checkpoint_path=checkpoint,
            history=history,
        )


def _default_output_dir(name: str) -> Path:
    from chatbot.config import get_path

    try:
        return get_path("models") / name
    except Exception:  # pragma: no cover - config missing
        return Path("models") / name


def train_amp(
    model: nn.Module,
    train_ds: Dataset,
    val_ds: Dataset,
    collate_fn: Callable[[list[Any]], Any] | None,
    cfg: LoopConfig | Mapping[str, Any],
    metric_fn: MetricFn,
    greater_is_better: bool = True,
    *,
    loss_fn: LossFn | None = None,
    hw_cfg: dict[str, Any] | None = None,
    device: torch.device | None = None,
    cpu_overrides: Mapping[str, Any] | None = None,
) -> TrainResult:
    """Train ``model`` with AMP, accumulation, clipping, early stopping and OOM recovery.

    Args:
        model: any ``nn.Module``; by default ``model(**batch)`` must return the loss
            (see :func:`default_loss_fn`), otherwise pass ``loss_fn``.
        train_ds / val_ds: map-style datasets. A ``set_epoch(epoch)`` method on
            ``train_ds`` is called before each epoch (fresh augmentation).
        collate_fn: batches examples (padding etc.).
        cfg: a :class:`LoopConfig` or a dict of its fields (``name`` required).
        metric_fn: ``metric_fn(model, val_loader, device)`` -> float, or a dict
            containing ``cfg.metric_key``; run under ``inference_mode`` + autocast.
        greater_is_better: direction of the validation metric.
        loss_fn: ``loss_fn(model, batch)`` -> scalar loss tensor.
        hw_cfg: config (full or ``hardware`` block); defaults to config.json.
        device: force a device (tests); otherwise :func:`chatbot.hw.get_device`.
        cpu_overrides: ``batch_size`` / ``accum_steps`` used if training falls
            back to the CPU after repeated OOM errors.

    Returns:
        :class:`TrainResult`; the model ends with the best validation weights loaded.
    """
    loop_cfg = cfg if isinstance(cfg, LoopConfig) else LoopConfig(**dict(cfg))
    trainer = _Trainer(model, train_ds, val_ds, collate_fn, loop_cfg, metric_fn, greater_is_better,
                       loss_fn, hw_cfg, device, cpu_overrides)
    return trainer.run()
