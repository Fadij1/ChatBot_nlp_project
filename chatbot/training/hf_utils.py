"""Hugging Face ``Trainer`` helpers for the GPU profile.

Course topic: NLP with Deep Learning — fine-tuning pre-trained Transformers
(Hugging Face Trainer, class-weighted cross-entropy, label smoothing, early
stopping). Spec §18.3.

- :func:`make_training_args` builds ``TrainingArguments`` from a config block.
  It inspects the installed version, so it passes ``eval_strategy`` or the
  older ``evaluation_strategy`` (and ``activation_checkpointing`` or the older
  ``gradient_checkpointing``) and drops arguments the version does not know.
- :func:`compute_metrics_classification` / :func:`make_compute_metrics_tokens`
  compute accuracy + macro-F1 and entity-level F1.
- :class:`WeightedLossTrainer` uses class weights (sqrt inverse frequency) and
  label smoothing in its loss.
- :func:`train_with_oom_retry` halves the batch, doubles accumulation and
  turns on gradient checkpointing after a CUDA OOM (at most 2 retries).
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

from chatbot import hw
from chatbot.evaluation.metrics import entity_prf

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
DEFAULT_MAX_OOM_RETRIES = 2


@lru_cache(maxsize=4)
def _training_args_params(args_cls: Any = TrainingArguments) -> frozenset[str]:
    return frozenset(inspect.signature(args_cls.__init__).parameters)


def checkpointing_key() -> str:
    """``"activation_checkpointing"`` on transformers >= 5, ``"gradient_checkpointing"`` before."""
    params = _training_args_params()
    return "activation_checkpointing" if "activation_checkpointing" in params else "gradient_checkpointing"


def checkpointing_enabled(args: TrainingArguments) -> bool:
    """Whether gradient (activation) checkpointing is on in ``args``."""
    return bool(getattr(args, checkpointing_key(), False))


def eval_strategy_key() -> str:
    """``"eval_strategy"`` on recent transformers, ``"evaluation_strategy"`` on old ones."""
    params = _training_args_params()
    return "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"


def make_training_args(
    name: str,
    cfg_model: Mapping[str, Any],
    cfg_hw: Mapping[str, Any] | None = None,
    *,
    output_dir: str | Path | None = None,
    lr: float | None = None,
    seed: int = 42,
    metric_for_best_model: str = "macro_f1",
    greater_is_better: bool = True,
    classification: bool = True,
    args_cls: Any = TrainingArguments,
    **overrides: Any,
) -> TrainingArguments:
    """``TrainingArguments`` for ``models/<name>/runs`` from a ``gpu.*`` config block.

    Precision follows :func:`chatbot.hw.get_amp_dtype`: bf16 or fp16 on CUDA,
    fp32 on the CPU (and TF32 only on CUDA). ``lr`` defaults to ``cfg_model["lr"]``
    or the first value of ``lr_grid``. ``overrides`` win over everything else.
    Unknown keyword arguments for the installed version are dropped with a DEBUG log.
    ``args_cls`` may be a subclass such as ``Seq2SeqTrainingArguments`` (P-G4 generator).
    """
    from chatbot.config import get_path, load_config

    hw_cfg = dict(cfg_hw) if cfg_hw is not None else load_config()["hardware"]
    device = hw.get_device(hw_cfg)
    amp = hw.get_amp_dtype(hw_cfg, device)
    batch = int(cfg_model.get("batch_size", 16))
    if lr is None:
        lr = float(cfg_model.get("lr", (cfg_model.get("lr_grid") or [5e-5])[0]))
    out = Path(output_dir) if output_dir is not None else get_path("models") / name / "runs"

    kwargs: dict[str, Any] = {
        "output_dir": str(out),
        "bf16": amp == torch.bfloat16,
        "fp16": amp == torch.float16,
        "tf32": device.type == "cuda" and bool(hw_cfg.get("allow_tf32", True)),
        "use_cpu": device.type == "cpu",
        "per_device_train_batch_size": batch,
        "per_device_eval_batch_size": batch * 2,
        "gradient_accumulation_steps": int(cfg_model.get("grad_accum", 1)),
        "learning_rate": lr,
        "weight_decay": float(cfg_model.get("weight_decay", 0.01)),
        "warmup_ratio": float(cfg_model.get("warmup_ratio", 0.0)),
        "lr_scheduler_type": "linear",
        "num_train_epochs": float(cfg_model.get("epochs", 3)),
        eval_strategy_key(): "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": metric_for_best_model,
        "greater_is_better": greater_is_better,
        "save_total_limit": 2,
        "label_smoothing_factor": float(cfg_model.get("label_smoothing", 0.0)) if classification else 0.0,
        "dataloader_num_workers": int(hw_cfg.get("dataloader_num_workers", 0)),
        "dataloader_pin_memory": device.type == "cuda",
        "report_to": "none",
        "seed": seed,
        "logging_steps": 50,
        checkpointing_key(): bool(cfg_model.get("gradient_checkpointing", False)),
    }
    params = _training_args_params(args_cls)
    if "group_by_length" in params:
        kwargs["group_by_length"] = True
    elif "train_sampling_strategy" in params:
        kwargs["train_sampling_strategy"] = "group_by_length"
    kwargs.update(overrides)

    dropped = sorted(k for k in kwargs if k not in params)
    if dropped:
        logger.debug("TrainingArguments: dropping unsupported arguments %s", dropped)
    return args_cls(**{k: v for k, v in kwargs.items() if k in params})


def make_early_stopping(cfg_model: Mapping[str, Any]) -> EarlyStoppingCallback:
    """``EarlyStoppingCallback`` with ``patience`` from the config block."""
    return EarlyStoppingCallback(early_stopping_patience=int(cfg_model.get("patience", 2)))


# --- metrics ---------------------------------------------------------------------

def _unpack(eval_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    preds = getattr(eval_pred, "predictions", None)
    labels = getattr(eval_pred, "label_ids", None)
    if preds is None:
        preds, labels = eval_pred
    if isinstance(preds, tuple):
        preds = preds[0]
    return np.asarray(preds), np.asarray(labels)


def compute_metrics_classification(eval_pred: Any) -> dict[str, float]:
    """Accuracy and macro-F1 from ``(logits, labels)`` (Trainer ``compute_metrics``)."""
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = _unpack(eval_pred)
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def compute_metrics_tokens(eval_pred: Any, id2label: Mapping[int, str]) -> dict[str, float]:
    """Entity-level P/R/F1 + token accuracy; positions labelled -100 are skipped."""
    logits, labels = _unpack(eval_pred)
    preds = logits.argmax(axis=-1)
    gold_seqs: list[list[str]] = []
    pred_seqs: list[list[str]] = []
    correct = total = 0
    for p_row, l_row in zip(preds, labels):
        keep = l_row != IGNORE_INDEX
        gold = [id2label[int(i)] for i in l_row[keep]]
        pred = [id2label[int(i)] for i in p_row[keep]]
        gold_seqs.append(gold)
        pred_seqs.append(pred)
        correct += sum(g == p for g, p in zip(gold, pred))
        total += len(gold)
    overall, _ = entity_prf(gold_seqs, pred_seqs)
    return {
        "entity_precision": overall.precision,
        "entity_recall": overall.recall,
        "entity_f1": overall.f1,
        "token_accuracy": correct / total if total else 0.0,
    }


def make_compute_metrics_tokens(id2label: Mapping[int, str]) -> Callable[[Any], dict[str, float]]:
    """Bind ``id2label`` so the function can be passed as Trainer ``compute_metrics``."""
    return lambda eval_pred: compute_metrics_tokens(eval_pred, id2label)


# --- weighted loss -----------------------------------------------------------------

def class_weights_sqrt_inv(labels: Sequence[int] | np.ndarray, num_classes: int) -> torch.Tensor:
    """Class weights ``1 / sqrt(freq)`` normalised to mean 1 (missing classes get the max)."""
    arr = np.asarray(labels, dtype=np.int64)
    arr = arr[arr != IGNORE_INDEX]
    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    weights = np.zeros(num_classes)
    seen = counts > 0
    weights[seen] = 1.0 / np.sqrt(counts[seen])
    if seen.any():
        weights[~seen] = weights[seen].max()
        weights /= weights[seen].mean()
    else:
        weights[:] = 1.0
    return torch.tensor(weights, dtype=torch.float32)


class WeightedLossTrainer(Trainer):
    """Trainer whose loss is class-weighted cross-entropy with label smoothing.

    Works for sequence classification (logits ``[B, C]``) and token
    classification (logits ``[B, T, C]``, labels -100 ignored). Label smoothing
    comes from ``args.label_smoothing_factor``.
    """

    # The loss is a per-batch mean, so the Trainer must divide it by the
    # accumulation steps itself (both attribute names, old and new transformers).
    loss_is_scaled_for_ga = False

    def __init__(self, *args: Any, class_weights: torch.Tensor | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.model_accepts_loss_kwargs = False

    def compute_loss(  # type: ignore[override]
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs["logits"] if isinstance(outputs, Mapping) else outputs.logits
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            weight=weight,
            ignore_index=IGNORE_INDEX,
            label_smoothing=float(self.args.label_smoothing_factor or 0.0),
        )
        return (loss, outputs) if return_outputs else loss


# --- best checkpoint ---------------------------------------------------------------------

def reload_best_model(trainer: Trainer, model_cls: Any, **kwargs: Any) -> Any:
    """The best checkpoint of a finished run, loaded with ``model_cls.from_pretrained``.

    ``load_best_model_at_end`` restores the best weights with a plain
    ``load_state_dict``. With transformers 5, ``save_pretrained`` writes the
    original checkpoint names of some models (BERT-base-cased:
    ``LayerNorm.gamma`` / ``beta``), which that reload does not map back, so
    the LayerNorm weights would silently keep their LAST-epoch values.
    ``from_pretrained`` applies the name mapping. Returns ``trainer.model``
    when no best checkpoint is recorded (e.g. no evaluation ran).
    """
    ckpt = getattr(trainer.state, "best_model_checkpoint", None)
    if not ckpt or not Path(ckpt).exists():
        return trainer.model
    device = next(trainer.model.parameters()).device
    model = model_cls.from_pretrained(ckpt, **kwargs).to(device)
    logger.info("Reloaded the best checkpoint %s", ckpt)
    return model.eval()


# --- OOM retry -----------------------------------------------------------------------

def train_with_oom_retry(
    build_trainer: Callable[[TrainingArguments], Trainer],
    args: TrainingArguments,
    max_retries: int = DEFAULT_MAX_OOM_RETRIES,
    **train_kwargs: Any,
) -> tuple[Trainer, Any]:
    """Run ``build_trainer(args).train()``, shrinking the batch after a CUDA OOM.

    On OOM: free VRAM, halve ``per_device_train_batch_size``, double
    ``gradient_accumulation_steps`` (same effective batch), enable gradient
    checkpointing, rebuild the trainer and retry, at most ``max_retries`` times.
    ``build_trainer`` should create a fresh model each call (it is called again
    after an OOM, when the old model may hold partial updates).

    Returns:
        ``(trainer, train_output)`` of the successful attempt.
    """
    attempt = 0
    while True:
        trainer = build_trainer(args)
        oom_message: str | None = None
        try:
            return trainer, trainer.train(**train_kwargs)
        except Exception as exc:  # noqa: BLE001 - only OOM is retried
            if not hw.is_oom_error(exc):
                raise
            oom_message = (str(exc).splitlines() or ["CUDA out of memory"])[0]
        del trainer
        hw.free_gpu()
        attempt += 1
        if attempt > max_retries:
            raise RuntimeError(f"Trainer still out of memory after {max_retries} retries: {oom_message}")
        new_batch = max(1, args.per_device_train_batch_size // 2)
        new_accum = args.gradient_accumulation_steps * 2
        logger.warning("Trainer OOM (%s); retry %d/%d with batch=%d, accum=%d, gradient checkpointing on",
                       oom_message, attempt, max_retries, new_batch, new_accum)
        args = dataclasses.replace(
            args,
            per_device_train_batch_size=new_batch,
            gradient_accumulation_steps=new_accum,
            **{checkpointing_key(): True},
        )
