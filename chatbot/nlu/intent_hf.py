"""Fine-tuned transformer intent classifiers for the GPU profile: RoBERTa-base and DeBERTa-v3-base.

Course topic: Transformers / Hugging Face — fine-tuning a pre-trained encoder
(token + positional embeddings -> stacked multi-head self-attention
softmax(QK^T / sqrt(d_k)) V -> first-token representation -> Linear) for
sequence classification; sub-word tokenization (byte-level BPE for RoBERTa,
SentencePiece for DeBERTa-v3) with new special tokens; class-weighted
cross-entropy with label smoothing; temperature scaling (calibration).

Spec §18.5:

* ``roberta`` (G-M1, default) and ``deberta`` (G-M2, ``--max-quality`` or
  ``gpu.intent_deberta.enabled``; bf16 only) share :class:`HFIntentModel`;
  their hyper-parameters come from ``gpu.intent_<name>``.
* Input text = the cleaned original message (casing and stop words kept) with
  the entity masks ``__ORDER__`` ... turned into the new special tokens
  ``[ORDER] [EMAIL] [PHONE] [INVOICE] [SERIAL] [URL]``
  (``tokenizer.add_special_tokens`` + ``model.resize_token_embeddings``).
* ``max_len`` = 99th percentile of the train token lengths, rounded up to a
  multiple of 8 and capped at 128 (:func:`percentile_max_len`).
* Training: :class:`chatbot.training.hf_utils.WeightedLossTrainer`
  (1/sqrt(freq) class weights + label smoothing), early stopping on val
  macro-F1, OOM retry, typo/casing augmentation of ~30% of the TRAIN rows,
  re-drawn every epoch (:class:`chatbot.training.augment.AugmentedTextDataset`).
* Calibration: one temperature ``T`` fitted on the VAL logits
  (:func:`chatbot.training.calibration.fit_temperature`);
  ``predict_proba = softmax(logits / T)``.

One :meth:`HFIntentModel.fit` call is one run (one seed, one learning rate);
the LR search and the 3 seeds are driven by
:func:`chatbot.nlu.intent_gpu.train_intent_multiseed`.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np
import torch

from chatbot import hw
from chatbot.nlu.intent_base import IntentData, IntentModel, intent_models_dir
from chatbot.training.calibration import (
    CALIBRATION_FILE,
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    load_temperature,
    save_calibration,
)
from chatbot.utils.io import read_json, write_json

logger = logging.getLogger(__name__)

HF_DIR = "hf"
SETTINGS_FILE = "hf_intent.json"
MASK_NAMES: tuple[str, ...] = ("ORDER", "EMAIL", "PHONE", "INVOICE", "SERIAL", "URL")
SPECIAL_TOKENS: list[str] = [f"[{n}]" for n in MASK_NAMES]
_MASK_RE = re.compile(r"__(" + "|".join(MASK_NAMES) + r")__")
MAX_LEN_CAP = 128


def transformer_text(pre: Any) -> str:
    """Cleaned original text with ``__ORDER__``-style masks turned into ``[ORDER]`` special tokens.

    ``pre`` is a ``PreprocessedText`` (its ``masked`` field) or a raw string,
    which is cleaned and masked here with the same regexes.
    """
    if isinstance(pre, str):
        from chatbot.preprocessing.regex_cleaner import clean, mask_entities

        text = mask_entities(clean(pre))[0]
    else:
        text = getattr(pre, "masked", None) or getattr(pre, "raw", "")
    return _MASK_RE.sub(lambda m: f"[{m.group(1)}]", text)


def add_mask_tokens(tokenizer: Any) -> int:
    """Register the mask special tokens; returns how many were new.

    ``lstrip=True`` lets the token absorb the space before it, so RoBERTa does
    not emit a lone ``Ġ`` piece in front of ``[ORDER]``.
    """
    from transformers import AddedToken

    tokens = [AddedToken(t, lstrip=True, rstrip=False, normalized=False, special=True) for t in SPECIAL_TOKENS]
    return int(tokenizer.add_special_tokens({"additional_special_tokens": tokens}))


def percentile_max_len(lengths: Sequence[int], pct: float = 99.0, multiple: int = 8, cap: int = MAX_LEN_CAP) -> int:
    """``pct``-th percentile of the token lengths, rounded up to ``multiple``, capped at ``cap``."""
    if not lengths:
        return multiple
    p = float(np.percentile(np.asarray(lengths, dtype=np.float64), pct))
    return int(min(cap, max(multiple, multiple * math.ceil(p / multiple))))


def from_pretrained(cls: Any, name: str | Path, **kwargs: Any) -> Any:
    """``cls.from_pretrained`` from the local HF cache first, the Hub only if it is not cached."""
    try:
        return cls.from_pretrained(name, local_files_only=True, **kwargs)
    except Exception:  # noqa: BLE001 - not cached: try the Hub
        return cls.from_pretrained(name, **kwargs)


def sorted_batches(texts: Sequence[Any], batch_size: int, key: Any = len) -> list[np.ndarray]:
    """Index batches over ``texts`` sorted by length (less padding at inference)."""
    order = np.argsort([key(t) for t in texts], kind="stable")
    return [order[s:s + batch_size] for s in range(0, len(order), batch_size)]


class _SetEpochCallback:
    """Trainer callback: draw a fresh augmentation sample at the start of every epoch."""

    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def build(self) -> Any:
        from transformers import TrainerCallback

        dataset = self.dataset

        class SetEpoch(TrainerCallback):
            def on_epoch_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
                dataset.set_epoch(int(state.epoch or 0) + 1)

        return SetEpoch()


class HFIntentModel(IntentModel):
    """``roberta`` / ``deberta``: a fine-tuned ``AutoModelForSequenceClassification`` + temperature."""

    family: ClassVar[str] = "transformer"

    def __init__(self, name: str | None = "roberta", cfg: dict[str, Any] | None = None) -> None:
        super().__init__(name, cfg)
        self.hp: dict[str, Any] = {"model": "FacebookAI/roberta-base", "batch_size": 32, "grad_accum": 1,
                                   "lr_grid": [2e-5], "epochs": 6, "patience": 2, "warmup_ratio": 0.06,
                                   "weight_decay": 0.01, "label_smoothing": 0.1, "augment_prob": 0.3,
                                   "augment_p_word": 0.1, "gradient_checkpointing": False,
                                   "max_len_percentile": 99, "predict_batch_size": 256}
        self.hp.update(self.cfg.get("gpu", {}).get(f"intent_{self.name}", {}))
        self.tokenizer: Any = None
        self.net: Any = None
        self.max_len: int = int(self.hp.get("max_len", 64))
        self.temperature: float = 1.0
        self._device: torch.device | None = None

    # --- device / precision ---------------------------------------------------------
    @property
    def device(self) -> torch.device:
        if self._device is None:
            self._device = hw.get_device(self.cfg)
        return self._device

    def hardware_cfg(self) -> dict[str, Any]:
        """The ``hardware`` block with this model's ``precision`` override (DeBERTa: bf16 only)."""
        hw_cfg = dict(self.cfg.get("hardware", {}))
        if self.hp.get("precision"):
            hw_cfg["precision"] = self.hp["precision"]
        return hw_cfg

    def _check_precision(self) -> None:
        if self.hp.get("precision") == "bf16" and self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"{self.name} needs bf16 (fp16 is unstable for it) and this GPU has no bf16 support")

    def _amp(self) -> torch.dtype | None:
        return hw.get_amp_dtype(self.hardware_cfg(), self.device)

    # --- training -------------------------------------------------------------------
    def _encode(self, text: str, label: int | None = None) -> dict[str, Any]:
        enc = self.tokenizer(text, truncation=True, max_length=self.max_len)
        item = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
        if label is not None:
            item["labels"] = int(label)
        return item

    def fit(self, train: IntentData, val: IntentData, lr: float | None = None,
            output_dir: str | Path | None = None) -> "HFIntentModel":
        """One fine-tuning run (seed = ``cfg["seed"]``, learning rate ``lr`` or the first of ``lr_grid``)."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

        from chatbot.training.augment import AugmentedTextDataset
        from chatbot.training.hf_utils import (
            WeightedLossTrainer,
            class_weights_sqrt_inv,
            compute_metrics_classification,
            make_early_stopping,
            make_training_args,
            train_with_oom_retry,
        )

        self._check_precision()
        seed = int(self.cfg.get("seed", 42))
        lr = float(lr if lr is not None else (self.hp.get("lr_grid") or [self.hp.get("lr", 2e-5)])[0])
        t0 = time.perf_counter()
        self.labels = sorted(set(train.labels))
        index = {lab: i for i, lab in enumerate(self.labels)}
        self.tokenizer = from_pretrained(AutoTokenizer, self.hp["model"])
        n_new = add_mask_tokens(self.tokenizer)

        train_texts = [transformer_text(p) for p in train.pre]
        lengths = [len(ids) for ids in self.tokenizer(train_texts, truncation=False)["input_ids"]]
        self.max_len = percentile_max_len(lengths, float(self.hp.get("max_len_percentile", 99)))
        logger.info("[%s] %d new special tokens; max_len = p99 of train token lengths -> %d", self.name, n_new, self.max_len)

        y_train = [index[y] for y in train.labels]
        train_ds = AugmentedTextDataset(train_texts, y_train, self._encode, split="train",
                                        augment_prob=float(self.hp.get("augment_prob", 0.3)),
                                        p_word=float(self.hp.get("augment_p_word", 0.1)), seed=seed)
        val_ds = [self._encode(transformer_text(p), index.get(y, 0)) for p, y in zip(val.pre, val.labels)]
        class_weights = class_weights_sqrt_inv(y_train, len(self.labels))
        collator = DataCollatorWithPadding(self.tokenizer)

        out_dir = Path(output_dir) if output_dir else intent_models_dir(self.cfg) / self.name
        trainer_dir = out_dir / "trainer"
        args = make_training_args(self.name, self.hp, self.hardware_cfg(), output_dir=trainer_dir, lr=lr, seed=seed,
                                  metric_for_best_model="macro_f1", save_only_model=True)

        def build(run_args: Any) -> Any:
            torch.manual_seed(seed)
            model = from_pretrained(AutoModelForSequenceClassification, self.hp["model"], num_labels=len(self.labels),
                                    id2label=dict(enumerate(self.labels)), label2id=index)
            model.resize_token_embeddings(len(self.tokenizer))
            return WeightedLossTrainer(model=model, args=run_args, train_dataset=train_ds, eval_dataset=val_ds,
                                       data_collator=collator, compute_metrics=compute_metrics_classification,
                                       callbacks=[make_early_stopping(self.hp), _SetEpochCallback(train_ds).build()],
                                       class_weights=class_weights)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        trainer, _ = train_with_oom_retry(build, args)
        peak = hw.peak_vram_gb() if self.device.type == "cuda" else 0.0
        self.net = trainer.model.eval()
        history = [h for h in trainer.state.log_history if "eval_macro_f1" in h]
        best = max(history, key=lambda h: h["eval_macro_f1"]) if history else {}
        final_args = trainer.args
        del trainer
        shutil.rmtree(trainer_dir, ignore_errors=True)   # epoch checkpoints; the best weights are in self.net
        self._device = next(self.net.parameters()).device

        val_logits = self.logits(val.pre)
        val_idx = np.array([index.get(y, -1) for y in val.labels])
        self.temperature = fit_temperature(val_logits[val_idx >= 0], val_idx[val_idx >= 0])
        ece_before = expected_calibration_error(apply_temperature(val_logits, 1.0), val_idx)
        ece_after = expected_calibration_error(apply_temperature(val_logits, self.temperature), val_idx)
        self.train_info = {
            "val_macro_f1": round(float(best.get("eval_macro_f1", float("nan"))), 5),
            "best_epoch": int(round(best.get("epoch", 0))), "epochs_run": int(round(max((h["epoch"] for h in history), default=0))),
            "lr": lr, "seed": seed, "max_len": self.max_len, "temperature": round(self.temperature, 4),
            "val_ece_before": round(ece_before, 5), "val_ece_after": round(ece_after, 5),
            "device": self._device.type, "precision": "bf16" if final_args.bf16 else "fp16" if final_args.fp16 else "fp32",
            "final_batch_size": final_args.per_device_train_batch_size,
            "final_grad_accum": final_args.gradient_accumulation_steps,
            "peak_vram_gb": round(peak, 3), "train_rows": len(train), "base_model": self.hp["model"],
            "history": [{"epoch": round(h["epoch"], 2), "val_macro_f1": round(h["eval_macro_f1"], 5),
                         "val_loss": round(h.get("eval_loss", float("nan")), 5)} for h in history],
            "fit_seconds": round(time.perf_counter() - t0, 1),
        }
        logger.info("[%s] lr=%g seed=%d: val macro-F1 %.4f (epoch %s of %s), T=%.3f, val ECE %.4f -> %.4f",
                    self.name, lr, seed, self.train_info["val_macro_f1"], self.train_info["best_epoch"],
                    self.train_info["epochs_run"], self.temperature, ece_before, ece_after)
        return self

    # --- inference ------------------------------------------------------------------
    @torch.inference_mode()
    def logits(self, pre: Sequence[Any], batch_size: int | None = None) -> np.ndarray:
        """Raw (uncalibrated) logits, shape [n, len(labels)]."""
        if self.net is None:
            raise RuntimeError(f"{self.name} is not fitted")
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        batch_size = int(batch_size or self.hp.get("predict_batch_size", 256))
        self.net.to(self.device).eval()
        texts = [transformer_text(p) for p in pre]
        out = np.zeros((len(texts), len(self.labels)), dtype=np.float32)
        amp = self._amp()
        for idx in sorted_batches(texts, batch_size):
            enc = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=self.max_len,
                                 return_tensors="pt").to(self.device)
            with hw.autocast_ctx(self.device, amp):
                out[idx] = self.net(**enc).logits.float().cpu().numpy()
        return out

    def predict_proba(self, pre: Sequence[Any]) -> np.ndarray:
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)))
        return apply_temperature(self.logits(pre), self.temperature)

    # --- persistence ----------------------------------------------------------------
    def _save(self, directory: Path) -> None:
        self.net.save_pretrained(directory / HF_DIR)
        self.tokenizer.save_pretrained(directory / HF_DIR)
        write_json(directory / SETTINGS_FILE, {"max_len": self.max_len, "hyper_parameters": self.hp})
        save_calibration(directory, self.temperature, val_ece_before=self.train_info.get("val_ece_before"),
                         val_ece_after=self.train_info.get("val_ece_after"))

    def _load(self, directory: Path) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        settings = read_json(directory / SETTINGS_FILE)
        self.max_len = int(settings["max_len"])
        self.hp = {**self.hp, **settings.get("hyper_parameters", {})}
        self.tokenizer = AutoTokenizer.from_pretrained(directory / HF_DIR)
        self.net = AutoModelForSequenceClassification.from_pretrained(directory / HF_DIR).to(self.device).eval()
        self.temperature = load_temperature(directory) if (directory / CALIBRATION_FILE).exists() else 1.0
