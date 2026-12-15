"""BERT-base-cased token-classification slot tagger, and the joint model's slot head as a tagger (GPU profile).

Course topic: Transformers / NLP with Deep Learning — fine-tuning a pre-trained
encoder (WordPiece sub-words, multi-head self-attention) for sequence labelling:
one softmax over the BIO tags on every token. The RNN lecture fills slots word
by word with a recurrent tagger; here every word's tag comes from contextual
Transformer representations of the whole message. Spec §18.6 (and §7.6, GPU
profile).

* :class:`BertSlotTagger` (``bert``; alias ``transformer``) —
  ``AutoModelForTokenClassification(google-bert/bert-base-cased)``. CASED on
  purpose: names, cities and products depend on casing. Input = the word tokens
  of ``slots_*.jsonl`` (no entity masking: the tagger must see the real values)
  -> ``tokenizer(words, is_split_into_words=True, truncation=True, max_length=96)``;
  labels aligned with ``word_ids()`` (first sub-word of a word carries its tag,
  other sub-words and special tokens -100;
  :func:`chatbot.nlu.slot_base.align_word_labels`). Every epoch the TRAIN rows
  get new slot values from ``slot_values.json`` and typo noise on ``O`` tokens
  (dynamic re-filling, :class:`chatbot.training.augment.SlotRefillDataset`), so
  the model learns slot CONTEXTS instead of memorised values. HF ``Trainer``
  (:class:`chatbot.training.hf_utils.WeightedLossTrainer`, plain CE on tokens),
  early stopping on val entity-F1.
  Inference: first sub-word prediction -> word tag -> BIO repair -> spans ->
  character offsets from the tokenizer's ``offset_mapping`` ->
  ``Entity(confidence = mean softmax prob of the span's first sub-words)``.
* :class:`JointSlotTagger` (``joint``) — the slot head of the joint intent +
  slot model (``models/intent/joint/``, trained by ``train_all.py --only joint``)
  behind the same :class:`~chatbot.nlu.slot_base.SlotTagger` interface.
* :func:`train_bert_multiseed` — LR search on seed 42 (``gpu.slots_bert.lr_grid``),
  then the other seeds; test entity-F1 reported as mean ± std; the best-VAL
  run is kept in ``models/slots/bert/`` (spec §18.3, §14 step 12).
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np
import torch

from chatbot import hw
from chatbot.nlu.regex_entities import Entity
from chatbot.nlu.slot_base import (
    META_FILE,
    SlotTagger,
    align_word_labels,
    first_subword_predictions,
    slot_models_dir,
    subword_char_spans,
)
from chatbot.nlu.slot_data import bio_spans, tokenize_with_spans
from chatbot.utils.io import ensure_dir, read_json, write_json

logger = logging.getLogger(__name__)

HF_DIR = "hf"
SETTINGS_FILE = "bert_slots.json"
DEFAULT_HP: dict[str, Any] = {
    "model": "google-bert/bert-base-cased", "max_len": 96, "batch_size": 32, "grad_accum": 1,
    "lr_grid": [2e-5, 3e-5, 5e-5], "epochs": 8, "patience": 2, "warmup_ratio": 0.1, "weight_decay": 0.01,
    "dynamic_refill": True, "augment_p_word": 0.1, "predict_batch_size": 256, "gradient_checkpointing": False,
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def spans_to_entities(text: str, word_spans: Sequence[tuple[int, int]], word_ids: Sequence[int | None],
                      offsets: Sequence[Sequence[int]], tags: Sequence[str], probs: Sequence[float],
                      source: str) -> list[Entity]:
    """BIO word tags -> :class:`Entity` list; character offsets come from ``offset_mapping``.

    ``confidence`` = mean probability of the span's words (each word's
    probability is that of its first sub-word).
    """
    char_spans = subword_char_spans(word_ids, offsets, word_spans)
    out: list[Entity] = []
    for slot, i, j in bio_spans(list(range(len(tags))), list(tags)):   # type: ignore[arg-type]
        start, end = char_spans[i][0], char_spans[j - 1][1]
        value = text[start:end]
        conf = float(np.mean(probs[i:j])) if j > i else 0.0
        out.append(Entity(slot, value, value, start, end, source, round(conf, 4)))
    return out


class BertSlotTagger(SlotTagger):
    """``bert``: fine-tuned ``AutoModelForTokenClassification`` over the BIO tags."""

    family: ClassVar[str] = "transformer"

    def __init__(self, name: str | None = "bert", cfg: dict[str, Any] | None = None,
                 device: torch.device | str | None = None) -> None:
        super().__init__(name, cfg)
        self.hp = self.hyper_parameters(self.cfg)
        self.tokenizer: Any = None
        self.net: Any = None
        self._device = torch.device(device) if device is not None else None

    @staticmethod
    def hyper_parameters(cfg: dict[str, Any]) -> dict[str, Any]:
        return {**DEFAULT_HP, **cfg.get("gpu", {}).get("slots_bert", {})}

    @property
    def device(self) -> torch.device:
        if self._device is None:
            self._device = hw.get_device(self.cfg)
        return self._device

    @property
    def tag_index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.tags)}

    # --- encoding ----------------------------------------------------------------------
    def encode(self, words: Sequence[str], tags: Sequence[str] | None = None) -> dict[str, Any]:
        """Tokenizer inputs + ``labels`` aligned to the first sub-word of each word."""
        enc = self.tokenizer(list(words), is_split_into_words=True, truncation=True, max_length=int(self.hp["max_len"]))
        item = {k: enc[k] for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc}
        index = self.tag_index
        item["labels"] = align_word_labels(enc.word_ids(), [index.get(t, 0) for t in tags] if tags is not None else None)
        return item

    # --- training ----------------------------------------------------------------------
    def fit(self, train: Sequence[dict[str, Any]], val: Sequence[dict[str, Any]], lr: float | None = None,
            output_dir: str | Path | None = None) -> "BertSlotTagger":
        """One fine-tuning run (seed = ``cfg["seed"]``; ``lr`` or the first of ``lr_grid``)."""
        from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification

        from chatbot.nlu.intent_hf import _SetEpochCallback, from_pretrained
        from chatbot.training.augment import SlotExample, SlotRefillDataset, load_slot_values
        from chatbot.training.hf_utils import (
            WeightedLossTrainer,
            make_compute_metrics_tokens,
            make_early_stopping,
            make_training_args,
            reload_best_model,
            train_with_oom_retry,
        )

        seed = int(self.cfg.get("seed", 42))
        lr = float(lr if lr is not None else (self.hp.get("lr_grid") or [self.hp.get("lr", 3e-5)])[0])
        t0 = time.perf_counter()
        train = [r for r in train if r["tokens"]]
        val = [r for r in val if r["tokens"]]
        # B- and I- for every slot type: a re-filled value may be longer than any original one,
        # and an I- tag missing from the label set would silently become "O"
        slots = sorted({t[2:] for r in train for t in r["tags"] if t != "O"})
        self.tags = ["O", *sorted(f"{p}-{s}" for s in slots for p in ("B", "I"))]
        id2label = dict(enumerate(self.tags))
        self.tokenizer = from_pretrained(AutoTokenizer, self.hp["model"])

        refill = bool(self.hp.get("dynamic_refill", True))
        train_ds = SlotRefillDataset([SlotExample(list(r["tokens"]), list(r["tags"])) for r in train],
                                     load_slot_values() if refill else {}, self.encode, split="train",
                                     p_word=float(self.hp.get("augment_p_word", 0.1)) if refill else 0.0, seed=seed)
        val_ds = [self.encode(r["tokens"], r["tags"]) for r in val]
        collator = DataCollatorForTokenClassification(self.tokenizer)

        out_dir = Path(output_dir) if output_dir else slot_models_dir(self.cfg) / self.name
        trainer_dir = out_dir / "trainer"
        args = make_training_args(self.name, self.hp, self.cfg.get("hardware", {}), output_dir=trainer_dir, lr=lr,
                                  seed=seed, metric_for_best_model="entity_f1", classification=False,
                                  save_only_model=True)

        def build(run_args: Any) -> Any:
            torch.manual_seed(seed)
            model = from_pretrained(AutoModelForTokenClassification, self.hp["model"], num_labels=len(self.tags),
                                    id2label=id2label, label2id=self.tag_index)
            return WeightedLossTrainer(model=model, args=run_args, train_dataset=train_ds, eval_dataset=val_ds,
                                       data_collator=collator, compute_metrics=make_compute_metrics_tokens(id2label),
                                       callbacks=[make_early_stopping(self.hp), _SetEpochCallback(train_ds).build()],
                                       class_weights=None)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        trainer, _ = train_with_oom_retry(build, args)
        peak = hw.peak_vram_gb() if self.device.type == "cuda" else 0.0
        # from_pretrained, not the Trainer's own reload: it maps BERT's legacy LayerNorm names (DECISIONS D-046)
        self.net = reload_best_model(trainer, AutoModelForTokenClassification)
        history = [h for h in trainer.state.log_history if "eval_entity_f1" in h]
        best = max(history, key=lambda h: h["eval_entity_f1"]) if history else {}
        final_args = trainer.args
        del trainer
        shutil.rmtree(trainer_dir, ignore_errors=True)   # epoch checkpoints; the best weights are in self.net
        self._device = next(self.net.parameters()).device

        self.train_info = {
            "val_entity_f1": round(float(best.get("eval_entity_f1", float("nan"))), 5),
            "val_entity_precision": round(float(best.get("eval_entity_precision", float("nan"))), 5),
            "val_entity_recall": round(float(best.get("eval_entity_recall", float("nan"))), 5),
            "best_epoch": int(round(best.get("epoch", 0))),
            "epochs_run": int(round(max((h["epoch"] for h in history), default=0))),
            "lr": lr, "seed": seed, "device": self._device.type,
            "precision": "bf16" if final_args.bf16 else "fp16" if final_args.fp16 else "fp32",
            "final_batch_size": final_args.per_device_train_batch_size,
            "final_grad_accum": final_args.gradient_accumulation_steps, "peak_vram_gb": round(peak, 3),
            "train_rows": len(train), "n_tags": len(self.tags), "base_model": self.hp["model"],
            "dynamic_refill": refill,
            "history": [{"epoch": round(h["epoch"], 2), "val_entity_f1": round(h["eval_entity_f1"], 5),
                         "val_loss": round(h.get("eval_loss", float("nan")), 5)} for h in history],
            "fit_seconds": round(time.perf_counter() - t0, 1),
        }
        logger.info("[%s] lr=%g seed=%d: val entity-F1 %.4f (epoch %s of %s) on %s", self.name, lr, seed,
                    self.train_info["val_entity_f1"], self.train_info["best_epoch"], self.train_info["epochs_run"],
                    self._device.type)
        return self

    # --- inference ---------------------------------------------------------------------
    @torch.inference_mode()
    def _forward(self, word_lists: Sequence[Sequence[str]]) -> list[Any]:
        """Per non-empty row: (word_ids, softmax probabilities [T, n_tags], offset_mapping [T, 2])."""
        from chatbot.nlu.intent_hf import sorted_batches

        if self.net is None:
            raise RuntimeError(f"{self.name} is not fitted")
        self.net.to(self.device).eval()
        amp = hw.get_amp_dtype(self.cfg, self.device)
        out: list[Any] = [None] * len(word_lists)
        idx_all = [i for i, w in enumerate(word_lists) if w]
        batch_size = int(self.hp.get("predict_batch_size", 256))
        for chunk in sorted_batches([word_lists[i] for i in idx_all], batch_size):
            rows = [idx_all[k] for k in chunk]
            enc = self.tokenizer([list(word_lists[i]) for i in rows], is_split_into_words=True, truncation=True,
                                 max_length=int(self.hp["max_len"]), padding=True, return_tensors="pt",
                                 return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping").numpy()
            inputs = {k: v.to(self.device) for k, v in enc.items()}
            with hw.autocast_ctx(self.device, amp):
                logits = self.net(**inputs).logits
            probs = _softmax(logits.float().cpu().numpy())
            for r, i in enumerate(rows):
                out[i] = (enc.word_ids(r), probs[r], offsets[r])
        return out

    def predict(self, token_lists: Sequence[Sequence[str]]) -> list[tuple[list[str], list[float]]]:
        results: list[tuple[list[str], list[float]]] = []
        for words, fwd in zip(token_lists, self._forward(token_lists)):
            if fwd is None:
                results.append(([], []))
                continue
            tags, probs, _ = first_subword_predictions(fwd[0], fwd[1], len(words), self.tags)
            results.append((tags, probs))
        return results

    def tag_text(self, text: str) -> list[Entity]:
        """Entities in ``text``; character offsets from the tokenizer's ``offset_mapping``."""
        toks = tokenize_with_spans(text)
        if not toks:
            return []
        words = [t for t, _, _ in toks]
        word_ids, probs, offsets = self._forward([words])[0]
        tags, word_probs, _ = first_subword_predictions(word_ids, probs, len(words), self.tags)
        return spans_to_entities(text, [(s, e) for _, s, e in toks], word_ids, offsets, tags, word_probs,
                                 f"tagger:{self.name}")

    # --- persistence -------------------------------------------------------------------
    def _save(self, directory: Path) -> None:
        if self.net is None:
            raise RuntimeError(f"{self.name} is not fitted")
        self.net.save_pretrained(directory / HF_DIR)
        self.tokenizer.save_pretrained(directory / HF_DIR)
        write_json(directory / SETTINGS_FILE, {"hyper_parameters": self.hp})

    def _load(self, directory: Path) -> None:
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.hp = {**self.hp, **read_json(directory / SETTINGS_FILE).get("hyper_parameters", {})}
        self.tokenizer = AutoTokenizer.from_pretrained(directory / HF_DIR)
        self.net = AutoModelForTokenClassification.from_pretrained(directory / HF_DIR).to(self.device).eval()


class JointSlotTagger(SlotTagger):
    """``joint``: the slot head of :class:`chatbot.nlu.joint_model.JointIntentModel` as a slot tagger."""

    family: ClassVar[str] = "transformer"

    def __init__(self, name: str | None = "joint", cfg: dict[str, Any] | None = None, model: Any = None) -> None:
        super().__init__(name, cfg)
        self.model = model
        if model is not None:
            self.tags = list(model.tags)
            self.train_info = dict(getattr(model, "train_info", {}))

    @classmethod
    def from_intent_model(cls, cfg: dict[str, Any] | None = None, directory: str | Path | None = None) -> "JointSlotTagger":
        """Load ``models/intent/joint/`` (or ``directory``) and wrap its slot head."""
        from chatbot.nlu.intent_base import intent_models_dir, load_intent_model

        tagger = cls(cfg=cfg)
        path = Path(directory) if directory is not None else intent_models_dir(tagger.cfg) / "joint"
        if not (path / META_FILE).exists():
            raise FileNotFoundError(f"Joint model not found in {path}: run python scripts/train_all.py --profile gpu --only joint")
        model = load_intent_model(path, cfg=tagger.cfg)
        return cls(cfg=tagger.cfg, model=model)

    @property
    def device(self) -> torch.device:
        return self.model.device if self.model is not None else hw.get_device(self.cfg)

    def fit(self, train: Sequence[dict[str, Any]], val: Sequence[dict[str, Any]]) -> "JointSlotTagger":
        raise NotImplementedError("The joint model trains with its intent head: python scripts/train_all.py --only joint")

    def predict(self, token_lists: Sequence[Sequence[str]]) -> list[tuple[list[str], list[float]]]:
        if self.model is None:
            raise RuntimeError("joint is not loaded")
        return self.model.predict_word_tags(token_lists)

    def tag_text(self, text: str) -> list[Entity]:
        toks = tokenize_with_spans(text)
        if not toks:
            return []
        tags, probs, word_ids, offsets = self.model.predict_word_tags([[t for t, _, _ in toks]], with_offsets=True)[0]
        return spans_to_entities(text, [(s, e) for _, s, e in toks], word_ids, offsets, tags, probs,
                                 f"tagger:{self.name}")

    def _save(self, directory: Path) -> None:
        raise NotImplementedError("The joint model is saved in models/intent/joint/ by its intent step")

    def _load(self, directory: Path) -> None:
        raise NotImplementedError("Use JointSlotTagger.from_intent_model()")


# --- multi-seed training (spec §18.3) ------------------------------------------------------

def _run_dir(final_dir: Path, seed: int, lr: float | None) -> Path:
    return final_dir / "runs" / f"seed{seed}_lr{'cfg' if lr is None else f'{lr:g}'}"


def train_bert_multiseed(cfg: dict[str, Any], train: Sequence[dict[str, Any]], val: Sequence[dict[str, Any]],
                         test: Sequence[dict[str, Any]], seeds: Sequence[int] | None = None,
                         lr_grid: Sequence[float] | None = None,
                         csv_path: str | Path | None = None) -> tuple[BertSlotTagger, Any]:
    """LR search on the first seed, then the other seeds; returns the best-VAL tagger (loaded) and the report.

    ``test`` is only scored (entity P/R/F1, token accuracy as mean ± std); it
    never selects anything. Every run is logged to ``reports/gpu_training.csv``.
    """
    from chatbot.evaluation.eval_slots import evaluate_tagger
    from chatbot.hw import free_gpu
    from chatbot.nlu.intent_gpu import promote_run, seeds_for
    from chatbot.nlu.slot_base import load_slot_tagger
    from chatbot.training.multiseed import RunOutcome, lr_search_then_seeds, run_seeds

    name = "bert"
    seeds = list(seeds or seeds_for(cfg))
    final_dir = ensure_dir(slot_models_dir(cfg) / name)
    shutil.rmtree(final_dir / "runs", ignore_errors=True)
    hp = BertSlotTagger.hyper_parameters(cfg)
    grid = [float(x) for x in (lr_grid if lr_grid is not None else hp.get("lr_grid") or [hp.get("lr", 3e-5)])]

    def train_fn(seed: int, lr: float | None) -> RunOutcome:
        run_dir = _run_dir(final_dir, seed, lr)
        t0 = time.perf_counter()
        tagger = BertSlotTagger(name, {**cfg, "seed": seed}).fit(train, val, lr=lr, output_dir=run_dir)
        train_time = time.perf_counter() - t0
        ckpt = tagger.save(run_dir)
        res = evaluate_tagger(tagger, test)
        tests = {"entity_f1": res["f1"], "entity_precision": res["precision"], "entity_recall": res["recall"],
                 "token_accuracy": res["token_accuracy"]}
        info = tagger.train_info
        outcome = RunOutcome(val_metric=float(info["val_entity_f1"]), test_metrics=tests, checkpoint_dir=str(ckpt),
                             epochs_run=int(info.get("epochs_run", 0)), best_epoch=int(info.get("best_epoch", 0)),
                             train_time_sec=round(train_time, 1), peak_vram_gb=float(info.get("peak_vram_gb", 0.0)),
                             device=str(info.get("device", "")),
                             extra={k: info[k] for k in ("precision", "final_batch_size") if k in info})
        logger.info("[bert] seed %d lr %s: val entity-F1 %.4f, test entity-F1 %.4f", seed, lr, outcome.val_metric,
                    tests["entity_f1"])
        del tagger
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
        raise RuntimeError("bert: no checkpoint was kept")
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
    tagger = load_slot_tagger(final_dir, cfg=cfg)
    assert isinstance(tagger, BertSlotTagger)
    return tagger, report
