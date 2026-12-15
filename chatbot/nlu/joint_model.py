"""Joint intent detection + slot filling with one shared Transformer encoder (GPU profile).

Course topic: Transformers / NLP with Deep Learning — one pre-trained encoder
(BERT-base-cased: WordPiece sub-words, multi-head self-attention) shared by two
heads: a sequence-level intent classifier on the first token ([CLS]) and a
token-level BIO slot tagger on every token. The RNN lecture solves slot filling
per word with a recurrent tagger; here slot filling AND intent detection come
from the same contextual representations, trained with the summed loss
``CE(intent) + slot_loss_weight * CE(slots)``. Spec §18.5 G-M3.

* :class:`JointIntentSlotModel` — the ``nn.Module`` (encoder + Dropout ->
  Linear heads). Rows without an intent label (-100) or without slot labels
  (all -100) only contribute the other loss.
* :class:`JointIntentModel` — the ``joint`` :class:`IntentModel`.
  Training data = ``slots_train.jsonl`` (both labels; the answer-only
  ``inform`` rows have no intent among the 35 labels, so only their slot loss
  counts) + every TRAIN intent utterance as an intent-only row (slot labels
  -100). The input is the cleaned, CASED, unmasked text split with the BIO
  tokenizer (``slot_data.slot_tokens``): the slot head must see real values.
  Every epoch the slot rows get new values (dynamic re-filling) and ~30% of
  the intent rows get typo/casing noise (TRAIN only).
  Labels are aligned with ``word_ids()``: the first sub-word of a word carries
  its tag, other sub-words and special tokens get -100.
  Custom loop (:func:`chatbot.training.loop.train_amp`), early stopping on
  ``0.5 * intent macro-F1 + 0.5 * slot entity-F1`` (val). Intent
  probabilities are temperature-calibrated on val.
  :meth:`JointIntentModel.predict_word_tags` exposes the slot head (tags + first
  sub-word probabilities); :class:`chatbot.nlu.slot_transformer.JointSlotTagger`
  wraps it as a slot tagger for the entity extractor (P-G2).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import Dataset

from chatbot import hw
from chatbot.nlu.intent_base import IntentData, IntentModel
from chatbot.nlu.intent_hf import from_pretrained, sorted_batches
from chatbot.nlu.slot_base import IGNORE_INDEX, align_word_labels, first_subword_predictions, load_slot_split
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

IGNORE = IGNORE_INDEX
__all__ = ["IGNORE", "JointIntentModel", "JointIntentSlotModel", "align_word_labels", "joint_words"]
ENCODER_DIR = "encoder"
HEADS_FILE = "heads.pt"
SETTINGS_FILE = "joint.json"


def joint_words(pre: Any) -> list[str]:
    """BIO-tokenizer words of the cleaned, cased, unmasked message (never empty)."""
    from chatbot.nlu.slot_data import slot_tokens

    if isinstance(pre, str):
        from chatbot.preprocessing.regex_cleaner import clean

        text = clean(pre)
    else:
        text = getattr(pre, "cleaned", None) or getattr(pre, "raw", "")
    return slot_tokens(text) or ["."]


class JointIntentSlotModel(nn.Module):
    """Shared encoder -> intent head on the first token + slot head on every token."""

    def __init__(self, encoder: nn.Module, n_intents: int, n_tags: int, dropout: float = 0.1,
                 slot_loss_weight: float = 1.0) -> None:
        super().__init__()
        self.encoder = encoder
        hidden = int(encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden, n_intents)
        self.slot_head = nn.Linear(hidden, n_tags)
        self.slot_loss_weight = slot_loss_weight
        self.register_buffer("intent_weights", torch.ones(n_intents), persistent=False)

    def gradient_checkpointing_enable(self) -> None:
        self.encoder.gradient_checkpointing_enable()

    def heads_state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("encoder.")}

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, intent_labels: torch.Tensor | None = None,
                slot_labels: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        intent_logits = self.intent_head(self.dropout(hidden[:, 0]))
        slot_logits = self.slot_head(self.dropout(hidden))
        out = {"intent_logits": intent_logits, "slot_logits": slot_logits}
        if intent_labels is None and slot_labels is None:
            return out
        loss = intent_logits.float().sum() * 0.0          # keeps the graph when a batch has only one kind of label
        if intent_labels is not None and bool((intent_labels != IGNORE).any()):
            loss = loss + F.cross_entropy(intent_logits.float(), intent_labels, weight=self.intent_weights.float(),
                                          ignore_index=IGNORE)
        if slot_labels is not None and bool((slot_labels != IGNORE).any()):
            loss = loss + self.slot_loss_weight * F.cross_entropy(
                slot_logits.float().reshape(-1, slot_logits.size(-1)), slot_labels.reshape(-1), ignore_index=IGNORE)
        out["loss"] = loss
        return out


class _JointDataset(Dataset):
    """Rows ``(words, tag_ids | None, intent_id)``; TRAIN rows can be re-drawn every epoch."""

    def __init__(self, model: "JointIntentModel", slot_rows: list[tuple[list[str], list[str], int]],
                 intent_rows: list[tuple[str, list[str], int]], split: str, seed: int = 42,
                 refill: bool = False, augment_prob: float = 0.0, p_word: float = 0.1) -> None:
        if split != "train" and (refill or augment_prob > 0):
            raise ValueError(f"Augmentation is only allowed on the train split, got {split!r}")
        self.model = model
        self.slot_rows, self.intent_rows = slot_rows, intent_rows
        self.seed, self.refill, self.augment_prob, self.p_word = seed, refill, augment_prob, p_word
        self.slot_values: dict[str, list[str]] = {}
        if refill:
            from chatbot.training.augment import load_slot_values

            self.slot_values = load_slot_values()
        self._slots = [(w, t) for w, t, _ in slot_rows]
        self._intent_words = [w for _, w, _ in intent_rows]

    def set_epoch(self, epoch: int) -> None:
        from chatbot.nlu.slot_data import slot_tokens
        from chatbot.training.augment import augment_text, epoch_rng, refill_slots

        rng = epoch_rng(self.seed, epoch)
        if self.refill:
            self._slots = []
            for words, tags, _ in self.slot_rows:
                ex = refill_slots(words, tags, self.slot_values, rng, self.p_word)
                self._slots.append((ex.tokens, ex.tags))
        if self.augment_prob > 0:
            self._intent_words = [(slot_tokens(augment_text(text, rng, self.p_word)) or words)
                                  if rng.random() < self.augment_prob else words
                                  for text, words, _ in self.intent_rows]

    def __len__(self) -> int:
        return len(self.slot_rows) + len(self.intent_rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        if i < len(self.slot_rows):
            words, tags = self._slots[i]
            tag_ids = [self.model.tag_index.get(t, 0) for t in tags]
            return self.model.encode_words(words, tag_ids, self.slot_rows[i][2])
        j = i - len(self.slot_rows)
        return self.model.encode_words(self._intent_words[j], None, self.intent_rows[j][2])


class JointIntentModel(IntentModel):
    """``joint``: BERT-base-cased encoder with an intent head and a BIO slot head."""

    family: ClassVar[str] = "transformer"

    def __init__(self, name: str | None = "joint", cfg: dict[str, Any] | None = None) -> None:
        super().__init__(name, cfg)
        self.hp: dict[str, Any] = {"encoder": "google-bert/bert-base-cased", "max_len": 96, "batch_size": 32,
                                   "lr": 3e-5, "epochs": 8, "patience": 2, "slot_loss_weight": 1.0, "dropout": 0.1,
                                   "warmup_ratio": 0.1, "weight_decay": 0.01, "clip_grad_norm": 1.0,
                                   "dynamic_refill": True, "augment_prob": 0.3, "augment_p_word": 0.1,
                                   "class_weights": "sqrt_inv", "predict_batch_size": 256}
        self.hp.update(self.cfg.get("gpu", {}).get("joint", {}))
        self.tags: list[str] = []
        self.tag_index: dict[str, int] = {}
        self.tokenizer: Any = None
        self.net: JointIntentSlotModel | None = None
        self.temperature: float = 1.0
        self._device: torch.device | None = None

    @property
    def device(self) -> torch.device:
        if self._device is None:
            self._device = hw.get_device(self.cfg)
        return self._device

    # --- encoding ---------------------------------------------------------------------
    def encode_words(self, words: Sequence[str], tag_ids: Sequence[int] | None, intent_id: int) -> dict[str, Any]:
        enc = self.tokenizer(list(words), is_split_into_words=True, truncation=True, max_length=int(self.hp["max_len"]))
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "slot_labels": align_word_labels(enc.word_ids(), tag_ids), "intent_labels": int(intent_id)}

    def collate(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        n = max(len(b["input_ids"]) for b in batch)
        pad = int(self.tokenizer.pad_token_id or 0)
        ids = torch.full((len(batch), n), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        slots = torch.full((len(batch), n), IGNORE, dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            mask[i, :k] = torch.tensor(b["attention_mask"])
            slots[i, :k] = torch.tensor(b["slot_labels"])
        return {"input_ids": ids, "attention_mask": mask, "slot_labels": slots,
                "intent_labels": torch.tensor([b["intent_labels"] for b in batch], dtype=torch.long)}

    # --- training -----------------------------------------------------------------------
    def _rows(self, intents: IntentData, slot_rows: list[dict[str, Any]], with_slot_intents: bool) -> tuple[list, list]:
        index = {lab: i for i, lab in enumerate(self.labels)}
        srows = [(list(r["tokens"]), list(r["tags"]), index.get(r.get("intent", ""), IGNORE) if with_slot_intents else IGNORE)
                 for r in slot_rows]
        irows = [(getattr(p, "cleaned", None) or getattr(p, "raw", str(p)), joint_words(p), index.get(y, IGNORE))
                 for p, y in zip(intents.pre, intents.labels)]
        return srows, irows

    def _metric(self, model: nn.Module, loader: Any, device: torch.device) -> dict[str, float]:
        i_pred, i_gold, s_gold, s_pred = [], [], [], []
        for batch in loader:
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            il = batch["intent_labels"]
            keep = il != IGNORE
            i_pred.extend(out["intent_logits"].argmax(-1).cpu()[keep].tolist())
            i_gold.extend(il[keep].tolist())
            tags_pred = out["slot_logits"].argmax(-1).cpu()
            for row_pred, row_gold in zip(tags_pred, batch["slot_labels"]):
                m = row_gold != IGNORE
                if m.any():
                    s_gold.append([self.tags[t] for t in row_gold[m].tolist()])
                    s_pred.append([self.tags[t] for t in row_pred[m].tolist()])
        intent_f1 = float(f1_score(i_gold, i_pred, average="macro")) if i_gold else 0.0
        from chatbot.evaluation.metrics import entity_prf

        slot_f1 = float(entity_prf(s_gold, s_pred)[0].f1) if s_gold else 0.0
        return {"metric": 0.5 * intent_f1 + 0.5 * slot_f1, "intent_macro_f1": intent_f1, "slot_entity_f1": slot_f1}

    def _build_net(self, encoder: nn.Module | None = None) -> JointIntentSlotModel:
        from transformers import AutoModel

        if encoder is None:
            try:   # BERT-style encoders: the [CLS] pooler is unused (the intent head reads the first token)
                encoder = from_pretrained(AutoModel, self.hp["encoder"], add_pooling_layer=False)
            except TypeError:
                encoder = from_pretrained(AutoModel, self.hp["encoder"])
        enc = encoder
        return JointIntentSlotModel(enc, len(self.labels), len(self.tags), float(self.hp["dropout"]),
                                    float(self.hp["slot_loss_weight"]))

    def fit(self, train: IntentData, val: IntentData, lr: float | None = None,
            slot_train: list[dict[str, Any]] | None = None, slot_val: list[dict[str, Any]] | None = None) -> "JointIntentModel":
        from transformers import AutoTokenizer

        from chatbot.nlu.intent_rnn import class_weight_tensor
        from chatbot.training.loop import LoopConfig, train_amp

        seed = int(self.cfg.get("seed", 42))
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        slot_train = slot_train if slot_train is not None else load_slot_split("train", self.cfg)
        slot_val = slot_val if slot_val is not None else load_slot_split("val", self.cfg)
        self.labels = sorted(set(train.labels))
        tags = sorted({t for r in slot_train for t in r["tags"]} - {"O"})
        self.tags = ["O", *tags]
        self.tag_index = {t: i for i, t in enumerate(self.tags)}
        self.tokenizer = from_pretrained(AutoTokenizer, self.hp["encoder"])
        self.net = self._build_net()

        s_tr, i_tr = self._rows(train, slot_train, with_slot_intents=True)
        s_va, i_va = self._rows(val, slot_val, with_slot_intents=False)   # val: intent F1 on intent rows, slot F1 on slot rows
        train_ds = _JointDataset(self, s_tr, i_tr, "train", seed, refill=bool(self.hp.get("dynamic_refill", True)),
                                 augment_prob=float(self.hp.get("augment_prob", 0.3)),
                                 p_word=float(self.hp.get("augment_p_word", 0.1)))
        val_ds = _JointDataset(self, s_va, i_va, "val", seed)
        intent_ids = [y for *_, y in s_tr + i_tr if y != IGNORE]
        weights = class_weight_tensor(intent_ids, len(self.labels), str(self.hp.get("class_weights", "none")))
        if weights is not None:
            self.net.intent_weights.copy_(weights)

        loop_cfg = LoopConfig.from_dicts(self.name, self.hp, self.cfg.get("hardware", {}), seed=seed, save_best=False,
                                         **({"lr": float(lr)} if lr is not None else {}))
        result = train_amp(self.net, train_ds, val_ds, self.collate, loop_cfg, self._metric, hw_cfg=self.cfg,
                           device=self.device, cpu_overrides={"batch_size": 8, "accum_steps": 4})
        self._device = torch.device(result.device)
        self.net.eval()

        val_logits = self.logits(val.pre)
        index = {lab: i for i, lab in enumerate(self.labels)}
        val_idx = np.array([index.get(y, -1) for y in val.labels])
        self.temperature = fit_temperature(val_logits[val_idx >= 0], val_idx[val_idx >= 0])
        best = next((h for h in result.history if h["epoch"] == result.best_epoch), {})
        self.train_info = {
            "val_metric": round(result.best_metric, 5),
            "val_macro_f1": round(best.get("val_metrics", {}).get("intent_macro_f1", float("nan")), 5),
            "val_slot_entity_f1": round(best.get("val_metrics", {}).get("slot_entity_f1", float("nan")), 5),
            "best_epoch": result.best_epoch, "epochs_run": result.epochs_run, "lr": loop_cfg.lr, "seed": seed,
            "temperature": round(self.temperature, 4),
            "val_ece_before": round(expected_calibration_error(apply_temperature(val_logits, 1.0), val_idx), 5),
            "val_ece_after": round(expected_calibration_error(apply_temperature(val_logits, self.temperature), val_idx), 5),
            "device": result.device, "peak_vram_gb": round(result.peak_vram_gb, 3), "oom_events": result.oom_events,
            "final_batch_size": result.final_batch_size, "train_rows": {"slot": len(s_tr), "intent": len(i_tr)},
            "n_tags": len(self.tags), "base_model": self.hp["encoder"],
            "history": [{k: r[k] for k in ("epoch", "train_loss", "val_metric", "epoch_time_sec")} | r["val_metrics"]
                        for r in result.history],
            "fit_seconds": round(time.perf_counter() - t0, 1),
        }
        logger.info("[joint] val: intent macro-F1 %.4f, slot entity-F1 %.4f (epoch %d), T=%.3f",
                    self.train_info["val_macro_f1"], self.train_info["val_slot_entity_f1"], result.best_epoch, self.temperature)
        return self

    # --- inference --------------------------------------------------------------------
    @torch.inference_mode()
    def _forward_words(self, word_lists: Sequence[Sequence[str]], batch_size: int | None = None) -> tuple[np.ndarray, list[Any]]:
        """Intent logits [n, C] and, per row, (word_ids, slot-logits [T, n_tags], offset_mapping [T, 2])."""
        if self.net is None:
            raise RuntimeError("joint is not fitted")
        batch_size = int(batch_size or self.hp.get("predict_batch_size", 256))
        self.net.to(self.device).eval()
        amp = hw.get_amp_dtype(self.cfg, self.device)
        intent = np.zeros((len(word_lists), len(self.labels)), dtype=np.float32)
        slots: list[Any] = [None] * len(word_lists)
        for idx in sorted_batches(word_lists, batch_size):
            enc = self.tokenizer([list(word_lists[i]) or ["."] for i in idx], is_split_into_words=True, truncation=True,
                                 max_length=int(self.hp["max_len"]), padding=True, return_tensors="pt",
                                 return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping").numpy()
            with hw.autocast_ctx(self.device, amp):
                out = self.net(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            intent[idx] = out["intent_logits"].float().cpu().numpy()
            slot_logits = out["slot_logits"].float().cpu().numpy()
            for row, i in enumerate(idx):
                slots[i] = (enc.word_ids(row), slot_logits[row], offsets[row])
        return intent, slots

    def logits(self, pre: Sequence[Any]) -> np.ndarray:
        """Raw intent logits, shape [n, len(labels)]."""
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        return self._forward_words([joint_words(p) for p in pre])[0]

    def predict_proba(self, pre: Sequence[Any]) -> np.ndarray:
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)))
        return apply_temperature(self.logits(pre), self.temperature)

    def predict_word_tags(self, word_lists: Sequence[Sequence[str]],
                          with_offsets: bool = False) -> list[tuple[list[str], list[float]]] | list[Any]:
        """Per sentence: (BIO tags after repair, softmax probability of each word's tag).

        The first sub-word's prediction is the word's tag; words cut by
        truncation get ``O``. ``with_offsets`` also returns each row's
        ``(word_ids, offset_mapping)`` (for character spans).
        """
        if not word_lists:
            return []
        _, slots = self._forward_words(word_lists)
        out: list[Any] = []
        for words, (word_ids, logits, offsets) in zip(word_lists, slots):
            if not words:
                out.append(([], [], [], []) if with_offsets else ([], []))
                continue
            z = logits - logits.max(axis=-1, keepdims=True)
            probs = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
            tags, word_probs, _ = first_subword_predictions(word_ids, probs, len(words), self.tags)
            out.append((tags, word_probs, word_ids, offsets) if with_offsets else (tags, word_probs))
        return out

    def predict_tags(self, word_lists: Sequence[Sequence[str]]) -> list[list[str]]:
        """BIO tag per word (first sub-word's prediction, BIO-repaired; truncated words get ``O``)."""
        return [tags for tags, _ in self.predict_word_tags(word_lists)]

    def slot_scores(self, slot_rows: Sequence[dict[str, Any]]) -> dict[str, float]:
        """Entity-level P/R/F1 + token accuracy of the slot head on BIO rows (E3 preview)."""
        from chatbot.evaluation.metrics import entity_prf, token_accuracy

        gold = [list(r["tags"]) for r in slot_rows]
        pred = self.predict_tags([list(r["tokens"]) for r in slot_rows])
        overall, _ = entity_prf(gold, pred)
        return {"slot_entity_precision": round(overall.precision, 5), "slot_entity_recall": round(overall.recall, 5),
                "slot_entity_f1": round(overall.f1, 5), "slot_token_accuracy": round(token_accuracy(gold, pred), 5)}

    # --- persistence ------------------------------------------------------------------
    def _save(self, directory: Path) -> None:
        assert self.net is not None
        self.net.encoder.save_pretrained(directory / ENCODER_DIR)
        self.tokenizer.save_pretrained(directory / ENCODER_DIR)
        torch.save(self.net.heads_state(), directory / HEADS_FILE)
        write_json(directory / SETTINGS_FILE, {"tags": self.tags, "hyper_parameters": self.hp})
        save_calibration(directory, self.temperature, val_ece_before=self.train_info.get("val_ece_before"),
                         val_ece_after=self.train_info.get("val_ece_after"))

    def _load(self, directory: Path) -> None:
        from transformers import AutoModel, AutoTokenizer

        settings = read_json(directory / SETTINGS_FILE)
        self.tags = list(settings["tags"])
        self.tag_index = {t: i for i, t in enumerate(self.tags)}
        self.hp = {**self.hp, **settings.get("hyper_parameters", {})}
        self.tokenizer = AutoTokenizer.from_pretrained(directory / ENCODER_DIR)
        try:
            encoder = AutoModel.from_pretrained(directory / ENCODER_DIR, add_pooling_layer=False)
        except TypeError:
            encoder = AutoModel.from_pretrained(directory / ENCODER_DIR)
        self.net = self._build_net(encoder)
        heads = torch.load(directory / HEADS_FILE, map_location="cpu", weights_only=True)
        missing = self.net.load_state_dict(heads, strict=False)
        if missing.unexpected_keys or any(not k.startswith("encoder.") for k in missing.missing_keys):
            raise RuntimeError(f"joint heads do not match: {missing}")
        self.net.to(self.device).eval()
        self.temperature = load_temperature(directory) if (directory / CALIBRATION_FILE).exists() else 1.0

