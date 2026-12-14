"""BiLSTM BIO slot tagger (many-to-many RNN) in PyTorch.

Course topic: NLP with Deep Learning — the RNN lecture's slot-filling task
("arrive Taipei on November 2nd" -> destination, time): a many-to-many
recurrent tagger. Bidirectional LSTM (gating against vanishing gradients),
word embeddings initialized from word2vec, extra shape features, per-token
softmax, gradient clipping, early stopping. Spec §7.6 ``slot_rnn.py``.

Model:

* word embedding (``embedding_dim``, init from the domain skip-gram; tokens
  normalized by :func:`chatbot.nlu.slot_base.normalize_slot_token`) concatenated
  with a 16-d **shape** embedding (lower, Title, UPPER, digit, alnum, has-@,
  has-hyphen, punct, placeholder, other);
* BiLSTM (``hidden_dim`` per direction, packed sequences) -> dropout ->
  Linear -> per-token softmax over the BIO tags;
* ``CrossEntropyLoss(ignore_index=-100)`` on padding, AdamW (weight decay 0 =
  Adam), early stopping on VAL entity-level F1, ``clip_grad_norm_(5.0)``.
  Training runs through :func:`chatbot.training.loop.train_amp` (CUDA + bf16
  autocast when available, CPU fallback, OOM recovery).
* Post-processing: illegal BIO sequences repaired (``I-x`` after ``O`` ->
  ``B-x``); spans are joined with the original whitespace by character offsets.

``bilstm`` uses ``slots.rnn``; ``bilstm_gpu`` adds ``gpu.bilstm_slots``
(300-d skip-gram init, 2 × 256).
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset

from chatbot import hw
from chatbot.nlu.slot_base import SlotTagger, bio_repair, normalize_slot_token
from chatbot.utils.io import read_json, write_json

logger = logging.getLogger(__name__)

PAD, UNK = "<PAD>", "<UNK>"
IGNORE = -100
WEIGHTS_FILE = "model.pt"
VOCAB_FILE = "vocab.json"
SHAPES: tuple[str, ...] = ("<pad>", "lower", "title", "upper", "digit", "alnum", "has_at", "has_hyphen", "punct",
                           "placeholder", "other")
_SHAPE_INDEX = {s: i for i, s in enumerate(SHAPES)}
_PLACEHOLDER_RE = re.compile(r"^(__[A-Z]+__|\{\{.*\}\}|\[[A-Z]+\])$")


def token_shape(tok: str) -> str:
    """Orthographic shape class of a token (spec §7.6 feature list)."""
    if _PLACEHOLDER_RE.match(tok):
        return "placeholder"
    if "@" in tok:
        return "has_at"
    if "-" in tok.strip("-") and len(tok) > 1:
        return "has_hyphen"
    if tok.isdigit():
        return "digit"
    if any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok):
        return "alnum"
    if tok.isalpha():
        if tok.islower():
            return "lower"
        if tok.isupper() and len(tok) > 1:
            return "upper"
        if tok[:1].isupper():
            return "title"
    if not any(ch.isalnum() for ch in tok):
        return "punct"
    return "other"


class BiLSTMTagger(nn.Module):
    """[word emb ; shape emb] -> BiLSTM -> dropout -> Linear (per token)."""

    def __init__(self, vocab_size: int, n_tags: int, embedding_dim: int = 100, shape_dim: int = 16,
                 hidden_dim: int = 128, num_layers: int = 1, dropout: float = 0.3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.shape_embedding = nn.Embedding(len(SHAPES), shape_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim + shape_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden_dim, n_tags)

    def forward(self, ids: torch.Tensor, shapes: torch.Tensor, lengths: torch.Tensor,
                labels: torch.Tensor | None = None) -> Any:
        x = torch.cat([self.embedding(ids), self.shape_embedding(shapes)], dim=-1)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        logits = self.out(self.dropout(out))
        if labels is None:
            return logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=IGNORE)
        return {"loss": loss, "logits": logits}


class _Rows(Dataset):
    def __init__(self, items: list[tuple[list[int], list[int], list[int]]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[list[int], list[int], list[int]]:
        return self.items[i]


def collate(batch: list[tuple[list[int], list[int], list[int]]]) -> dict[str, torch.Tensor]:
    lengths = torch.tensor([max(1, len(ids)) for ids, _, _ in batch], dtype=torch.long)
    n = int(lengths.max())
    ids = torch.zeros(len(batch), n, dtype=torch.long)
    shapes = torch.zeros(len(batch), n, dtype=torch.long)
    labels = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    for i, (w, s, y) in enumerate(batch):
        k = len(w)
        ids[i, :k], shapes[i, :k], labels[i, :k] = torch.tensor(w), torch.tensor(s), torch.tensor(y)
    return {"ids": ids, "shapes": shapes, "lengths": lengths, "labels": labels}


class BiLSTMSlotTagger(SlotTagger):
    """``bilstm`` / ``bilstm_gpu``: BiLSTM with word + shape embeddings."""

    family: ClassVar[str] = "rnn"

    def __init__(self, name: str | None = "bilstm", cfg: dict[str, Any] | None = None,
                 device: torch.device | str | None = None, kv: Any = None) -> None:
        super().__init__(name, cfg)
        self.hp = self.hyper_parameters(self.cfg, self.name)
        self.kv = kv
        self._device = torch.device(device) if device is not None else None
        self.vocab: list[str] = []
        self.index: dict[str, int] = {}
        self.net: BiLSTMTagger | None = None

    @staticmethod
    def hyper_parameters(cfg: dict[str, Any], name: str) -> dict[str, Any]:
        hp: dict[str, Any] = {"embedding_dim": 100, "shape_dim": 16, "hidden_dim": 128, "num_layers": 1, "dropout": 0.3,
                              "lr": 1e-3, "batch_size": 32, "epochs": 15, "patience": 3, "clip_grad_norm": 5.0,
                              "min_freq": 2, "init_from_word2vec": True, "w2v_vectors": "sg", "weight_decay": 0.0,
                              "predict_batch_size": 512}
        hp.update(cfg.get("slots", {}).get("rnn", {}))
        if name == "bilstm_gpu":
            hp.update({"w2v_vectors": "sg_gpu"})
            hp.update(cfg.get("gpu", {}).get("bilstm_slots", {}))
        return hp

    @property
    def device(self) -> torch.device:
        if self._device is None:
            self._device = hw.get_device(self.cfg)
        return self._device

    def _build_net(self) -> BiLSTMTagger:
        hp = self.hp
        return BiLSTMTagger(len(self.vocab), len(self.tags), int(hp["embedding_dim"]), int(hp["shape_dim"]),
                            int(hp["hidden_dim"]), int(hp["num_layers"]), float(hp["dropout"]))

    def _encode(self, tokens: Sequence[str], tags: Sequence[str] | None = None) -> tuple[list[int], list[int], list[int]]:
        ids = [self.index.get(normalize_slot_token(t), 1) for t in tokens]
        shapes = [_SHAPE_INDEX[token_shape(t)] for t in tokens]
        tag_index = {t: i for i, t in enumerate(self.tags)}
        y = [tag_index.get(t, 0) for t in tags] if tags is not None else [IGNORE] * len(tokens)
        return ids, shapes, y

    def _metric(self, model: nn.Module, loader: Any, device: torch.device) -> dict[str, float]:
        from chatbot.evaluation.metrics import entity_prf

        gold, pred = [], []
        for batch in loader:
            logits = model(batch["ids"].to(device), batch["shapes"].to(device), batch["lengths"])
            best = logits.argmax(-1).cpu()
            for row, lab, n in zip(best, batch["labels"], batch["lengths"].tolist()):
                gold.append([self.tags[i] for i in lab[:n].tolist()])
                pred.append(bio_repair([self.tags[i] for i in row[:n].tolist()]))
        overall, _ = entity_prf(gold, pred)
        return {"metric": overall.f1, "precision": overall.precision, "recall": overall.recall}

    def fit(self, train: Sequence[dict[str, Any]], val: Sequence[dict[str, Any]]) -> "BiLSTMSlotTagger":
        from chatbot.nlu.intent_rnn import init_from_vectors
        from chatbot.training.loop import LoopConfig, train_amp

        seed = int(self.cfg.get("seed", 42))
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        hp = self.hp
        tags = sorted({t for r in train for t in r["tags"]} - {"O"})
        self.tags = ["O", *tags]
        counts = Counter(normalize_slot_token(t) for r in train for t in r["tokens"])
        words = sorted((w for w, c in counts.items() if c >= int(hp["min_freq"])), key=lambda w: (-counts[w], w))
        self.vocab = [PAD, UNK, *words]
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.net = self._build_net()
        n_init = 0
        if hp.get("init_from_word2vec", True):
            kv = self.kv
            if kv is None:
                from chatbot.representation.word2vec import load_domain_vectors

                kv = load_domain_vectors(self.cfg, str(hp.get("w2v_vectors", "sg")))
            if kv is not None:
                n_init = init_from_vectors(self.net.embedding, self.vocab, kv, seed)
        train_ds = _Rows([self._encode(r["tokens"], r["tags"]) for r in train if r["tokens"]])
        val_ds = _Rows([self._encode(r["tokens"], r["tags"]) for r in val if r["tokens"]])
        loop_cfg = LoopConfig.from_dicts(self.name, hp, self.cfg.get("hardware", {}), seed=seed, save_best=False,
                                         weight_decay=float(hp.get("weight_decay", 0.0)), warmup_ratio=0.0)
        result = train_amp(self.net, train_ds, val_ds, collate, loop_cfg, self._metric, hw_cfg=self.cfg, device=self.device)
        self._device = torch.device(result.device)
        self.net.eval()
        self.train_info = {"val_entity_f1": round(result.best_metric, 5), "best_epoch": result.best_epoch,
                           "epochs_run": result.epochs_run, "device": result.device,
                           "peak_vram_gb": round(result.peak_vram_gb, 3), "vocab_size": len(self.vocab),
                           "w2v_init_rows": n_init, "hyper_parameters": hp,
                           "history": [{k: r[k] for k in ("epoch", "train_loss", "val_metric", "epoch_time_sec")}
                                       for r in result.history],
                           "fit_seconds": round(time.perf_counter() - t0, 2)}
        logger.info("[%s] val entity-F1 %.4f (epoch %d) on %s", self.name, result.best_metric, result.best_epoch,
                    result.device)
        return self

    @torch.inference_mode()
    def predict(self, token_lists: Sequence[Sequence[str]]) -> list[tuple[list[str], list[float]]]:
        if self.net is None:
            raise RuntimeError(f"{self.name} is not fitted")
        out: list[tuple[list[str], list[float]]] = [([], [])] * len(token_lists)
        self.net.to(self.device).eval()
        batch_size = int(self.hp.get("predict_batch_size", 512))
        idx = [i for i, toks in enumerate(token_lists) if toks]
        for s in range(0, len(idx), batch_size):
            chunk = idx[s:s + batch_size]
            batch = collate([self._encode(token_lists[i]) for i in chunk])
            logits = self.net(batch["ids"].to(self.device), batch["shapes"].to(self.device), batch["lengths"])
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for row, i in enumerate(chunk):
                n = len(token_lists[i])
                best = probs[row, :n].argmax(-1)
                out[i] = (bio_repair([self.tags[j] for j in best]), [float(p) for p in probs[row, np.arange(n), best]])
        return out

    def _save(self, directory: Path) -> None:
        assert self.net is not None
        torch.save({k: v.detach().cpu() for k, v in self.net.state_dict().items()}, directory / WEIGHTS_FILE)
        write_json(directory / VOCAB_FILE, {"vocab": self.vocab, "hyper_parameters": self.hp}, indent=None)

    def _load(self, directory: Path) -> None:
        obj = read_json(directory / VOCAB_FILE)
        self.vocab = list(obj["vocab"])
        self.hp = {**self.hp, **obj.get("hyper_parameters", {})}
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.net = self._build_net()
        self.net.load_state_dict(torch.load(directory / WEIGHTS_FILE, map_location="cpu", weights_only=True))
        self.net.to(self.device).eval()
