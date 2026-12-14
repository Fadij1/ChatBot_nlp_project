"""Recurrent intent classifiers: BiGRU (main) and a plain simple RNN (course comparison).

Course topic: NLP with Deep Learning — RNN sequence task types ("many-to-one",
e.g. sentence classification), LSTM / GRU gating against vanishing gradients,
bidirectional RNNs, gradient clipping against exploding gradients, word
embeddings as the input layer (initialized from word2vec), early stopping.

Model (spec §7.5 M3), built from ``intent.rnn`` (and ``intent.simple_rnn``):

* Vocabulary: train tokens with frequency >= ``min_freq`` (2); index 0 =
  ``<PAD>``, 1 = ``<UNK>``; any token containing a digit -> ``<NUM>``.
* ``Embedding(V, 100, padding_idx=0)``, initialized from the domain skip-gram
  vectors where available (``init_from_word2vec``), trainable.
* Encoder: ``nn.GRU`` (``cell`` = gru | lstm | rnn), bidirectional, hidden 128,
  ``batch_first``, packed sequences (``pack_padded_sequence``), so padding never
  reaches the recurrence.
* Pooling ``last_max``: concat [final forward hidden, final backward hidden,
  max-pool over time] -> dropout 0.3 -> Linear(n_labels). ``last`` uses only the
  final hidden state (the classic many-to-one read-out).
* Class-weighted CrossEntropy (``class_weights``: ``sqrt_inv`` = 1/sqrt(freq),
  ``balanced`` = 1/freq, both normalized to mean 1, or ``none``): the synthetic
  META intents have ~200 training rows against ~790 for the Bitext intents
  (spec §14). Adam (AdamW with weight decay 0), lr 1e-3, batch 64, up to 12
  epochs, early stopping on val macro-F1 (patience 3), ``clip_grad_norm_(5.0)``.
  Training goes through :func:`chatbot.training.loop.train_amp`, so it runs on
  CUDA with bf16 autocast when available and falls back to the CPU (rule R4).

``simple_rnn`` is the same pipeline with a unidirectional ``nn.RNN`` (tanh) and
the ``last`` read-out: it shows the course point that a plain RNN, which keeps
only its last state and suffers from vanishing gradients, trails the gated
bidirectional GRU.

``bigru_gpu`` (GPU profile, spec §18.5 G-M4) is the BiGRU with the
``gpu.bigru`` settings on top of ``intent.rnn``: 300-d embeddings initialized
from the 300-d skip-gram (``w2v_vectors = "sg_gpu"``), 2 layers of 256 units,
batch 128, up to 25 epochs. Its probabilities are temperature-calibrated on
VAL (``calibrate``), because the GPU ensemble averages calibrated members.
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
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

from chatbot import hw
from chatbot.nlu.intent_base import IntentData, IntentModel
from chatbot.nlu.intent_w2v import w2v_tokens
from chatbot.training.calibration import CALIBRATION_FILE, apply_temperature, fit_temperature, load_temperature, save_calibration
from chatbot.utils.io import read_json, write_json

logger = logging.getLogger(__name__)

PAD, UNK, NUM = "<PAD>", "<UNK>", "<NUM>"
WEIGHTS_FILE = "model.pt"
VOCAB_FILE = "vocab.json"
_DIGIT_RE = re.compile(r"\d")
CELLS: dict[str, type[nn.Module]] = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}


def normalize_token(tok: str) -> str:
    """Digit normalization: any token containing a digit becomes ``<NUM>``."""
    return NUM if _DIGIT_RE.search(tok) else tok


def rnn_tokens(pre: Any) -> list[str]:
    return [normalize_token(t) for t in w2v_tokens(pre)]


def build_vocab(token_lists: Sequence[Sequence[str]], min_freq: int = 2) -> list[str]:
    """``[<PAD>, <UNK>, <NUM>, words with freq >= min_freq (by frequency, then alphabetically)]``."""
    counts = Counter(t for toks in token_lists for t in toks)
    words = sorted((w for w, c in counts.items() if c >= min_freq and w not in (PAD, UNK, NUM)), key=lambda w: (-counts[w], w))
    return [PAD, UNK, NUM, *words]


def encode(tokens: Sequence[str], index: dict[str, int], max_len: int) -> list[int]:
    """Token ids, truncated to ``max_len``; an empty utterance becomes ``[<UNK>]`` (length >= 1)."""
    ids = [index.get(t, 1) for t in tokens[:max_len]]
    return ids or [1]


class RNNClassifier(nn.Module):
    """Embedding -> (Bi)RNN/GRU/LSTM over packed sequences -> pooling -> dropout -> Linear."""

    def __init__(self, vocab_size: int, n_labels: int, embedding_dim: int = 100, hidden_dim: int = 128,
                 num_layers: int = 1, bidirectional: bool = True, cell: str = "gru", dropout: float = 0.3,
                 pooling: str = "last_max") -> None:
        super().__init__()
        if cell not in CELLS:
            raise ValueError(f"cell must be one of {sorted(CELLS)}, got {cell!r}")
        if pooling not in ("last", "last_max"):
            raise ValueError(f"pooling must be 'last' or 'last_max', got {pooling!r}")
        self.cell, self.pooling, self.bidirectional = cell, pooling, bidirectional
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = CELLS[cell](embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                               bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        dirs = 2 if bidirectional else 1
        n_feat = hidden_dim * dirs * (2 if pooling == "last_max" else 1)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(n_feat, n_labels)
        # training-only loss weights; not part of the saved state dict
        self.register_buffer("class_weights", torch.ones(n_labels), persistent=False)

    def set_class_weights(self, weights: torch.Tensor | None) -> None:
        w = torch.ones_like(self.class_weights) if weights is None else weights.to(self.class_weights)
        self.class_weights.copy_(w)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, labels: torch.Tensor | None = None) -> Any:
        emb = self.embedding(ids)
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        if isinstance(h, tuple):  # LSTM -> (h_n, c_n)
            h = h[0]
        # h: [num_layers * dirs, B, H]; the last layer's forward (and backward) final states
        last = torch.cat([h[-2], h[-1]], dim=1) if self.bidirectional else h[-1]
        feats = [last]
        if self.pooling == "last_max":
            padded, _ = pad_packed_sequence(out, batch_first=True, padding_value=float("-inf"), total_length=ids.size(1))
            feats.append(padded.max(dim=1).values)
        logits = self.out(self.dropout(torch.cat(feats, dim=1)))
        if labels is None:
            return logits
        return {"loss": F.cross_entropy(logits.float(), labels, weight=self.class_weights.float()), "logits": logits}


class _Encoded(Dataset):
    def __init__(self, ids: list[list[int]], labels: list[int]) -> None:
        self.ids, self.labels = ids, labels

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[list[int], int]:
        return self.ids[i], self.labels[i]


def collate(batch: list[tuple[list[int], int]]) -> dict[str, torch.Tensor]:
    """Pad to the longest sequence of the batch (id 0 = <PAD>)."""
    lengths = torch.tensor([len(ids) for ids, _ in batch], dtype=torch.long)
    padded = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
    for i, (ids, _) in enumerate(batch):
        padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return {"ids": padded, "lengths": lengths, "labels": torch.tensor([y for _, y in batch], dtype=torch.long)}


def _macro_f1_metric(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    preds, gold = [], []
    for batch in loader:
        logits = model(batch["ids"].to(device), batch["lengths"])
        preds.append(logits.argmax(dim=1).cpu())
        gold.append(batch["labels"])
    y_pred, y_true = torch.cat(preds).numpy(), torch.cat(gold).numpy()
    return {"metric": float(f1_score(y_true, y_pred, average="macro")), "accuracy": float((y_pred == y_true).mean())}


def class_weight_tensor(labels: Sequence[int], n_labels: int, kind: str) -> torch.Tensor | None:
    """Loss weights per class: ``sqrt_inv`` (1/sqrt(freq)), ``balanced`` (1/freq) or ``none`` (None)."""
    if kind in ("none", "", None):
        return None
    if kind == "sqrt_inv":
        from chatbot.training.hf_utils import class_weights_sqrt_inv

        return class_weights_sqrt_inv(labels, n_labels)
    if kind == "balanced":   # sklearn's n / (k * count), rescaled to mean 1
        counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_labels).astype(np.float64)
        w = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)
        w[counts == 0] = w.max()
        return torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32)
    raise ValueError(f"class_weights must be 'sqrt_inv', 'balanced' or 'none', got {kind!r}")


def init_from_vectors(embedding: nn.Embedding, vocab: Sequence[str], kv: Any, seed: int = 42) -> int:
    """Copy word2vec vectors into the embedding rows of known words; returns how many were copied.

    Unknown rows are drawn from N(0, std of the word2vec matrix) so both kinds
    of rows have the same scale; the <PAD> row stays zero.
    """
    kv = getattr(kv, "wv", kv)
    dim = embedding.embedding_dim
    if int(kv.vector_size) != dim:
        logger.warning("word2vec dim %d != embedding dim %d; random init", kv.vector_size, dim)
        return 0
    known = [(i, w) for i, w in enumerate(vocab) if i > 0 and w in kv]
    if not known:
        return 0
    mat = np.stack([np.asarray(kv[w], dtype=np.float32) for _, w in known])
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        weight = torch.randn(embedding.num_embeddings, dim, generator=gen) * float(mat.std())
        weight[[i for i, _ in known]] = torch.from_numpy(mat)
        weight[0] = 0.0
        embedding.weight.copy_(weight)
    return len(known)


class RNNIntentModel(IntentModel):
    """``bigru`` / ``bigru_gpu`` (bidirectional GRU, last+max pooling) or ``simple_rnn`` (nn.RNN, last state)."""

    family: ClassVar[str] = "rnn"

    def __init__(self, name: str | None = "bigru", cfg: dict[str, Any] | None = None, kv: Any = None,
                 device: torch.device | str | None = None) -> None:
        super().__init__(name, cfg)
        self.hp = self.hyper_parameters(self.cfg, self.name)
        self.kv = kv
        self._device = torch.device(device) if device is not None else None
        self.vocab: list[str] = []
        self.index: dict[str, int] = {}
        self.net: RNNClassifier | None = None
        self.temperature: float = 1.0

    @staticmethod
    def hyper_parameters(cfg: dict[str, Any], name: str) -> dict[str, Any]:
        """``intent.rnn`` merged with ``intent.<name>`` (e.g. ``intent.simple_rnn``) or, for ``bigru_gpu``, ``gpu.bigru``."""
        ic = cfg.get("intent", {})
        hp: dict[str, Any] = {"embedding_dim": 100, "hidden_dim": 128, "num_layers": 1, "bidirectional": True,
                              "cell": "gru", "dropout": 0.3, "lr": 1e-3, "batch_size": 64, "epochs": 12,
                              "patience": 3, "clip_grad_norm": 5.0, "max_len": 40, "init_from_word2vec": True,
                              "min_freq": 2, "pooling": "last_max", "weight_decay": 0.0, "amp": True,
                              "class_weights": "sqrt_inv", "predict_batch_size": 512, "w2v_vectors": "sg",
                              "calibrate": False}
        hp.update(ic.get("rnn", {}))
        if name == "bigru_gpu":
            hp.update({"w2v_vectors": "sg_gpu", "calibrate": True})
            hp.update(cfg.get("gpu", {}).get("bigru", {}))
        elif name != "bigru":
            hp.update(ic.get(name, {}))
        return hp

    @property
    def device(self) -> torch.device:
        if self._device is None:
            self._device = hw.get_device(self.cfg)
        return self._device

    def _build_net(self, n_labels: int) -> RNNClassifier:
        hp = self.hp
        return RNNClassifier(len(self.vocab), n_labels, int(hp["embedding_dim"]), int(hp["hidden_dim"]),
                             int(hp["num_layers"]), bool(hp["bidirectional"]), str(hp["cell"]), float(hp["dropout"]),
                             str(hp["pooling"]))

    def _encode(self, pre: Sequence[Any]) -> list[list[int]]:
        max_len = int(self.hp["max_len"])
        return [encode(rnn_tokens(p), self.index, max_len) for p in pre]

    def fit(self, train: IntentData, val: IntentData, lr: float | None = None) -> "RNNIntentModel":
        from chatbot.training.loop import LoopConfig, train_amp

        seed = int(self.cfg.get("seed", 42))
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        hp = self.hp
        self.labels = sorted(set(train.labels))
        label_index = {lab: i for i, lab in enumerate(self.labels)}
        self.vocab = build_vocab([rnn_tokens(p) for p in train.pre], int(hp["min_freq"]))
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.net = self._build_net(len(self.labels))

        n_init = 0
        if hp.get("init_from_word2vec", True):
            kv = self.kv
            if kv is None:
                from chatbot.representation.word2vec import load_domain_vectors

                kv = load_domain_vectors(self.cfg, str(hp.get("w2v_vectors", "sg")))
            if kv is not None:
                n_init = init_from_vectors(self.net.embedding, self.vocab, kv, seed)
            logger.info("[%s] %d/%d embedding rows initialized from word2vec", self.name, n_init, len(self.vocab))

        train_ds = _Encoded(self._encode(train.pre), [label_index[y] for y in train.labels])
        weights = class_weight_tensor(train_ds.labels, len(self.labels), str(hp.get("class_weights", "none")))
        self.net.set_class_weights(weights)
        val_ds = _Encoded(self._encode(val.pre), [label_index.get(y, 0) for y in val.labels])
        loop_cfg = LoopConfig.from_dicts(self.name, hp, self.cfg.get("hardware", {}), seed=seed, save_best=False,
                                         weight_decay=float(hp.get("weight_decay", 0.0)), warmup_ratio=0.0,
                                         **({"lr": float(lr)} if lr is not None else {}))
        hw_cfg = self.cfg if hp.get("amp", True) else {**self.cfg, "hardware": {**self.cfg.get("hardware", {}), "precision": "fp32"}}
        result = train_amp(self.net, train_ds, val_ds, collate, loop_cfg, _macro_f1_metric, hw_cfg=hw_cfg, device=self.device)
        self._device = torch.device(result.device)
        self.net.eval()
        calibration: dict[str, Any] = {}
        if hp.get("calibrate", False):
            from chatbot.training.calibration import expected_calibration_error

            val_logits = self.logits(val.pre)
            val_idx = np.array([label_index.get(y, -1) for y in val.labels])
            self.temperature = fit_temperature(val_logits[val_idx >= 0], val_idx[val_idx >= 0])
            calibration = {"temperature": round(self.temperature, 4),
                           "val_ece_before": round(expected_calibration_error(apply_temperature(val_logits, 1.0), val_idx), 5),
                           "val_ece_after": round(expected_calibration_error(apply_temperature(val_logits, self.temperature),
                                                                             val_idx), 5)}
        self.train_info = {"val_macro_f1": round(result.best_metric, 5), "best_epoch": result.best_epoch,
                           "lr": loop_cfg.lr, "seed": seed, **calibration,
                           "epochs_run": result.epochs_run, "device": result.device, "peak_vram_gb": round(result.peak_vram_gb, 3),
                           "vocab_size": len(self.vocab), "w2v_init_rows": n_init,
                           "class_weights": None if weights is None else [round(float(w), 4) for w in weights], "hyper_parameters": hp,
                           "history": [{k: r[k] for k in ("epoch", "train_loss", "val_metric", "epoch_time_sec")} for r in result.history],
                           "fit_seconds": round(time.perf_counter() - t0, 2)}
        return self

    @torch.inference_mode()
    def logits(self, pre: Sequence[Any], batch_size: int | None = None) -> np.ndarray:
        """Raw logits, shape [n, len(labels)]."""
        batch_size = int(batch_size or self.hp.get("predict_batch_size", 512))
        if self.net is None:
            raise RuntimeError(f"{self.name} is not fitted")
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        self.net.to(self.device).eval()
        encoded = self._encode(pre)
        chunks = []
        for start in range(0, len(encoded), batch_size):
            batch = collate([(ids, 0) for ids in encoded[start:start + batch_size]])
            chunks.append(self.net(batch["ids"].to(self.device), batch["lengths"]).float().cpu().numpy())
        return np.concatenate(chunks)

    def predict_proba(self, pre: Sequence[Any], batch_size: int | None = None) -> np.ndarray:
        """``softmax(logits / T)``; ``T`` = 1 unless the model was calibrated (``bigru_gpu``)."""
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)))
        return apply_temperature(self.logits(pre, batch_size), self.temperature).astype(np.float64)

    def _save(self, directory: Path) -> None:
        assert self.net is not None
        torch.save({k: v.detach().cpu() for k, v in self.net.state_dict().items()}, directory / WEIGHTS_FILE)
        write_json(directory / VOCAB_FILE, {"vocab": self.vocab, "hyper_parameters": self.hp}, indent=None)
        if self.hp.get("calibrate", False):
            save_calibration(directory, self.temperature, val_ece_before=self.train_info.get("val_ece_before"),
                             val_ece_after=self.train_info.get("val_ece_after"))

    def _load(self, directory: Path) -> None:
        obj = read_json(directory / VOCAB_FILE)
        self.vocab = list(obj["vocab"])
        self.hp = {**self.hp, **obj.get("hyper_parameters", {})}
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.net = self._build_net(len(self.labels))
        state = torch.load(directory / WEIGHTS_FILE, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.net.to(self.device).eval()
        self.temperature = load_temperature(directory) if (directory / CALIBRATION_FILE).exists() else 1.0
