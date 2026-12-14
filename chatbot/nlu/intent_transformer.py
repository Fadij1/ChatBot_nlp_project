"""Transformer intent classifiers: frozen SBERT features + LR, and an optional fine-tuned DistilBERT.

Course topic: Transformers / Hugging Face — a BERT-style encoder (token
embeddings + positional encodings -> multi-head self-attention
softmax(QK^T / sqrt(d_k)) V -> pooled sentence vector) used (a) as a frozen
feature extractor (Sentence-BERT) for a Logistic Regression, and (b) fine-tuned
end to end for sequence classification.

* ``sbert_lr`` (spec §7.5 M4a): ``all-MiniLM-L6-v2`` sentence embeddings
  (384-d, L2-normalized, computed on CUDA when available) + balanced Logistic
  Regression, ``C`` tuned on VAL. The training embeddings are cached in
  ``models/sbert_train_emb.npy``; the ensemble reuses them for its
  out-of-scope similarity test.
* ``distilbert`` (spec §7.5 M4b, CPU profile, optional — config
  ``intent.distilbert.enabled``): ``distilbert-base-uncased`` +
  ``AutoModelForSequenceClassification``, fine-tuned with
  :func:`chatbot.training.loop.train_amp` (AdamW, warmup + linear decay,
  bf16 autocast on CUDA) on a stratified ``train_subset``. It is skipped
  automatically without CUDA unless ``--force-distilbert`` is given
  (:func:`distilbert_plan`). On the GPU profile
  the fine-tuned RoBERTa / DeBERTa models of P-G1 replace it.

Both use ``PreprocessedText.text_for_neural`` (spell-corrected, lowercase,
entities masked, stop words kept): transformers need function words.
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from chatbot import hw
from chatbot.nlu.intent_base import IntentData, IntentModel
from chatbot.nlu.intent_classical import best_c, lr_c_grid, predefined_split_search

logger = logging.getLogger(__name__)

MODEL_FILE = "model.pkl"
SBERT_TRAIN_EMB = "sbert_train_emb.npy"
HF_DIR = "hf"


def neural_text(pre: Any) -> str:
    return pre if isinstance(pre, str) else pre.text_for_neural


def sbert_train_cache(cfg: dict[str, Any]) -> Path:
    from chatbot.config import get_path

    return get_path("models", cfg) / SBERT_TRAIN_EMB


class SBERTIntentModel(IntentModel):
    """``sbert_lr``: frozen Sentence-BERT embeddings + Logistic Regression."""

    family: ClassVar[str] = "transformer"

    def __init__(self, name: str | None = "sbert_lr", cfg: dict[str, Any] | None = None, encoder: Any = None) -> None:
        super().__init__(name, cfg)
        self._encoder = encoder
        self.model_name: str = ""
        self.estimator: Any = None

    @property
    def encoder(self) -> Any:
        if self._encoder is None:
            from chatbot.representation.sentence_vectors import SBERTEncoder

            self._encoder = SBERTEncoder(cfg=self.cfg)
        return self._encoder

    def available(self) -> bool:
        return bool(self.encoder.load())

    def embed(self, pre: Sequence[Any]) -> np.ndarray:
        """L2-normalized SBERT embeddings of the utterances (RuntimeError if SBERT is unavailable)."""
        return self.encoder.encode([neural_text(p) for p in pre])

    def fit(self, train: IntentData, val: IntentData) -> "SBERTIntentModel":
        if not self.available():
            raise RuntimeError(f"SBERT unavailable ({self.encoder.error}); sbert_lr skipped")
        t0 = time.perf_counter()
        x_train = self.encoder.encode_cached([neural_text(p) for p in train.pre], sbert_train_cache(self.cfg))
        x_val = self.embed(val.pre)
        enc_seconds = time.perf_counter() - t0
        scfg = self.cfg.get("intent", {}).get("sbert_lr", {})
        ccfg = self.cfg.get("intent", {}).get("classical", {})
        est = LogisticRegression(max_iter=int(ccfg.get("max_iter", 3000)), class_weight=ccfg.get("class_weight", "balanced"),
                                 random_state=int(self.cfg.get("seed", 42)))
        grid = lr_c_grid(scfg.get("C_grid", [1, 5, 10, 50, 100]))
        best, best_f1, results = predefined_split_search(est, grid, x_train, train.labels, x_val, val.labels,
                                                         n_jobs=int(ccfg.get("n_jobs", -1)))
        est.set_params(**best)
        est.fit(x_train, train.labels)
        self.estimator = est
        self.model_name = self.encoder.model_name
        self.labels = [str(c) for c in est.classes_]
        self.train_info = {"best_params": best, "best_C": best_c(best), "val_macro_f1": round(best_f1, 5), "grid": results,
                           "sbert_model": self.model_name, "device": self.encoder.device,
                           "encode_seconds": round(enc_seconds, 2), "fit_seconds": round(time.perf_counter() - t0, 2)}
        logger.info("[sbert_lr] best %s val macro-F1 %.4f (SBERT on %s)", best, best_f1, self.encoder.device)
        return self

    def proba_from_embeddings(self, emb: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("sbert_lr is not fitted")
        if len(emb) == 0:
            return np.zeros((0, len(self.labels)))
        return np.asarray(self.estimator.predict_proba(emb), dtype=np.float64)

    def predict_proba(self, pre: Sequence[Any]) -> np.ndarray:
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)))
        return self.proba_from_embeddings(self.embed(pre))

    def _save(self, directory: Path) -> None:
        with open(directory / MODEL_FILE, "wb") as fh:
            pickle.dump({"estimator": self.estimator, "sbert_model": self.model_name}, fh)

    def _load(self, directory: Path) -> None:
        with open(directory / MODEL_FILE, "rb") as fh:
            obj = pickle.load(fh)
        self.estimator, self.model_name = obj["estimator"], obj["sbert_model"]
        if self._encoder is None:
            from chatbot.representation.sentence_vectors import SBERTEncoder

            self._encoder = SBERTEncoder(model_name=self.model_name, cfg=self.cfg)


# --- DistilBERT (optional) ---------------------------------------------------------------

def distilbert_plan(cfg: dict[str, Any], force: bool = False, cuda: bool | None = None) -> tuple[bool, str]:
    """Whether the training pipeline should fine-tune DistilBERT, and why (spec §7.5 M4b).

    ``force`` (``train_all.py --force-distilbert``) trains it even when it is
    disabled in the config or no GPU is present; otherwise it needs
    ``intent.distilbert.enabled`` and CUDA.
    """
    if force:
        return True, "forced with --force-distilbert"
    if not cfg.get("intent", {}).get("distilbert", {}).get("enabled", False):
        return False, "intent.distilbert.enabled is false"
    if cuda is None:
        cuda = hw.cuda_available()
    if not cuda:
        return False, "no CUDA device (pass --force-distilbert to fine-tune on the CPU)"
    return True, "enabled, CUDA available"


class _TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts: list[str], labels: list[int]) -> None:
        self.texts, self.labels = texts, labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> tuple[str, int]:
        return self.texts[i], self.labels[i]


class DistilBERTIntentModel(IntentModel):
    """``distilbert``: fine-tuned ``distilbert-base-uncased`` sequence classifier (optional)."""

    family: ClassVar[str] = "transformer"

    def __init__(self, name: str | None = "distilbert", cfg: dict[str, Any] | None = None) -> None:
        super().__init__(name, cfg)
        self.hp: dict[str, Any] = {"model": "distilbert/distilbert-base-uncased", "epochs": 2, "lr": 5e-5,
                                   "batch_size": 16, "max_len": 64, "train_subset": 8000, "warmup_ratio": 0.1,
                                   "weight_decay": 0.01, "patience": 1, "clip_grad_norm": 1.0,
                                   "predict_batch_size": 128}
        self.hp.update(self.cfg.get("intent", {}).get("distilbert", {}))
        self.tokenizer: Any = None
        self.net: Any = None
        self._device: torch.device | None = None

    @property
    def device(self) -> torch.device:
        if self._device is None:
            self._device = hw.get_device(self.cfg)
        return self._device

    def _collate(self, batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        enc = self.tokenizer([t for t, _ in batch], padding=True, truncation=True, max_length=int(self.hp["max_len"]),
                             return_tensors="pt")
        return {**enc, "labels": torch.tensor([y for _, y in batch], dtype=torch.long)}

    def fit(self, train: IntentData, val: IntentData) -> "DistilBERTIntentModel":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from chatbot.training.loop import LoopConfig, train_amp

        seed = int(self.cfg.get("seed", 42))
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        self.labels = sorted(set(train.labels))
        index = {lab: i for i, lab in enumerate(self.labels)}
        n_sub = int(self.hp.get("train_subset") or len(train))
        idx = np.arange(len(train))
        if n_sub < len(train):
            idx, _ = train_test_split(idx, train_size=n_sub, stratify=train.labels, random_state=seed)
        texts = [neural_text(train.pre[i]) for i in idx]
        ys = [index[train.labels[i]] for i in idx]
        self.tokenizer = AutoTokenizer.from_pretrained(self.hp["model"])
        self.net = AutoModelForSequenceClassification.from_pretrained(
            self.hp["model"], num_labels=len(self.labels), id2label=dict(enumerate(self.labels)), label2id=index)

        def metric(model: Any, loader: Any, device: torch.device) -> dict[str, float]:
            preds, gold = [], []
            for batch in loader:
                labels = batch.pop("labels")
                out = model(**{k: v.to(device) for k, v in batch.items()})
                preds.append(out.logits.argmax(dim=1).cpu())
                gold.append(labels)
            y_pred, y_true = torch.cat(preds).numpy(), torch.cat(gold).numpy()
            return {"metric": float(f1_score(y_true, y_pred, average="macro"))}

        val_ds = _TextDataset([neural_text(p) for p in val.pre], [index.get(y, 0) for y in val.labels])
        loop_cfg = LoopConfig.from_dicts(self.name, self.hp, self.cfg.get("hardware", {}), seed=seed, save_best=False)
        result = train_amp(self.net, _TextDataset(texts, ys), val_ds, self._collate, loop_cfg, metric, hw_cfg=self.cfg,
                           device=self.device)
        self._device = torch.device(result.device)
        self.net.eval()
        self.train_info = {"val_macro_f1": round(result.best_metric, 5), "best_epoch": result.best_epoch,
                           "train_rows": len(texts), "device": result.device, "peak_vram_gb": round(result.peak_vram_gb, 3),
                           "hyper_parameters": self.hp, "fit_seconds": round(time.perf_counter() - t0, 2)}
        return self

    @torch.inference_mode()
    def predict_proba(self, pre: Sequence[Any], batch_size: int | None = None) -> np.ndarray:
        batch_size = int(batch_size or self.hp.get("predict_batch_size", 128))
        if self.net is None:
            raise RuntimeError("distilbert is not fitted")
        if len(pre) == 0:
            return np.zeros((0, len(self.labels)))
        self.net.to(self.device).eval()
        texts = [neural_text(p) for p in pre]
        amp = hw.get_amp_dtype(self.cfg, self.device)
        chunks = []
        for start in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                 max_length=int(self.hp["max_len"]), return_tensors="pt").to(self.device)
            with hw.autocast_ctx(self.device, amp):
                logits = self.net(**enc).logits
            chunks.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        return np.concatenate(chunks).astype(np.float64)

    def _save(self, directory: Path) -> None:
        self.net.save_pretrained(directory / HF_DIR)
        self.tokenizer.save_pretrained(directory / HF_DIR)

    def _load(self, directory: Path) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(directory / HF_DIR)
        self.net = AutoModelForSequenceClassification.from_pretrained(directory / HF_DIR).to(self.device).eval()
