"""Cross-encoder re-ranker for the KB passage candidates (GPU profile).

Course topic: Transformers / Question Answering — retrieve-and-rerank. A
cross-encoder reads the question and the passage TOGETHER
(``[CLS] question [SEP] passage [SEP]``), so self-attention compares every
question token with every passage token. It is far more accurate than a
bi-encoder but needs one forward pass per pair, so it only re-orders the top
20 candidates of the first stage. Spec §18.7 ``qa/reranker.py``.

* :class:`Reranker` — ``cross-encoder/ms-marco-MiniLM-L6-v2`` (zero-shot) or
  the fine-tuned copy in ``models/reranker/``; :meth:`Reranker.rerank` returns
  the passages sorted by the cross-encoder logit, with ``sigmoid(logit)`` as
  ``rerank_prob``.
* Score fusion (``fusion_alpha`` = alpha): the top candidates are ordered by
  ``alpha * sigmoid(logit) + (1 - alpha) * minmax(first-stage score)``. alpha = 1
  is the spec's plain re-ranking; with the fine-tuned models the cross-encoder
  alone re-ordered a good first-stage ranking for the worse on the development
  questions (MRR 0.90 -> 0.82), while an equal mix gave 0.93 (DECISIONS D-055).
  :func:`load_tuned` reads the alpha and the hybrid weight chosen by
  ``train_all.py --only kb_tune``.
* :func:`reranker_examples` / :func:`finetune_reranker` — with
  ``gpu.reranker.finetune``: 2 epochs on the KB TRAIN questions (positive
  paragraph = 1, 3 hard negatives = 0: the best-ranked wrong passages of the
  first stage), binary cross-entropy. The fine-tuned model is kept only if it
  beats the zero-shot one on the hold-out questions (MRR after re-ranking).
"""

from __future__ import annotations

import logging
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

RERANKER_DIR = "reranker"
META_FILE = "reranker_meta.json"
TUNED_FILE = "kb_retrieval_tuned.json"
DEFAULTS: dict[str, Any] = {"model": "cross-encoder/ms-marco-MiniLM-L6-v2", "finetune": True, "epochs": 2, "lr": 2e-5,
                            "batch_size": 16, "rerank_top_n": 20, "keep_top_k": 3, "n_hard_negatives": 3,
                            "max_length": 256, "warmup_ratio": 0.1, "fusion_alpha": 1.0,
                            "tune_on": "dev"}


def hyper_parameters(cfg: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULTS, **cfg.get("gpu", {}).get("reranker", {})}


def reranker_dir(cfg: dict[str, Any] | None = None) -> Path:
    from chatbot.config import get_path

    return get_path("models", cfg) / RERANKER_DIR


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


@dataclass
class RerankedPassage:
    passage_id: str
    text: str
    title: str
    doc_id: str
    first_stage_score: float
    rerank_logit: float
    rerank_prob: float
    score: float = 0.0              # the ranking score (fused when fusion_alpha < 1)


def fuse(reranked: list[RerankedPassage], alpha: float) -> list[RerankedPassage]:
    """Order by ``alpha * rerank_prob + (1 - alpha) * minmax(first_stage_score)`` (ties: logit, id)."""
    if not reranked:
        return reranked
    first = np.array([r.first_stage_score for r in reranked], dtype=np.float64)
    span = float(first.max() - first.min())
    norm = (first - first.min()) / span if span > 0 else np.zeros_like(first)
    for r, f in zip(reranked, norm):
        r.score = float(alpha * r.rerank_prob + (1.0 - alpha) * f)
    return sorted(reranked, key=lambda r: (-r.score, -r.rerank_logit, r.passage_id))


def load_tuned(cfg: dict[str, Any]) -> dict[str, Any]:
    """``models/kb_retrieval_tuned.json`` (hybrid weight, fusion alpha, reader threshold), or {}."""
    from chatbot.config import get_path
    from chatbot.utils.io import read_json

    path = get_path("models", cfg) / TUNED_FILE
    return read_json(path) if path.exists() else {}


class Reranker:
    """Cross-encoder scoring of (question, passage) pairs."""

    def __init__(self, cfg: dict[str, Any] | None = None, path: str | Path | None = None,
                 device: str | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self.hp = hyper_parameters(cfg)
        self.path = str(path) if path is not None else None
        self._device = device
        self._model: Any = None

    @classmethod
    def load(cls, cfg: dict[str, Any] | None = None, fine_tuned: bool = True) -> "Reranker":
        r = cls(cfg)
        local = reranker_dir(r.cfg)
        if fine_tuned and (local / "config.json").exists():
            r.path = str(local)
        return r

    @property
    def name(self) -> str:
        return self.path or str(self.hp["model"])

    @property
    def fine_tuned(self) -> bool:
        return self.path is not None and self.path != self.hp["model"]

    @property
    def device(self) -> str:
        if self._device is None:
            from chatbot.hw import get_device

            self._device = str(get_device(self.cfg))
        return self._device

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            kw = {"device": self.device, "max_length": int(self.hp["max_length"])}
            try:
                self._model = CrossEncoder(self.name, local_files_only=True, **kw)
            except Exception:  # noqa: BLE001 - not cached: try the Hub
                self._model = CrossEncoder(self.name, **kw)
        return self._model

    def logits(self, question: str, texts: Sequence[str]) -> np.ndarray:
        """Raw cross-encoder logits of (question, text) pairs."""
        import torch

        if not texts:
            return np.zeros(0, dtype=np.float32)
        out = self.model.predict([(question, t) for t in texts], batch_size=int(self.hp["batch_size"]) * 2,
                                 activation_fn=torch.nn.Identity(), convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def rerank(self, question: str, passages: Sequence[Any], keep: int | None = None) -> list[RerankedPassage]:
        """Passages (objects with ``passage_id``, ``text``, ``title``, ``doc_id``, ``score``) by cross-encoder logit."""
        logits = self.logits(question, [p.text for p in passages])
        out = [RerankedPassage(p.passage_id, p.text, p.title, p.doc_id, float(p.score), float(z), sigmoid(float(z)),
                               sigmoid(float(z))) for p, z in zip(passages, logits)]
        out.sort(key=lambda r: (-r.rerank_logit, -r.first_stage_score, r.passage_id))
        return out if keep is None else out[:keep]

    def unload(self) -> None:
        if self._model is not None:
            from chatbot.hw import free_gpu

            self._model = None
            free_gpu()


def reranker_examples(questions: Sequence[dict[str, Any]], passages: dict[str, Any],
                      first_stage: Callable[[str], list[str]], n_negative: int = 3) -> list[tuple[str, str, int]]:
    """(question, passage, label): the gold paragraph = 1, the ``n_negative`` best-ranked wrong ones = 0."""
    out: list[tuple[str, str, int]] = []
    for q in questions:
        out.append((q["question"], passages[q["paragraph_id"]].text, 1))
        wrong = [pid for pid in first_stage(q["question"]) if pid != q["paragraph_id"]][:n_negative]
        out += [(q["question"], passages[pid].text, 0) for pid in wrong]
    return out


def rerank_mrr(reranker: Reranker, questions: Sequence[dict[str, Any]], candidates: Callable[[str], list[Any]]) -> float:
    """MRR of the gold paragraph after re-ranking the first-stage candidates (0 when it is not a candidate)."""
    rr = []
    for q in questions:
        ranked = [r.passage_id for r in reranker.rerank(q["question"], candidates(q["question"]))]
        rr.append(1.0 / (ranked.index(q["paragraph_id"]) + 1) if q["paragraph_id"] in ranked else 0.0)
    return float(np.mean(rr)) if rr else 0.0


def finetune_reranker(cfg: dict[str, Any], train_examples: Sequence[tuple[str, str, int]],
                      holdout: Sequence[dict[str, Any]], candidates: Callable[[str], list[Any]],
                      out_dir: str | Path | None = None, max_steps: int | None = None) -> dict[str, Any]:
    """Fine-tune the cross-encoder; save it to ``out_dir`` only if the hold-out MRR improves."""
    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    from chatbot import hw

    hp = hyper_parameters(cfg)
    out_dir = Path(out_dir) if out_dir is not None else reranker_dir(cfg)
    run_dir = out_dir.parent / f"{out_dir.name}_runs"
    t0 = time.perf_counter()
    device = hw.get_device(cfg)
    amp = hw.get_amp_dtype(cfg, device)
    zero = Reranker(cfg, device=str(device))
    mrr_before = rerank_mrr(zero, holdout, candidates)
    ds = Dataset.from_dict({"query": [q for q, _, _ in train_examples], "passage": [p for _, p, _ in train_examples],
                            "label": [float(y) for _, _, y in train_examples]})
    args = CrossEncoderTrainingArguments(
        output_dir=str(run_dir), num_train_epochs=float(hp["epochs"]), per_device_train_batch_size=int(hp["batch_size"]),
        learning_rate=float(hp["lr"]), warmup_ratio=float(hp["warmup_ratio"]), bf16=amp == torch.bfloat16,
        fp16=amp == torch.float16, save_strategy="no", logging_steps=20, seed=int(cfg.get("seed", 42)),
        report_to="none", dataloader_num_workers=0, use_cpu=device.type == "cpu",
        **({"max_steps": int(max_steps)} if max_steps else {}))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trainer = CrossEncoderTrainer(model=zero.model, args=args, train_dataset=ds, loss=BinaryCrossEntropyLoss(zero.model))
    trainer.train()
    tuned = replace_model(zero, trainer.model)
    mrr_after = rerank_mrr(tuned, holdout, candidates)
    keep = mrr_after > mrr_before
    if out_dir.exists():
        shutil.rmtree(out_dir)
    if keep:
        trainer.model.save_pretrained(str(out_dir))
    shutil.rmtree(run_dir, ignore_errors=True)
    info = {"base_model": hp["model"], "train_pairs": len(train_examples),
            "train_positive": int(sum(y for _, _, y in train_examples)), "holdout_questions": len(holdout),
            "holdout_mrr_zero_shot": round(mrr_before, 5), "holdout_mrr_fine_tuned": round(mrr_after, 5),
            "kept": "fine_tuned" if keep else "zero_shot", "global_steps": trainer.state.global_step,
            "device": device.type, "peak_vram_gb": round(hw.peak_vram_gb(), 3) if device.type == "cuda" else 0.0,
            "train_time_sec": round(time.perf_counter() - t0, 1)}
    from chatbot.utils.io import ensure_dir, write_json

    write_json(ensure_dir(out_dir.parent) / f"{out_dir.name}_meta.json", info)
    if keep:
        write_json(out_dir / META_FILE, info)
    logger.info("[reranker] hold-out MRR %.4f (zero-shot) -> %.4f (fine-tuned): keeping %s", mrr_before, mrr_after,
                info["kept"])
    del trainer
    hw.free_gpu()
    return info


def replace_model(reranker: Reranker, model: Any) -> Reranker:
    """A :class:`Reranker` that uses an already loaded CrossEncoder."""
    out = Reranker(reranker.cfg, reranker.path, reranker._device)
    out._model = model
    return out
