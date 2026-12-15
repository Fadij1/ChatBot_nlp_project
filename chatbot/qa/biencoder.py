"""Fine-tuned bi-encoder (MPNet) for KB passage retrieval and semantic similarity (GPU profile).

Course topic: Sentence Embedding / Transformers — a Siamese (bi-)encoder: the
question and the passage are encoded SEPARATELY by the same Transformer
(all-mpnet-base-v2, mean pooling, L2-normalised), so passage vectors are
computed once and retrieval is a dot product. Fine-tuned with contrastive
learning: MultipleNegativesRankingLoss treats every other positive in the
batch as a negative (in-batch negatives) plus one explicit hard negative per
example. Spec §18.7 ``qa/biencoder.py``.

Training data (TRAIN splits only; :func:`build_training_data`):

a) ``paraphrase``      — two different TRAIN instructions with the same intent;
   hard negative = an instruction of the SAME category but a DIFFERENT intent.
b) ``instr_response``  — (Bitext TRAIN instruction, its gold response);
   hard negative = a response of a different intent of the same category.
c) ``kb``              — (KB training question, its paragraph); hard negative =
   another paragraph of the same document. 80% of
   ``data/kb/kb_train_questions.json``; the other 20% is the hold-out.
   ``kb_repeat`` (default 1) repeats these ~200 rows per epoch: with the
   proportional sampler they are otherwise only ~0.4% of the batches.
   ``kb_negatives: "mined"`` replaces the same-document negative by the
   ``kb_n_negatives`` passages the current model wrongly ranks highest.

Every choice (checkpoint, hybrid weight, re-ranker, fusion, reader threshold)
is made on the 20% hold-out of the KB training questions
(:func:`selection_split`); the evaluation questions are refused by
:func:`chatbot.evaluation.eval_qa.assert_no_eval_questions`.

Each task is its own dataset; the ``PROPORTIONAL`` multi-dataset sampler
draws every batch from ONE task, so KB batches compare KB passages with each
other. ``NO_DUPLICATES`` batches avoid false in-batch negatives (several KB
questions share one paragraph). Selection: ``InformationRetrievalEvaluator``
(MRR@10) on the hold-out questions against all KB passages; the best
checkpoint is kept in ``models/biencoder/``. The evaluation file
``data/eval/kb_qa_eval.json`` is never used here.
"""

from __future__ import annotations

import logging
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

BIENCODER_DIR = "biencoder"
META_FILE = "biencoder_meta.json"
EVAL_NAME = "kb-holdout"
DEFAULTS: dict[str, Any] = {
    "model": "sentence-transformers/all-mpnet-base-v2", "max_seq_length": 128, "batch_size": 32, "epochs": 2,
    "lr": 2e-5, "warmup_ratio": 0.1, "n_paraphrase_pairs": 30000, "n_instr_response_pairs": 20000,
    "use_hard_negatives": True, "hybrid_weight_dense": 0.7, "holdout_frac": 0.2, "eval_steps": 300,
    "encode_batch_size": 64, "kb_repeat": 1, "kb_negatives": "same_doc", "kb_n_negatives": 1,
}
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")


def hyper_parameters(cfg: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULTS, **cfg.get("gpu", {}).get("biencoder", {})}


def biencoder_dir(cfg: dict[str, Any] | None = None) -> Path:
    from chatbot.config import get_path

    return get_path("models", cfg) / BIENCODER_DIR


# --- data -----------------------------------------------------------------------------------------

def load_kb_train_questions(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    from chatbot.config import get_path
    from chatbot.utils.io import read_json

    return list(read_json(get_path("kb", cfg) / "kb_train_questions.json")["questions"])


def selection_split(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(KB training questions used for training, the 20% hold-out used for every P-G3 choice).

    Both come from ``data/kb/kb_train_questions.json``; the guard checks that no evaluation
    question is among them (spec §18.7: checkpoint, hybrid weight and the rest are chosen on the hold-out).
    """
    from chatbot.evaluation.eval_qa import assert_no_eval_questions

    hp = hyper_parameters(cfg)
    questions = load_kb_train_questions(cfg)
    assert_no_eval_questions(questions, cfg, "bi-encoder / re-ranker training and selection")
    return split_kb_questions(questions, float(hp["holdout_frac"]), int(cfg.get("seed", 42)))


def split_kb_questions(questions: Sequence[dict[str, Any]], holdout_frac: float = 0.2,
                       seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(train, hold-out): a seeded random ``holdout_frac`` of the KB training questions (spec §18.7)."""
    order = list(range(len(questions)))
    random.Random(seed).shuffle(order)
    n_hold = int(round(holdout_frac * len(questions)))
    hold = set(order[:n_hold])
    return ([q for i, q in enumerate(questions) if i not in hold], [q for i, q in enumerate(questions) if i in hold])


def readable_response(text: str) -> str:
    """Bitext response with ``{{Order Number}}`` -> ``Order Number`` (the embedding should see the words)."""
    return " ".join(_PLACEHOLDER_RE.sub(r"\1", str(text)).split())


def paraphrase_triplets(texts: Sequence[str], intents: Sequence[str], categories: Sequence[str], n: int,
                        rng: random.Random) -> list[tuple[str, str, str]]:
    """(anchor, same-intent paraphrase, same-category other-intent hard negative)."""
    by_intent: dict[str, list[str]] = defaultdict(list)
    cat_of: dict[str, str] = {}
    for t, i, c in zip(texts, intents, categories):
        by_intent[i].append(t)
        cat_of[i] = c
    by_cat: dict[str, list[str]] = defaultdict(list)
    for i, c in cat_of.items():
        by_cat[c].append(i)
    usable = [i for i, ts in by_intent.items() if len(set(ts)) > 1]
    all_intents = sorted(by_intent)
    out: set[tuple[str, str, str]] = set()
    tries = 0
    while len(out) < n and tries < 5 * n and usable:
        tries += 1
        intent = rng.choice(usable)
        a, p = rng.sample(by_intent[intent], 2)
        if a == p:
            continue
        others = [i for i in by_cat[cat_of[intent]] if i != intent] or [i for i in all_intents if i != intent]
        neg = rng.choice(by_intent[rng.choice(others)])
        out.add((a, p, neg))
    return sorted(out, key=lambda x: rng.random())


def instruction_response_triplets(instructions: Sequence[str], responses: Sequence[str], intents: Sequence[str],
                                  categories: Sequence[str], n: int, rng: random.Random) -> list[tuple[str, str, str]]:
    """(instruction, its response, a response of a different intent in the same category)."""
    rows = list(zip(instructions, responses, intents, categories))
    by_cat_intent: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for _, r, i, c in rows:
        by_cat_intent[c][i].append(r)
    all_resp = defaultdict(list)
    for _, r, i, _ in rows:
        all_resp[i].append(r)
    rng.shuffle(rows)
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ins, resp, intent, cat in rows:
        if len(out) >= n:
            break
        if (ins, resp) in seen:
            continue
        others = [i for i in by_cat_intent[cat] if i != intent] or [i for i in all_resp if i != intent]
        if not others:
            continue
        seen.add((ins, resp))
        neg_intent = rng.choice(others)
        out.append((ins, resp, rng.choice(by_cat_intent[cat].get(neg_intent) or all_resp[neg_intent])))
    return out


def mined_kb_triplets(questions: Sequence[dict[str, Any]], passages: dict[str, Any], encoder: Any,
                      n_negatives: int = 1) -> list[tuple[str, str, str]]:
    """(KB question, its paragraph, a passage ``encoder`` wrongly ranks high): one row per mined negative."""
    pids = list(passages)
    emb = encoder.encode([passages[p].text for p in pids])
    q_emb = encoder.encode([q["question"] for q in questions])
    out = []
    for q, qe in zip(questions, q_emb):
        order = [pids[i] for i in np.argsort(-(emb @ qe), kind="stable") if pids[i] != q["paragraph_id"]]
        out += [(q["question"], passages[q["paragraph_id"]].text, passages[pid].text) for pid in order[:n_negatives]]
    return out


def kb_triplets(questions: Sequence[dict[str, Any]], passages: dict[str, Any],
                rng: random.Random) -> list[tuple[str, str, str]]:
    """(KB question, its paragraph, another paragraph of the same document)."""
    by_doc: dict[str, list[str]] = defaultdict(list)
    for pid, p in passages.items():
        by_doc[p.doc_id].append(pid)
    out = []
    for q in questions:
        gold = passages[q["paragraph_id"]]
        others = [pid for pid in by_doc[gold.doc_id] if pid != q["paragraph_id"]] or \
                 [pid for pid in passages if pid != q["paragraph_id"]]
        out.append((q["question"], gold.text, passages[rng.choice(others)].text))
    return out


def build_training_data(cfg: dict[str, Any], kb_train: Sequence[dict[str, Any]],
                        passages: dict[str, Any]) -> dict[str, list[tuple[str, str, str]]]:
    """The three training tasks (see module docstring); TRAIN data only."""
    import pandas as pd

    from chatbot.config import get_path, resolve_path

    hp = hyper_parameters(cfg)
    rng = random.Random(int(cfg.get("seed", 42)))
    train = pd.read_csv(get_path("processed", cfg) / "intent_train.csv")
    data = {"paraphrase": paraphrase_triplets(train["text"].astype(str).tolist(), train["intent"].tolist(),
                                              train["category"].tolist(), int(hp["n_paraphrase_pairs"]), rng)}
    raw = resolve_path(cfg.get("dataset", {}).get("local_csv_fallback", "data/raw/bitext.csv"))
    if raw.exists():
        bitext = pd.read_csv(raw)
        resp = bitext.drop_duplicates("instruction").set_index("instruction")["response"]
        rows = train[(train["source"] == "bitext") & train["template"].isin(resp.index)]
        data["instr_response"] = instruction_response_triplets(
            rows["text"].astype(str).tolist(), [readable_response(resp[t]) for t in rows["template"]],
            rows["intent"].tolist(), rows["category"].tolist(), int(hp["n_instr_response_pairs"]), rng)
    else:
        logger.warning("%s missing: no (instruction, response) pairs for the bi-encoder", raw)
    if hp.get("kb_negatives", "same_doc") == "mined":
        miner = BiEncoder.load(cfg)          # the current fine-tuned model if there is one, else the base model
        kb = mined_kb_triplets(kb_train, passages, miner, int(hp.get("kb_n_negatives", 1)))
        logger.info("Mined KB hard negatives with %s", miner.name)
        miner.unload()
    else:
        kb = kb_triplets(kb_train, passages, rng)
    # kb_repeat > 1 draws the (small) KB task more often; 1 = the spec's plain mix
    data["kb"] = kb * max(1, int(hp.get("kb_repeat", 1)))
    if not hp.get("use_hard_negatives", True):
        data = {k: [(a, p, "") for a, p, _ in v] for k, v in data.items()}
    return data


# --- model -------------------------------------------------------------------------------------------

class BiEncoder:
    """A SentenceTransformer encoder: the fine-tuned model if trained, else the zero-shot base model."""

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
    def load(cls, cfg: dict[str, Any] | None = None, fine_tuned: bool = True) -> "BiEncoder":
        enc = cls(cfg)
        local = biencoder_dir(enc.cfg)
        if fine_tuned and (local / "config.json").exists():
            enc.path = str(local)
        return enc

    @property
    def fine_tuned(self) -> bool:
        return self.path is not None and self.path != self.hp["model"]

    @property
    def name(self) -> str:
        return self.path or str(self.hp["model"])

    @property
    def device(self) -> str:
        if self._device is None:
            from chatbot.hw import get_device

            self._device = str(get_device(self.cfg))
        return self._device

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(self.name, device=self.device, local_files_only=True)
            except Exception:  # noqa: BLE001 - not cached: try the Hub
                self._model = SentenceTransformer(self.name, device=self.device)
            self._model.max_seq_length = int(self.hp["max_seq_length"])
            self._model.eval()
        return self._model

    def encode(self, texts: Sequence[str] | str) -> np.ndarray:
        """L2-normalised float32 embeddings ``[n, dim]``."""
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        emb = self.model.encode(list(texts), batch_size=int(self.hp["encode_batch_size"]), convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def ready(self) -> bool:
        """Load the model once; False (logged) when it cannot be loaded, for callers that fall back (R6)."""
        try:
            return self.model is not None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Bi-encoder %s unavailable (%s)", self.name, exc)
            return False

    def version(self) -> str:
        """Identity of the weights: model path + modification time of its weights file (for caches)."""
        path = Path(self.name)
        weights = next((f for f in (path / "model.safetensors", path / "pytorch_model.bin") if f.exists()), None)
        return f"{self.name}@{int(weights.stat().st_mtime)}" if weights is not None else self.name

    def encode_cached(self, texts: Sequence[str], cache_path: str | Path) -> np.ndarray:
        """:meth:`encode` with an ``.npy`` cache, invalidated when the texts or the weights change."""
        import hashlib
        import json

        from chatbot.utils.io import ensure_dir, read_json, write_json

        cache_path = Path(cache_path)
        meta_path = cache_path.with_suffix(".json")
        digest = hashlib.sha256(json.dumps([self.version(), list(texts)]).encode("utf-8")).hexdigest()
        if cache_path.exists() and meta_path.exists():
            try:
                if read_json(meta_path).get("sha256") == digest:
                    return np.load(cache_path)
            except (OSError, ValueError):
                logger.warning("Unreadable bi-encoder cache %s; re-encoding", cache_path)
        emb = self.encode(texts)
        ensure_dir(cache_path.parent)
        np.save(cache_path, emb)
        write_json(meta_path, {"model": self.version(), "n": len(texts), "sha256": digest})
        return emb

    def unload(self) -> None:
        if self._model is not None:
            from chatbot.hw import free_gpu

            self._model = None
            free_gpu()


def gpu_biencoder(cfg: dict[str, Any], setting: str = "") -> "BiEncoder | None":
    """The fine-tuned bi-encoder when the GPU profile can use it (profile gpu, CUDA, trained model), else None.

    ``setting`` names the config switch that asked for it (for the log only).
    """
    from chatbot import hw

    if cfg.get("hardware", {}).get("profile") != "gpu" or not hw.cuda_available():
        return None
    if not (biencoder_dir(cfg) / "config.json").exists():
        logger.warning("%s: bi-encoder not fine-tuned (train_all.py --profile gpu --only biencoder); MiniLM SBERT used",
                       setting or "bi-encoder")
        return None
    enc = BiEncoder.load(cfg)
    return enc if enc.ready() else None


def _st_imports() -> tuple[Any, Any, Any, Any]:
    """(InformationRetrievalEvaluator, MultipleNegativesRankingLoss, BatchSamplers, MultiDatasetBatchSamplers);
    sentence-transformers >= 6 paths first, the older top-level paths otherwise."""
    try:
        from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
        from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers, MultiDatasetBatchSamplers
    except ImportError:
        from sentence_transformers.evaluation import InformationRetrievalEvaluator  # type: ignore[no-redef]
        from sentence_transformers.losses import MultipleNegativesRankingLoss  # type: ignore[no-redef]
        from sentence_transformers.training_args import BatchSamplers, MultiDatasetBatchSamplers  # type: ignore[no-redef]
    return InformationRetrievalEvaluator, MultipleNegativesRankingLoss, BatchSamplers, MultiDatasetBatchSamplers


def ir_evaluator(holdout: Sequence[dict[str, Any]], passages: dict[str, Any], name: str = EVAL_NAME) -> Any:
    """``InformationRetrievalEvaluator``: hold-out KB questions against every KB passage."""
    InformationRetrievalEvaluator = _st_imports()[0]

    queries = {f"q{i}": q["question"] for i, q in enumerate(holdout)}
    corpus = {pid: p.text for pid, p in passages.items()}
    relevant = {f"q{i}": {q["paragraph_id"]} for i, q in enumerate(holdout)}
    return InformationRetrievalEvaluator(queries, corpus, relevant, name=name, mrr_at_k=[10], ndcg_at_k=[10],
                                         accuracy_at_k=[1, 3, 10], precision_recall_at_k=[1, 3, 10], map_at_k=[10],
                                         show_progress_bar=False)


def _metric(result: dict[str, float], name: str, key: str) -> float:
    return float(next((v for k, v in result.items() if k.endswith(f"{name}_cosine_{key}")), float("nan")))


def finetune_biencoder(cfg: dict[str, Any], data: dict[str, list[tuple[str, str, str]]],
                       holdout: Sequence[dict[str, Any]], passages: dict[str, Any],
                       out_dir: str | Path | None = None, max_steps: int | None = None) -> dict[str, Any]:
    """Fine-tune the base model with MNRL; keep the best hold-out checkpoint in ``out_dir``. Returns run info."""
    import torch
    from datasets import Dataset, DatasetDict
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    _, MultipleNegativesRankingLoss, BatchSamplers, MultiDatasetBatchSamplers = _st_imports()

    from chatbot import hw

    hp = hyper_parameters(cfg)
    seed = int(cfg.get("seed", 42))
    out_dir = Path(out_dir) if out_dir is not None else biencoder_dir(cfg)
    run_dir = out_dir.parent / f"{out_dir.name}_runs"
    t0 = time.perf_counter()
    device = hw.get_device(cfg)
    amp = hw.get_amp_dtype(cfg, device)
    base = BiEncoder(cfg, device=str(device))
    model = base.model
    evaluator = ir_evaluator(holdout, passages)
    before = evaluator(model)

    def to_ds(rows: list[tuple[str, str, str]]) -> Any:
        cols = {"anchor": [a for a, _, _ in rows], "positive": [p for _, p, _ in rows]}
        if rows and rows[0][2]:
            cols["negative"] = [n for _, _, n in rows]
        return Dataset.from_dict(cols)

    train_ds = DatasetDict({k: to_ds(v) for k, v in data.items() if v})
    args = SentenceTransformerTrainingArguments(
        output_dir=str(run_dir), num_train_epochs=float(hp["epochs"]), per_device_train_batch_size=int(hp["batch_size"]),
        learning_rate=float(hp["lr"]), warmup_ratio=float(hp["warmup_ratio"]), bf16=amp == torch.bfloat16,
        fp16=amp == torch.float16, batch_sampler=BatchSamplers.NO_DUPLICATES,
        multi_dataset_batch_sampler=MultiDatasetBatchSamplers.PROPORTIONAL, eval_strategy="steps",
        eval_steps=int(hp["eval_steps"]), save_strategy="steps", save_steps=int(hp["eval_steps"]), save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model=f"eval_{EVAL_NAME}_cosine_mrr@10", greater_is_better=True,
        logging_steps=50, seed=seed, report_to="none", dataloader_num_workers=0,
        use_cpu=device.type == "cpu", **({"max_steps": int(max_steps)} if max_steps else {}))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds,
                                         loss=MultipleNegativesRankingLoss(model), evaluator=evaluator)
    trainer.train()
    best_ckpt = trainer.state.best_model_checkpoint
    if best_ckpt and Path(best_ckpt).exists():   # from_pretrained-style reload (see hf_utils.reload_best_model)
        model = SentenceTransformer(best_ckpt, device=str(device))
    else:
        model = trainer.model
    after = evaluator(model)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    model.save(str(out_dir))
    shutil.rmtree(run_dir, ignore_errors=True)
    info = {
        "base_model": hp["model"], "train_examples": {k: len(v) for k, v in data.items()}, "holdout_questions": len(holdout),
        "holdout_before": {k: round(_metric(before, EVAL_NAME, k), 5) for k in ("mrr@10", "accuracy@1", "accuracy@3")},
        "holdout_after": {k: round(_metric(after, EVAL_NAME, k), 5) for k in ("mrr@10", "accuracy@1", "accuracy@3")},
        "best_checkpoint": Path(best_ckpt).name if best_ckpt else None, "global_steps": trainer.state.global_step,
        "device": device.type, "precision": "bf16" if args.bf16 else "fp16" if args.fp16 else "fp32",
        "peak_vram_gb": round(hw.peak_vram_gb(), 3) if device.type == "cuda" else 0.0,
        "train_time_sec": round(time.perf_counter() - t0, 1),
    }
    from chatbot.utils.io import write_json

    write_json(out_dir / META_FILE, info)
    logger.info("[biencoder] hold-out MRR@10 %.4f -> %.4f", info["holdout_before"]["mrr@10"], info["holdout_after"]["mrr@10"])
    del trainer
    hw.free_gpu()
    return info
