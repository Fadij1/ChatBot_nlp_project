"""Fine-tuned FLAN-T5-base response generator (GPU profile).

Course topic: Transformers — the encoder-decoder (Seq2Seq) architecture: the
encoder reads the source with bidirectional self-attention, the decoder writes
the reply one token at a time with MASKED self-attention (a token sees only
the tokens before it) plus cross-attention to the encoder. Trained with
teacher forcing (the gold previous token is fed at every step), decoded with
beam search. Spec §18.8 ``response/generator.py``.

* Training pairs (TRAIN split only, :func:`build_pairs`):
  ``source = "intent: {intent} | customer: {instruction} | known: {slot=value; ...}"``,
  ``target`` = the Bitext response trimmed to ``response.max_sentences`` at a
  sentence boundary (:meth:`ResponseEngine.trim`), with ``{{Placeholders}}``
  KEPT as literal text: the model learns to write ``{{Order Number}}`` instead
  of inventing a number, and :mod:`engine` fills it afterwards. The "known"
  slots of a training instruction are read off its Bitext template
  (:func:`template_slots`).
* T5's SentencePiece vocabulary has no ``{`` / ``}`` and treats a newline as a
  space, so ``{{``, ``}}`` and ``\\n`` are added as tokens
  (:data:`ADDED_TOKENS`, embeddings resized) — otherwise every placeholder
  would decode as bare words and every numbered list as one line.
* :func:`finetune_generator`: ``Seq2SeqTrainer`` + ``DataCollatorForSeq2Seq``,
  batch 8 x accumulation 4, lr 3e-4, bf16 (NEVER fp16: T5 overflows to NaN),
  gradient checkpointing, early stopping on validation ROUGE-L of
  ``val_generate_samples`` generated replies (``predict_with_generate``). The
  best epoch is saved to ``models/generator/`` (+ ``generator_meta.json``).
* :class:`ResponseGenerator`: lazy loading (bf16 weights on CUDA, fp32 on the
  CPU), batched beam search (``num_beams`` 4, ``no_repeat_ngram_size`` 3,
  ``max_new_tokens`` 200) and :func:`clean_generated`.

The generator never answers on its own: :mod:`chatbot.response.guardrails`
checks every output and the retrieved response is used when any check fails.
"""

from __future__ import annotations

import logging
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

GENERATOR_DIR = "generator"
META_FILE = "generator_meta.json"
ADDED_TOKENS: tuple[str, ...] = ("{{", "}}", "\n")
DEFAULTS: dict[str, Any] = {
    "enabled": True, "model": "google/flan-t5-base", "max_source_len": 128, "max_target_len": 256,
    "batch_size": 8, "grad_accum": 4, "lr": 3e-4, "epochs": 3, "patience": 1, "precision": "bf16",
    "gradient_checkpointing": True, "num_beams": 4, "no_repeat_ngram_size": 3, "max_new_tokens": 200,
    "val_generate_samples": 500, "use_for_types": ["INFO"], "min_similarity_to_retrieved": 0.5,
    "generate_batch_size": 16, "warmup_ratio": 0.0, "weight_decay": 0.01,
}
PLACEHOLDER_RE = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")


def hyper_parameters(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {**DEFAULTS, **cfg.get("gpu", {}).get("generator", {})}


def generator_dir(cfg: dict[str, Any] | None = None) -> Path:
    from chatbot.config import get_path

    return get_path("models", cfg) / GENERATOR_DIR


def is_trained(cfg: dict[str, Any] | None = None) -> bool:
    return (generator_dir(cfg) / "config.json").exists()


# --- source / target --------------------------------------------------------------------------------

def format_known(slots: Mapping[str, Any] | None) -> str:
    """``"order_number=ORD-100234; city=Cairo"`` (sorted, empty values dropped) or ``"none"``."""
    items = [(k, " ".join(str(v).split())) for k, v in sorted((slots or {}).items()) if v not in (None, "")]
    return "; ".join(f"{k}={v}" for k, v in items) or "none"


def build_source(intent: str, text: str, slots: Mapping[str, Any] | None = None) -> str:
    """The encoder input of spec §18.8."""
    return f"intent: {intent} | customer: {' '.join(str(text).split())} | known: {format_known(slots)}"


def template_slots(text: str, template: str) -> dict[str, str]:
    """Slot values of a Bitext instruction, read by aligning it with its template.

    ``template_slots("cancel order ORD-1 now", "cancel order {{Order Number}} now")``
    -> ``{"order_number": "ORD-1"}``. Placeholders that are not slots are ignored;
    no match -> ``{}``.
    """
    from chatbot.nlu.slot_data import PLACEHOLDER_TO_SLOT

    parts = PLACEHOLDER_RE.split(template)        # literal, name, literal, name, ...
    names = parts[1::2]
    if not names:
        return {}
    pattern = "".join(r"\s*".join(re.escape(w) for w in lit.split()) if i % 2 == 0 else r"\s*(.+?)\s*"
                      for i, lit in enumerate(parts))
    m = re.fullmatch(r"\s*" + pattern + r"\s*", text.strip(), flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return {}
    out: dict[str, str] = {}
    for name, value in zip(names, m.groups()):
        slot = PLACEHOLDER_TO_SLOT.get(name.strip())
        if slot and value.strip() and slot not in out:
            out[slot] = value.strip()
    return out


def build_pairs(df: Any, engine: Any) -> list[dict[str, str]]:
    """(source, target) pairs from :func:`chatbot.response.retriever.load_bitext_pairs` rows."""
    pairs = []
    for row in df.itertuples(index=False):
        slots = template_slots(str(row.text), str(row.template))
        target = engine.trim(str(row.response))
        if not target.strip():
            continue
        pairs.append({"source": build_source(str(row.intent), str(row.text), slots), "target": target,
                      "intent": str(row.intent), "category": str(getattr(row, "category", "")),
                      "text": str(row.text), "response": str(row.response), "slots": slots})
    return pairs


def clean_generated(text: str) -> str:
    """Undo the tokenizer's spacing around the added tokens: ``"Go to{{ Website URL}}\\n 2."`` ->
    ``"Go to {{Website URL}}\\n2."``."""
    text = PLACEHOLDER_RE.sub(lambda m: "{{" + " ".join(m.group(1).split()) + "}}", text)
    text = re.sub(r"(?<=[\w.,!?:;)\]}])\{\{", " {{", text)
    text = re.sub(r"\}\}(?=[A-Za-z0-9(])", "}} ", text)
    text = re.sub(r"\}\}[ \t]+(?=[.,!?;:'])", "}}", text)
    text = re.sub(r'\}\}[ \t]+"(?=[\s.,!?;:)]|$)', '}}"', text)      # closing quote after a placeholder
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def placeholders_in(text: str) -> list[str]:
    return [m.group(1).strip() for m in PLACEHOLDER_RE.finditer(text)]


def rouge_l_mean(predictions: Sequence[str], references: Sequence[str]) -> float:
    from rouge_score import rouge_scorer

    if not predictions:
        return 0.0
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(np.mean([sc.score(r, p)["rougeL"].fmeasure for p, r in zip(predictions, references)]))


# --- model helpers ----------------------------------------------------------------------------------

def add_generator_tokens(tokenizer: Any) -> int:
    """Add ``{{``, ``}}`` and ``\\n`` as plain (non-special) tokens; returns how many were new."""
    from transformers import AddedToken

    return int(tokenizer.add_tokens([AddedToken(t, normalized=False, lstrip=False, rstrip=False)
                                     for t in ADDED_TOKENS]))


def prepare_added_rows(model: Any, tokenizer: Any) -> list[int]:
    """Give the added tokens the mean input embedding and the mean output (LM head) row.

    T5's embedding matrix has 32,128 rows but its tokenizer only 32,100 tokens,
    so the three added tokens (ids 32100-32102) fit in unused rows: NO
    ``resize_token_embeddings``. Resizing to ``len(tokenizer)`` would SHRINK the
    matrix, and transformers 5 then ties the untied FLAN-T5 LM head to the
    input embeddings (loss 3 -> 360 before any training).
    """
    import torch

    ids = tokenizer.convert_tokens_to_ids(list(ADDED_TOKENS))
    emb = model.get_input_embeddings().weight
    if max(ids) >= emb.shape[0]:
        model.resize_token_embeddings(max(ids) + 1, mean_resizing=True)
        return ids
    base = [i for i in range(len(tokenizer)) if i not in ids][: emb.shape[0]]
    with torch.no_grad():
        mean_in = emb[: len(base)].mean(dim=0)
        emb[ids] = mean_in
        head = model.get_output_embeddings()
        if head is not None and head.weight.data_ptr() != emb.data_ptr():
            head.weight[ids] = head.weight[: len(base)].mean(dim=0)
    return ids


def _amp_dtype(cfg: dict[str, Any], device: Any) -> Any:
    """bf16 on a CUDA GPU that supports it, else None (fp32). Never fp16 for T5."""
    import torch

    from chatbot import hw

    amp = hw.get_amp_dtype(cfg, device)
    return torch.bfloat16 if amp == torch.bfloat16 else None


class _PairDataset:
    """Tokenized (source, target) pairs for the Seq2SeqTrainer (a plain map-style dataset)."""

    def __init__(self, pairs: Sequence[Mapping[str, str]], tokenizer: Any, max_source: int, max_target: int) -> None:
        enc = tokenizer([p["source"] for p in pairs], max_length=max_source, truncation=True)
        lab = tokenizer(text_target=[p["target"] for p in pairs], max_length=max_target, truncation=True)
        self.items = [{"input_ids": i, "attention_mask": a, "labels": y}
                      for i, a, y in zip(enc["input_ids"], enc["attention_mask"], lab["input_ids"])]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, list[int]]:
        return self.items[i]


def finetune_generator(cfg: dict[str, Any], train_pairs: Sequence[Mapping[str, str]],
                       val_pairs: Sequence[Mapping[str, str]], seed: int | None = None,
                       output_dir: str | Path | None = None) -> dict[str, Any]:
    """Fine-tune FLAN-T5 on TRAIN pairs, select the epoch on validation ROUGE-L; save to ``models/generator/``."""
    import torch
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments)

    from chatbot import hw
    from chatbot.nlu.intent_hf import from_pretrained
    from chatbot.training.hf_utils import (make_early_stopping, make_training_args, reload_best_model,
                                           train_with_oom_retry)
    from chatbot.utils.io import ensure_dir, write_json
    from chatbot.utils.seed import seed_everything

    hp = hyper_parameters(cfg)
    seed = int(cfg.get("seed", 42) if seed is None else seed)
    out = Path(output_dir) if output_dir is not None else generator_dir(cfg)
    runs = out.parent / f"{out.name}_runs"
    hw_cfg = dict(cfg.get("hardware", {}))
    device = hw.get_device(cfg)
    precision = str(hp.get("precision", "bf16")).lower()
    if precision == "fp16" or (device.type == "cuda" and not torch.cuda.is_bf16_supported()):
        precision = "fp32"                      # T5 + fp16 -> NaN (spec §18.12)
    hw_cfg["precision"] = precision
    seed_everything(seed)

    tokenizer = from_pretrained(AutoTokenizer, hp["model"])
    n_new = add_generator_tokens(tokenizer)
    train_ds = _PairDataset(train_pairs, tokenizer, int(hp["max_source_len"]), int(hp["max_target_len"]))
    rng = random.Random(seed)
    val_sample = list(val_pairs)
    if len(val_sample) > int(hp["val_generate_samples"]):
        val_sample = rng.sample(val_sample, int(hp["val_generate_samples"]))
    val_ds = _PairDataset(val_sample, tokenizer, int(hp["max_source_len"]), int(hp["max_target_len"]))
    logger.info("Generator data: %d train pairs, %d validation pairs (generated), %d tokens added",
                len(train_ds), len(val_ds), n_new)

    def build_model() -> Any:
        model = from_pretrained(AutoModelForSeq2SeqLM, hp["model"])
        prepare_added_rows(model, tokenizer)
        model.config.use_cache = False          # required with gradient checkpointing
        gc = model.generation_config
        gc.num_beams = int(hp["num_beams"])
        gc.no_repeat_ngram_size = int(hp["no_repeat_ngram_size"])
        gc.max_new_tokens = int(hp["max_new_tokens"])
        gc.max_length = None
        return model

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        preds, labels = eval_pred.predictions, eval_pred.label_ids
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds < 0, tokenizer.pad_token_id, preds)
        labels = np.where(labels < 0, tokenizer.pad_token_id, labels)
        dec_p = [clean_generated(t) for t in tokenizer.batch_decode(preds, skip_special_tokens=True)]
        dec_l = [clean_generated(t) for t in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        return {"rougeL": round(rouge_l_mean(dec_p, dec_l), 5)}

    args = make_training_args(
        "generator", hp, hw_cfg, output_dir=runs, lr=float(hp["lr"]), seed=seed,
        metric_for_best_model="rougeL", greater_is_better=True, classification=False,
        args_cls=Seq2SeqTrainingArguments, predict_with_generate=True,
        generation_num_beams=int(hp["num_beams"]),
        per_device_eval_batch_size=int(hp["generate_batch_size"]), logging_steps=100,
    )
    def build_trainer(a: Any) -> Any:
        model = build_model()
        collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8)
        return Seq2SeqTrainer(model=model, args=a, train_dataset=train_ds, eval_dataset=val_ds,
                              data_collator=collator, processing_class=tokenizer, compute_metrics=compute_metrics,
                              callbacks=[make_early_stopping(hp)])

    hw.free_gpu()
    t0 = time.perf_counter()
    trainer, _ = train_with_oom_retry(build_trainer, args)
    train_time = time.perf_counter() - t0
    peak = hw.peak_vram_gb()
    history = [{"epoch": round(float(h["epoch"]), 2), "rougeL": h["eval_rougeL"], "loss": h.get("eval_loss")}
               for h in trainer.state.log_history if "eval_rougeL" in h]
    model = reload_best_model(trainer, AutoModelForSeq2SeqLM)
    model.config.use_cache = True
    best = max(history, key=lambda h: h["rougeL"]) if history else {"epoch": 0, "rougeL": float("nan")}
    if out.exists():
        shutil.rmtree(out)
    ensure_dir(out)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    known = sorted({name for p in train_pairs for name in placeholders_in(p["target"])})
    info = {"base_model": hp["model"], "seed": seed, "lr": float(hp["lr"]), "n_train": len(train_ds),
            "n_val_generated": len(val_ds), "epochs_run": len(history), "best_epoch": best["epoch"],
            "val_rougeL": best["rougeL"], "history": history, "train_time_sec": round(train_time, 1),
            "peak_vram_gb": peak, "device": str(device), "precision": "bf16" if args.bf16 else "fp32",
            "batch_size": args.per_device_train_batch_size, "grad_accum": args.gradient_accumulation_steps,
            "added_tokens": list(ADDED_TOKENS), "training_placeholders": known}
    write_json(out / META_FILE, info)
    shutil.rmtree(runs, ignore_errors=True)       # T5 checkpoints + optimizer states are ~3 GB each
    del trainer, model
    hw.free_gpu()
    return info


# --- inference --------------------------------------------------------------------------------------

class ResponseGenerator:
    """Lazy-loaded fine-tuned generator (see module docstring)."""

    def __init__(self, cfg: dict[str, Any] | None = None, path: str | Path | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self.hp = hyper_parameters(cfg)
        self.path = Path(path) if path is not None else generator_dir(cfg)
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: Any = None
        self.available: bool | None = None
        self.meta: dict[str, Any] = {}

    def load(self) -> bool:
        """Load once; False (logged) when the model is missing or fails to load (R6)."""
        if self.available is not None:
            return self.available
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            from chatbot import hw
            from chatbot.utils.io import read_json

            if not (self.path / "config.json").exists():
                raise FileNotFoundError(f"{self.path} missing: run train_all.py --profile gpu --only generator")
            self._device = hw.get_device(self.cfg)
            dtype = _amp_dtype(self.cfg, self._device) or torch.float32
            self._tokenizer = AutoTokenizer.from_pretrained(self.path)
            try:
                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.path, dtype=dtype)
            except Exception as exc:  # noqa: BLE001 - CUDA failure -> CPU (R4)
                logger.warning("Generator load failed (%s); retrying in fp32 on the CPU", exc)
                self._device, dtype = torch.device("cpu"), torch.float32
                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.path, dtype=dtype)
            self._model.to(self._device).eval()
            self._model.generation_config.max_length = None     # max_new_tokens decides
            if (self.path / META_FILE).exists():
                self.meta = read_json(self.path / META_FILE)
            self.available = True
            logger.info("Response generator loaded from %s on %s (%s)", self.path, self._device, dtype)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Response generator unavailable (%s)", exc)
            self.available = False
        return self.available

    @property
    def training_placeholders(self) -> set[str]:
        self.load()
        return set(self.meta.get("training_placeholders", []))

    def generate(self, sources: Sequence[str], batch_size: int | None = None) -> list[str]:
        """Beam-search replies for encoder inputs (already built with :func:`build_source`)."""
        import torch

        if not sources:
            return []
        if not self.load():
            raise RuntimeError("response generator not available")
        bs = int(batch_size or self.hp["generate_batch_size"])
        order = np.argsort([len(s) for s in sources])
        out: list[str] = [""] * len(sources)
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            enc = self._tokenizer([sources[i] for i in idx], max_length=int(self.hp["max_source_len"]),
                                  truncation=True, padding=True, return_tensors="pt").to(self._device)
            with torch.inference_mode():
                ids = self._model.generate(**enc, num_beams=int(self.hp["num_beams"]),
                                           no_repeat_ngram_size=int(self.hp["no_repeat_ngram_size"]),
                                           max_new_tokens=int(self.hp["max_new_tokens"]), early_stopping=True)
            for i, text in zip(idx, self._tokenizer.batch_decode(ids, skip_special_tokens=True)):
                out[int(i)] = clean_generated(text)
        return out

    def generate_for(self, intent: str, text: str, slots: Mapping[str, Any] | None = None) -> str:
        return self.generate([build_source(intent, text, slots)])[0]

    def unload(self) -> None:
        if self._model is not None:
            from chatbot.hw import free_gpu

            self._model = None
            self.available = None
            free_gpu()


# --- generator + guardrails -------------------------------------------------------------------------

def intent_types(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    """Intent -> type (INFO / ACTION / TICKET / ESCALATE / META) from ``intents_schema.json``."""
    from chatbot.config import load_intents_schema

    return {name: str(spec.get("type", "")) for name, spec in load_intents_schema().get("intents", {}).items()}


class GenerationOutcome:
    """Result of :meth:`GuardedGenerator.respond`: the generated reply (raw, with placeholders) if accepted."""

    __slots__ = ("used", "text", "generated", "reasons", "guard")

    def __init__(self, used: bool, text: str | None, generated: str = "", reasons: list[str] | None = None,
                 guard: Any = None) -> None:
        self.used, self.text, self.generated, self.reasons, self.guard = used, text, generated, reasons or [], guard

    def __repr__(self) -> str:
        return f"GenerationOutcome(used={self.used}, reasons={self.reasons})"


class GuardedGenerator:
    """Generate, check with :class:`~chatbot.response.guardrails.Guardrails`, log every rejection.

    Only intents whose type is in ``gpu.generator.use_for_types`` (INFO) use
    the generator; ACTION results always come from templates and backend facts.
    """

    def __init__(self, generator: ResponseGenerator, guardrails: Any, cfg: dict[str, Any] | None = None,
                 types: Mapping[str, str] | None = None) -> None:
        self.generator = generator
        self.guardrails = guardrails
        self.cfg = cfg if cfg is not None else generator.cfg
        self.use_for_types = {str(t).upper() for t in hyper_parameters(self.cfg).get("use_for_types", ["INFO"])}
        self.types = dict(types) if types is not None else intent_types(self.cfg)
        from collections import Counter

        self.rejections: Counter[str] = Counter()
        self.n_checked = 0
        self.n_used = 0

    def applies(self, intent: str) -> bool:
        return self.types.get(intent, "").upper() in self.use_for_types

    def respond(self, intent: str, user_text: str, slots: Mapping[str, Any] | None,
                retrieved: str | None) -> GenerationOutcome:
        """The generated reply when every guardrail passes, else ``used=False`` (the caller keeps ``retrieved``)."""
        if not self.applies(intent):
            return GenerationOutcome(False, None, reasons=["intent_type"])
        generated = self.generator.generate_for(intent, user_text, slots)
        return self.judge(intent, generated, retrieved, slots)

    def judge(self, intent: str, generated: str, retrieved: str | None,
              slots: Mapping[str, Any] | None = None) -> GenerationOutcome:
        guard = self.guardrails.check(generated, intent, retrieved, slots)
        self.n_checked += 1
        if guard.ok:
            self.n_used += 1
            return GenerationOutcome(True, generated, generated, [], guard)
        self.rejections.update(guard.reasons)
        logger.info("Generated reply rejected for %s: %s%s", intent, ", ".join(guard.reasons),
                    f" (numbers {guard.numbers})" if guard.numbers else "")
        return GenerationOutcome(False, None, generated, list(guard.reasons), guard)

    def stats(self) -> dict[str, Any]:
        n = self.n_checked
        return {"checked": n, "used": self.n_used, "rejected": n - self.n_used,
                "rejection_rate": round((n - self.n_used) / n, 4) if n else 0.0,
                "reasons": dict(self.rejections.most_common())}
