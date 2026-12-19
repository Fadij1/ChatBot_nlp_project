"""E6 — response text: retrieval engine vs the fine-tuned generator (BLEU, ROUGE, guardrails).

Course topic: Evaluation of NLP systems — n-gram overlap metrics for generated
text: BLEU (modified n-gram precision with a brevity penalty) and ROUGE-1/2/L
(unigram / bigram / longest-common-subsequence recall-oriented F1), computed
with the ``evaluate`` library (spec §9 E6 and the GPU additions).

Protocol (:func:`run_e6`):

* ``n`` (1,000) TEST Bitext instructions sampled with the seed. The slot
  values of each instruction are read off its template
  (:func:`chatbot.response.generator.template_slots`); the gold response and
  every system reply are filled with the SAME values (fairness) and trimmed
  to ``response.max_sentences`` like every bot reply.
* Systems, each with the PREDICTED intent (production classifier) and with
  the ORACLE (true) intent, which separates intent errors from response
  errors: ``retrieval`` (nearest TRAIN instruction, :mod:`retriever`),
  ``generator`` (FLAN-T5 output, no guardrail), ``guarded`` (generator
  reply if all guardrails pass, else retrieval; on every intent) and
  ``production`` (the bot's policy: guarded generator for INFO intents only).
* Guardrail rejection rate (overall, per reason, for INFO intents).
* Calibration of the guardrails on VALIDATION gold responses: how often a
  correct human-written reply would be rejected.

Evaluation data are never used for training or selection: the generator is
trained on TRAIN and its epoch chosen on VAL.
"""

from __future__ import annotations

import logging
from collections import Counter
from functools import lru_cache
from typing import Any, Callable, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

E6_FILE = "response_eval.json"
N_SAMPLES = 1000
N_EXAMPLES = 15


# --- metrics ----------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _metrics() -> tuple[Any, Any]:
    """``evaluate`` BLEU and ROUGE, loaded once (each load checks the Hub)."""
    import evaluate

    return evaluate.load("bleu"), evaluate.load("rouge")


def bleu_rouge(predictions: Sequence[str], references: Sequence[str]) -> dict[str, float]:
    """Corpus BLEU and mean ROUGE-1/2/L F1 (``evaluate``; NLTK BLEU + ``rouge_score`` if it cannot load)."""
    preds = [p if p.strip() else "-" for p in predictions]   # BLEU of an empty corpus entry: count it as a miss
    try:
        bleu_metric, rouge_metric = _metrics()
        bleu = bleu_metric.compute(predictions=preds, references=[[r] for r in references])["bleu"]
        rouge = rouge_metric.compute(predictions=preds, references=list(references), use_stemmer=True)
        out = {"bleu": float(bleu), **{k: float(rouge[k]) for k in ("rouge1", "rouge2", "rougeL")}}
    except Exception as exc:  # noqa: BLE001 - offline: same metrics from their packages
        logger.warning("evaluate metrics unavailable (%s); NLTK BLEU + rouge_score", exc)
        from nltk.translate.bleu_score import corpus_bleu
        from rouge_score import rouge_scorer

        sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = [sc.score(r, p) for p, r in zip(preds, references)]
        out = {"bleu": float(corpus_bleu([[r.split()] for r in references], [p.split() for p in preds])),
               **{k: float(np.mean([s[k].fmeasure for s in scores])) for k in ("rouge1", "rouge2", "rougeL")}}
    return {k: round(v, 4) for k, v in out.items()}


# --- helpers ----------------------------------------------------------------------------------------

def sample_test_rows(cfg: dict[str, Any], n: int = N_SAMPLES, seed: int | None = None) -> Any:
    from chatbot.response.retriever import load_bitext_pairs

    df = load_bitext_pairs(cfg, "test")
    seed = int(cfg.get("seed", 42) if seed is None else seed)
    return df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True)


def batch_classifier(nlu_classifier: Any, preprocessor: Any) -> Callable[[Sequence[str]], list[tuple[str, float]]]:
    """``texts -> [(intent, confidence)]`` with the production classifier (out-of-scope included)."""
    def classify(texts: Sequence[str]) -> list[tuple[str, float]]:
        if not texts:
            return []
        pres = [preprocessor.process(t) for t in texts]
        return [(p.intent, float(p.confidence)) for p in nlu_classifier.predict_intents(pres)]
    return classify


def _fill(engine: Any, raw: str | None, slots: Mapping[str, Any]) -> str:
    if not raw:
        return ""
    try:
        return engine.trim(engine.fill_placeholders(raw, slots))
    except AssertionError:
        return ""


def guardrail_calibration(cfg: dict[str, Any], guardrails: Any, retriever: Any, engine: Any,
                          classify: Callable[[Sequence[str]], list[str]], n: int = 300) -> dict[str, Any]:
    """Guardrails run on VALIDATION gold responses (as if generated): the false-rejection rate."""
    from chatbot.response.generator import template_slots
    from chatbot.response.retriever import load_bitext_pairs

    val = load_bitext_pairs(cfg, "val").sample(n, random_state=int(cfg.get("seed", 42))).reset_index(drop=True)
    golds = [engine.trim(str(r)) for r in val["response"]]
    slots = [template_slots(str(t), str(tp)) for t, tp in zip(val["text"], val["template"])]
    refs = [retriever.best_response(i, t) for i, t in zip(val["intent"], val["text"])]
    filled = [_fill(engine, g, s) for g, s in zip(golds, slots)]
    cache = dict(zip(filled, classify(filled)))
    guardrails.classify = lambda t: cache.get(t) or classify([t])[0]
    reasons: Counter[str] = Counter()
    ok = 0
    for g, i, r, s in zip(golds, val["intent"], refs, slots):
        res = guardrails.check(g, str(i), r, s)
        ok += res.ok
        reasons.update(res.reasons)
    return {"n": n, "false_rejection_rate": round(1 - ok / n, 4), "reasons": dict(reasons.most_common())}


# --- E6 ---------------------------------------------------------------------------------------------

def run_e6(cfg: dict[str, Any], n: int = N_SAMPLES, nlu: Any = None, generator: Any = None,
           encoder: Any = None) -> dict[str, Any]:
    """The full E6 report (see module docstring); writes ``reports/response_eval.json``."""
    from chatbot.config import get_path
    from chatbot.nlu.pipeline import NLU
    from chatbot.qa.biencoder import gpu_biencoder
    from chatbot.response.engine import ResponseEngine
    from chatbot.response.generator import (GuardedGenerator, ResponseGenerator, build_source, intent_types,
                                            template_slots)
    from chatbot.response.guardrails import Guardrails
    from chatbot.utils.io import write_json

    nlu = nlu if nlu is not None else NLU.load(cfg=cfg)
    engine = ResponseEngine(cfg, generator=None)
    retriever = engine.retriever
    if retriever is None:
        raise RuntimeError("response retriever missing: train_all.py --only response")
    classify = batch_classifier(nlu.classifier, nlu.preprocessor)
    generator = generator if generator is not None else ResponseGenerator(cfg)
    if not generator.load():
        raise RuntimeError("generator not trained: train_all.py --profile gpu --only generator")
    encoder = encoder if encoder is not None else (getattr(retriever, "encoder", None)
                                                   or gpu_biencoder(cfg, "E6 guardrail 3"))
    guards = Guardrails(cfg, engine=engine, encoder=encoder, training_placeholders=generator.training_placeholders)
    types = intent_types(cfg)
    guarded = GuardedGenerator(generator, guards, cfg, types)

    df = sample_test_rows(cfg, n)
    texts = [str(t) for t in df["text"]]
    gold_intents = [str(i) for i in df["intent"]]
    slots = [template_slots(t, str(tp)) for t, tp in zip(texts, df["template"])]
    golds = [_fill(engine, engine.trim(str(r)), s) for r, s in zip(df["response"], slots)]
    pred_intents = [i for i, _ in classify(texts)]
    intent_acc = float(np.mean([p == g for p, g in zip(pred_intents, gold_intents)]))
    logger.info("E6: %d TEST instructions, intent accuracy %.4f", len(texts), intent_acc)

    # generation: one call per distinct source (oracle and predicted share most of them)
    sources = {build_source(i, t, s) for t, s, gi, pi in zip(texts, slots, gold_intents, pred_intents) for i in (gi, pi)}
    sources_list = sorted(sources)
    generated = dict(zip(sources_list, generator.generate(sources_list)))

    report: dict[str, Any] = {"n": len(texts), "seed": int(cfg.get("seed", 42)), "intent_accuracy": round(intent_acc, 4),
                              "generator": {k: generator.meta.get(k) for k in ("base_model", "val_rougeL", "best_epoch",
                                                                                "epochs_run", "train_time_sec")},
                              "systems": {}, "guardrails": {}}
    examples: list[dict[str, Any]] = []
    gen_logger = logging.getLogger("chatbot.response.generator")
    level = gen_logger.level
    gen_logger.setLevel(logging.WARNING)        # one INFO line per rejection would flood the console here
    try:
        _systems(report, examples, engine, retriever, guarded, guards, classify, generated, texts, slots, golds,
                 gold_intents, pred_intents)
    finally:
        gen_logger.setLevel(level)
    report["guardrail_calibration_val_gold"] = guardrail_calibration(cfg, guards, retriever, engine, classify)
    p, o = report["systems"]["predicted"], report["systems"]["oracle"]
    report["generator_beats_retrieval_rougeL"] = {"predicted": p["generator"]["rougeL"] > p["retrieval"]["rougeL"],
                                                  "oracle": o["generator"]["rougeL"] > o["retrieval"]["rougeL"]}
    report["examples"] = examples
    write_json(get_path("reports", cfg) / E6_FILE, report)
    return report


def _systems(report: dict[str, Any], examples: list[dict[str, Any]], engine: Any, retriever: Any, guarded: Any,
             guards: Any, classify: Callable[[Sequence[str]], list[str]], generated: Mapping[str, str],
             texts: Sequence[str], slots: Sequence[Mapping[str, Any]], golds: Sequence[str],
             gold_intents: Sequence[str], pred_intents: Sequence[str]) -> None:
    from chatbot.response.generator import build_source

    for variant, intents in (("predicted", pred_intents), ("oracle", gold_intents)):
        retrieved_raw = [retriever.best_response(i, t) if retriever.has_intent(i) else None
                         for i, t in zip(intents, texts)]
        gen_raw = [generated[build_source(i, t, s)] for i, t, s in zip(intents, texts, slots)]
        retr = [_fill(engine, r, s) for r, s in zip(retrieved_raw, slots)]
        gen = [_fill(engine, g, s) for g, s in zip(gen_raw, slots)]
        to_classify = sorted({g for g in gen if g})
        cache = dict(zip(to_classify, classify(to_classify)))
        guards.classify = lambda t, c=cache: c.get(t) or classify([t])[0]
        guarded.rejections.clear()
        guarded.n_checked = guarded.n_used = 0
        outcomes = [guarded.judge(i, g, r, s) for i, g, r, s in zip(intents, gen_raw, retrieved_raw, slots)]
        guard_txt = [_fill(engine, o.text, s) if o.used else rt for o, s, rt in zip(outcomes, slots, retr)]
        info_mask = [guarded.applies(i) for i in intents]
        prod_txt = [gt if m else rt for gt, rt, m in zip(guard_txt, retr, info_mask)]
        info_idx = [k for k, m in enumerate(info_mask) if m]
        info_rejected = sum(1 for k in info_idx if not outcomes[k].used)
        report["systems"][variant] = {
            "retrieval": bleu_rouge(retr, golds),
            "generator": bleu_rouge(gen, golds),
            "guarded": bleu_rouge(guard_txt, golds),
            "production": bleu_rouge(prod_txt, golds),
            "info_only": {"n": len(info_idx),
                          "retrieval": bleu_rouge([retr[k] for k in info_idx], [golds[k] for k in info_idx]),
                          "generator": bleu_rouge([gen[k] for k in info_idx], [golds[k] for k in info_idx]),
                          "guarded": bleu_rouge([guard_txt[k] for k in info_idx], [golds[k] for k in info_idx])},
            "retrieval_coverage": round(float(np.mean([r is not None for r in retrieved_raw])), 4),
        }
        stats = guarded.stats()
        report["guardrails"][variant] = {**stats, "info_checked": len(info_idx),
                                         "info_rejection_rate": round(info_rejected / len(info_idx), 4) if info_idx else 0.0}
        if variant == "predicted":
            for k in range(min(N_EXAMPLES, len(texts))):
                examples.append({"text": texts[k], "intent": gold_intents[k], "predicted": intents[k],
                                 "gold": golds[k], "retrieval": retr[k], "generator": gen[k],
                                 "accepted": outcomes[k].used, "reasons": outcomes[k].reasons})

