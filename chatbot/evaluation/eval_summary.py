"""E7 — handoff summaries: extractive vs abstractive (DistilBART), ROUGE-1/2/L.

Course topic: Summarization evaluation — ROUGE-N (n-gram recall-oriented
overlap) and ROUGE-L (longest common subsequence) F1 against human-written
reference summaries (spec §9 E7 and the GPU addition "extractive vs
DistilBART abstractive").

Protocol (:func:`run_e7`): the 20 reference summaries of
``data/eval/handoff_summaries_ref.json`` (one per handed-off dialogue of
``dialogues_eval.json``). Until the dialogue manager exists (P8), a
dialogue's transcript is its scripted USER turns; the collected slots are
extracted from those turns by the production :class:`EntityExtractor`
(customer identity slots excluded: the summary is about the issue) and the
turn frustration comes from the :class:`SentimentAnalyzer`. Systems:
``extractive`` (k = ``handoff.summary_sentences``), ``abstractive``
(production settings: min length capped at the input length) and
``abstractive_fixed_min`` (the spec's fixed ``min_length`` 30). Nothing is
fitted or tuned on these references.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

logger = logging.getLogger(__name__)

E7_FILE = "summary_eval.json"
IDENTITY_SLOTS = frozenset({"customer_name", "email", "phone"})


def load_references(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """(dialogues that have a reference, dialogue id -> reference summary)."""
    from chatbot.config import get_path
    from chatbot.utils.io import read_json

    refs = {r["dialogue_id"]: r["reference"] for r in read_json(get_path("eval", cfg) / "handoff_summaries_ref.json")["summaries"]}
    dialogues = [d for d in read_json(get_path("eval", cfg) / "dialogues_eval.json")["dialogues"] if d["id"] in refs]
    return dialogues, refs


def collect_slots(turns: list[str], extractor: Any) -> dict[str, str]:
    """Issue slots found in the user turns (later turns win); identity slots left out."""
    slots: dict[str, str] = {}
    for t in turns:
        try:
            for name, ent in extractor.extract(t).items():
                if name not in IDENTITY_SLOTS:
                    slots[name] = str(ent.normalized)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Entity extraction failed on an E7 turn (%s)", exc)
    return slots


def rouge_scores(predictions: list[str], references: list[str]) -> dict[str, float]:
    from chatbot.evaluation.eval_response import bleu_rouge

    out = bleu_rouge(predictions, references)
    return {k: out[k] for k in ("rouge1", "rouge2", "rougeL")}


def run_e7(cfg: dict[str, Any], extractor: Any = None, sentiment: Any = None) -> dict[str, Any]:
    """The E7 report; writes ``reports/summary_eval.json``."""
    from chatbot.config import get_path
    from chatbot.handoff.summarizer import AbstractiveSummarizer, ExtractiveSummarizer
    from chatbot.nlu.entity_extractor import EntityExtractor
    from chatbot.nlu.sentiment import SentimentAnalyzer
    from chatbot.utils.io import write_json

    dialogues, refs = load_references(cfg)
    extractor = extractor if extractor is not None else EntityExtractor(cfg)
    sentiment = sentiment if sentiment is not None else SentimentAnalyzer(cfg)
    ext = ExtractiveSummarizer(cfg, sentiment=sentiment)
    abstractive = AbstractiveSummarizer(cfg)
    fixed_cfg = copy.deepcopy(cfg)
    fixed_cfg.setdefault("gpu", {}).setdefault("summarizer", {})["cap_min_length_to_input"] = False
    fixed = AbstractiveSummarizer(fixed_cfg)
    rows = []
    for d in dialogues:
        transcript = [{"sender": "user", "text": t} for t in d["turns"]]
        slots = collect_slots(d["turns"], extractor)
        rows.append({"dialogue_id": d["id"], "slots": slots, "reference": refs[d["id"]],
                     "extractive": ext.summarize(transcript, slots),
                     "abstractive": abstractive.summarize(transcript, slots)})
    abstractive.unload()
    for r, d in zip(rows, dialogues):
        r["abstractive_fixed_min"] = fixed.summarize([{"sender": "user", "text": t} for t in d["turns"]], r["slots"])
    fixed.unload()
    references = [r["reference"] for r in rows]
    systems = {name: rouge_scores([r[name] for r in rows], references)
               for name in ("extractive", "abstractive", "abstractive_fixed_min")}
    report = {"n": len(rows), "systems": systems,
              "summarizer": {**abstractive.hp, "device": str(abstractive.device)},
              "empty_summaries": {name: sum(1 for r in rows if not r[name]) for name in systems},
              "rows": rows}
    write_json(get_path("reports", cfg) / E7_FILE, report)
    return report
