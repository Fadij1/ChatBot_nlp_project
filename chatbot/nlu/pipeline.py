"""NLU facade: one call turns a customer message into intent, entities and sentiment.

Course topic: NLP pipeline design — pre-processing -> intent classification
(with out-of-scope detection) -> entity / slot extraction -> sentiment, each
stage replaceable and failing gracefully. Spec §7.10 ``nlu/pipeline.py``.

* :meth:`NLU.load` — loads every component once and logs what it loaded:
  the :class:`Preprocessor`, the production intent classifier
  (``load_intent_classifier``: ``ensemble_gpu`` on the GPU profile, else the
  CPU ensemble), the :class:`EntityExtractor` (its slot tagger follows the
  profile) and the :class:`SentimentAnalyzer`. ``no_transformers=True``
  (``chat.py --no-transformers``) uses the CPU profile, the ``tfidf_svm``
  classifier with TF-IDF out-of-scope similarity, the BiLSTM tagger and the
  lexicon sentiment, so no Transformer is loaded.
* :meth:`NLU.parse` — :class:`NLUResult`. Special ``inform`` rule: when the
  dialogue waits for a slot (``expected_slot``), the message is short
  (<= 6 tokens) and holds a valid value for that slot, the intent becomes the
  internal pseudo-intent ``inform`` — unless the classifier is at least
  ``intent.switch_intent_confidence`` sure of a non-meta intent that differs
  from the dialogue's ``active_intent`` (the customer changed the subject).
  The classifier agreeing with the active intent ("ORD-100234" while
  cancelling an order) is not a change of subject. Every stage is wrapped: a failing stage
  is logged and replaced by a neutral result (rule R6).
* GPU inference integration (P-G5, spec §18.10). On the GPU profile every
  PyTorch model sits on CUDA and runs under ``torch.inference_mode()`` with
  bf16 autocast (see each component). :meth:`NLU.warm_up` runs throw-away
  turns at startup so the first real message is fast; :meth:`NLU.devices`
  and :func:`component_device` say where each model lives (``--debug``).
  CPU fallback: a CUDA failure while loading reloads the NLU on the CPU; a
  CUDA failure in a stage (``hw.with_cpu_fallback``) switches CUDA off for
  the process, moves every registered model to the CPU and retries the stage
  once, so the conversation goes on (rule R4).
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

INFORM = "inform"
SHORT_MESSAGE_TOKENS = 6
META_INTENTS = frozenset({"greeting", "goodbye", "thanks", "affirm", "deny", "out_of_scope"})
NO_TRANSFORMER_CLASSIFIER = "tfidf_svm"
WARM_UP_TEXT = "hello"
WARM_UP_SLOT_TEXT = "where is my order ORD-100234"


@dataclass
class NLUResult:
    text: str
    pre: Any
    intent: str
    confidence: float
    top_k: list[tuple[str, float]]
    is_oos: bool
    entities: dict[str, Any]
    invalid_entities: dict[str, str]
    sentiment: Any
    latency_ms: float
    classifier_intent: str = ""            # before the "inform" override
    overridden: bool = False
    errors: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Compact view for ``--debug`` and logs (values masked by the caller when needed)."""
        return {"intent": self.intent, "confidence": round(self.confidence, 3), "top3": self.top_k[:3],
                "is_oos": self.is_oos, "entities": {k: v.normalized for k, v in self.entities.items()},
                "invalid": self.invalid_entities, "frustration": getattr(self.sentiment, "frustration", None),
                "latency_ms": round(self.latency_ms, 1)}


class NLU:
    """All NLU components behind :meth:`parse` (see module docstring)."""

    def __init__(self, cfg: dict[str, Any], preprocessor: Any, classifier: Any, extractor: Any, sentiment: Any) -> None:
        self.cfg = cfg
        self.preprocessor = preprocessor
        self.classifier = classifier
        self.extractor = extractor
        self.sentiment = sentiment
        self.switch_confidence = float(cfg.get("intent", {}).get("switch_intent_confidence", 0.8))
        self.loaded: dict[str, str] = {}

    @classmethod
    def load(cls, models_dir: Any = None, cfg: dict[str, Any] | None = None, profile: str | None = None,
             no_transformers: bool = False) -> "NLU":
        from chatbot import hw
        from chatbot.config import load_config


        cfg = copy.deepcopy(cfg if cfg is not None else load_config())
        if models_dir is not None:
            cfg.setdefault("paths", {})["models"] = str(models_dir)
        if no_transformers:
            profile = "cpu"
            cfg.setdefault("hardware", {})["profile"] = "cpu"
            cfg.setdefault("intent", {})["production_model"] = NO_TRANSFORMER_CLASSIFIER
            cfg.setdefault("sentiment", {})["use_transformer"] = False
        elif profile:
            cfg.setdefault("hardware", {})["profile"] = profile
        t0 = time.perf_counter()
        try:
            nlu = cls._build(cfg, profile, no_transformers)
        except Exception as exc:  # noqa: BLE001 - a CUDA failure while loading: load again on the CPU (R4)
            if not hw.is_cuda_failure(exc) or not hw.disable_cuda(f"{type(exc).__name__}: {exc}"):
                raise
            logger.warning("Loading the NLU on CUDA failed (%s); loading it on the CPU", exc)
            hw.free_gpu()
            nlu = cls._build(cfg, profile, no_transformers)
        nlu.loaded["load_seconds"] = f"{time.perf_counter() - t0:.1f}"
        hw.register_for_cpu_fallback(nlu.classifier, nlu.extractor, nlu.sentiment, nlu.preprocessor)
        logger.info("NLU loaded: %s", nlu.loaded)
        return nlu

    @classmethod
    def _build(cls, cfg: dict[str, Any], profile: str | None, no_transformers: bool) -> "NLU":
        from chatbot.nlu.entity_extractor import EntityExtractor
        from chatbot.nlu.intent_ensemble import load_intent_classifier
        from chatbot.nlu.sentiment import SentimentAnalyzer
        from chatbot.preprocessing.preprocessor import Preprocessor

        pre = Preprocessor.from_config(cfg)
        clf = load_intent_classifier(cfg, profile)
        if no_transformers and getattr(clf, "sim", None) is not None:
            clf.sim.sbert_train = None          # out-of-scope similarity with TF-IDF, not SBERT
        extractor = EntityExtractor(cfg)
        sentiment = SentimentAnalyzer(cfg)
        nlu = cls(cfg, pre, clf, extractor, sentiment)
        tagger = extractor.tagger
        nlu.loaded = {"profile": cfg.get("hardware", {}).get("profile", "cpu"),
                      "intent": f"{getattr(clf, 'name', '?')} {list(getattr(clf, 'member_names', []))}",
                      "slot_tagger": getattr(tagger, "name", "none"),
                      "sentiment": sentiment.model_name if sentiment.load() else "lexicon"}
        return nlu

    # --- GPU inference integration (spec §18.10) -----------------------------------------------------
    def warm_up(self, text: str = WARM_UP_TEXT) -> float:
        """Throw-away parses at startup (a greeting, then a slot answer): CUDA kernels, cuBLAS handles and
        tokenizer caches get initialised. Returns the time taken in ms.

        The first real message is then as fast as the others. Never raises (R6).
        """
        t0 = time.perf_counter()
        try:
            self.parse(text)
            self.parse(WARM_UP_SLOT_TEXT, expected_slot="order_number")
        except Exception as exc:  # noqa: BLE001
            logger.warning("NLU warm-up failed (%s)", exc)
        ms = (time.perf_counter() - t0) * 1000.0
        self.loaded["warm_up_ms"] = f"{ms:.0f}"
        return ms

    def devices(self) -> dict[str, str]:
        """Where each NLU model lives (``cuda`` / ``cpu`` / ``-`` for models that are not PyTorch)."""
        return {"intent": component_device(self.classifier), "slot_tagger": component_device(self.extractor),
                "sentiment": component_device(self.sentiment)}

    # --- parsing ---------------------------------------------------------------------------------
    def parse(self, text: str, expected_slot: str | None = None, active_intent: str | None = None) -> NLUResult:
        from chatbot import hw

        t0 = time.perf_counter()
        text = text if isinstance(text, str) else ("" if text is None else str(text))
        errors: list[str] = []
        try:
            pre = hw.with_cpu_fallback(self.preprocessor.process, text)
        except Exception as exc:  # noqa: BLE001 - R6
            logger.exception("Preprocessing failed")
            errors.append(f"preprocess: {exc}")
            pre = None
        intent, conf, top_k, is_oos = "out_of_scope", 0.0, [], True
        try:
            pred = hw.with_cpu_fallback(self.classifier.predict_one, pre if pre is not None else text)
            intent, conf, top_k, is_oos = pred.intent, float(pred.confidence), list(pred.top_k), bool(pred.is_oos)
        except Exception as exc:  # noqa: BLE001 - R6
            logger.exception("Intent classification failed")
            errors.append(f"intent: {exc}")
        entities: dict[str, Any] = {}
        invalid: dict[str, str] = {}
        try:
            res = hw.with_cpu_fallback(self.extractor.extract_full, text, pre, expected_slot=expected_slot,
                                       intent=intent)
            entities = dict(res.entities)
            invalid = {i.slot: i.error for i in res.invalid_entities}
        except Exception as exc:  # noqa: BLE001 - R6
            logger.exception("Entity extraction failed")
            errors.append(f"entities: {exc}")
        try:
            sentiment = hw.with_cpu_fallback(self.sentiment.score, text)
        except Exception as exc:  # noqa: BLE001 - R6
            logger.exception("Sentiment failed")
            errors.append(f"sentiment: {exc}")
            from chatbot.nlu.sentiment import SentimentResult

            sentiment = SentimentResult(0.0, 0.0, 0.0, 0.0, 0.0, "error")

        classifier_intent = intent
        overridden = self._inform_override(text, expected_slot, entities, intent, conf, active_intent)
        if overridden:
            intent = INFORM
        return NLUResult(text, pre, intent, conf, top_k, is_oos and not overridden, entities, invalid, sentiment,
                         (time.perf_counter() - t0) * 1000.0, classifier_intent, overridden, errors)

    def classify(self, text: str) -> tuple[str, float]:
        """``(intent, confidence)`` of the classifier for ``text`` (out-of-scope included, no "inform" rule).

        Used by the response generator's guardrail 5 (``ResponseEngine.set_intent_classifier``).
        """
        from chatbot import hw

        pred = hw.with_cpu_fallback(lambda: self.classifier.predict_one(self.preprocessor.process(text)))
        return str(pred.intent), float(pred.confidence)

    def _inform_override(self, text: str, expected_slot: str | None, entities: dict[str, Any], intent: str,
                         confidence: float, active_intent: str | None = None) -> bool:
        """The ``inform`` rule of spec §7.10 (see module docstring)."""
        if not expected_slot or expected_slot not in entities:
            return False
        if len(text.split()) > SHORT_MESSAGE_TOKENS:
            return False
        switching = (intent not in META_INTENTS and intent != INFORM and intent != active_intent
                     and confidence >= self.switch_confidence)
        return not switching


def component_device(obj: Any, max_depth: int = 4) -> str:
    """The device(s) of the PyTorch models reachable from ``obj`` (``"cuda"``, ``"cpu"``, ``"cuda+cpu"``,
    ``"-"`` when it holds none, e.g. TF-IDF + SVM or the lexicon); loaded models only."""
    import torch

    found: set[str] = set()
    seen: set[int] = set()

    def visit(o: Any, depth: int) -> None:
        if o is None or id(o) in seen or depth > max_depth or isinstance(o, (str, bytes, int, float, bool)):
            return
        seen.add(id(o))
        if isinstance(o, torch.nn.Module):
            p = next(o.parameters(), None)
            if p is not None:
                found.add(p.device.type)
            return
        if isinstance(o, dict):
            items: Any = o.values()
        elif isinstance(o, (list, tuple)):
            items = o
        elif type(o).__module__.startswith("chatbot") and hasattr(o, "__dict__"):
            items = vars(o).values()
        else:
            return
        for v in items:
            visit(v, depth + 1)

    visit(obj, 0)
    return "+".join(sorted(found, reverse=True)) if found else "-"
