"""Sentiment and frustration scoring of customer messages.

Course topic: NLP applications — Sentiment analysis (a fine-tuned Transformer
classifier from Hugging Face, with a lexicon-based fallback) and hand-made
features (stemmed lexicon hits, ALL-CAPS ratio, exclamation marks) combined
into a frustration score. Spec §7.9.

* Primary: ``sentiment.hf_model`` (DistilBERT fine-tuned on SST-2, binary)
  on the CPU profile; on the GPU profile (P-G4, spec §18.9)
  ``gpu.sentiment.model`` = cardiffnlp twitter-roberta-base-sentiment-latest,
  3 classes (negative / neutral / positive), trained on informal tweets, so
  plain requests ("I want to cancel my order") fall in "neutral" instead of
  being forced to "negative" (:func:`sentiment_model_name`).
  ``neg_prob`` = P(negative). The model is called directly
  (``AutoModelForSequenceClassification`` + softmax): transformers 5 dropped
  the ``sentiment-analysis`` pipeline, and the label-name lookup works for
  both label sets.
* Fallback (``use_transformer`` false, ``--no-transformers``, or the model
  fails to load): ``neg_prob`` = the lexicon score.
* Messages with fewer than 3 alphabetic tokens ("ORD-100234", "yes") get
  ``neg_prob = 0``: short slot answers are not complaints.

Features of :class:`SentimentResult` (each in [0, 1]):

* ``lexicon``  = min(1, hits / 2); words of ``data/synthetic/frustration_lexicon.json``
  and its profanity stems match after Porter stemming, phrases ("still
  waiting", "fed up") as lower-cased substrings;
* ``caps_ratio`` = share of ALL-CAPS words among the purely alphabetic words
  of length >= 3 (so codes such as "ORD-100234" never look like shouting);
* ``exclaim`` = min(1, number of "!" / 3);
* ``frustration`` = sum of ``sentiment.frustration_weights`` x features, clipped to [0, 1].
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS: dict[str, float] = {"neg_prob": 0.6, "lexicon": 0.2, "caps": 0.1, "exclaim": 0.1}
MIN_ALPHA_TOKENS = 3
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


@dataclass
class SentimentResult:
    neg_prob: float
    lexicon: float
    caps_ratio: float
    exclaim: float
    frustration: float
    source: str = "lexicon"          # "transformer" | "lexicon" | "short"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@lru_cache(maxsize=1)
def _stemmer() -> Any:
    from nltk.stem import PorterStemmer

    return PorterStemmer()


def _stem(word: str) -> str:
    return _stemmer().stem(word.lower())


class FrustrationLexicon:
    """Stemmed words + profanity stems + phrases (see module docstring)."""

    def __init__(self, words: list[str], phrases: list[str], profanity_stems: list[str]) -> None:
        self.stems = {_stem(w) for w in words}
        self.profanity = [p.lower() for p in profanity_stems]
        self.phrases = [p.lower() for p in phrases]

    @classmethod
    def load(cls, cfg: dict[str, Any] | None = None) -> "FrustrationLexicon":
        from chatbot.config import get_path
        from chatbot.utils.io import read_json

        try:
            obj = read_json(get_path("synthetic", cfg) / "frustration_lexicon.json")
        except (OSError, ValueError) as exc:   # R6: a missing lexicon only weakens the score
            logger.warning("frustration_lexicon.json unavailable (%s); empty lexicon", exc)
            obj = {}
        return cls(list(obj.get("words", [])), list(obj.get("phrases", [])), list(obj.get("profanity_stems", [])))

    def hits(self, text: str) -> int:
        low = " ".join(text.lower().split())
        n = sum(1 for p in self.phrases if p in low)
        for w in _WORD_RE.findall(text):
            s = _stem(w)
            if s in self.stems or any(w.lower().startswith(p) for p in self.profanity):
                n += 1
        return n

    def score(self, text: str) -> float:
        return min(1.0, self.hits(text) / 2.0)


def sentiment_model_name(cfg: dict[str, Any]) -> str:
    """``gpu.sentiment.model`` on the GPU profile with CUDA, else ``sentiment.hf_model``."""
    from chatbot.hw import cuda_available

    cpu_model = cfg.get("sentiment", {}).get("hf_model", "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
    gpu_model = cfg.get("gpu", {}).get("sentiment", {}).get("model")
    if gpu_model and cfg.get("hardware", {}).get("profile") == "gpu" and cuda_available():
        return str(gpu_model)
    return str(cpu_model)


def caps_ratio(text: str) -> float:
    """Share of ALL-CAPS words; codes such as "ORD-100234" or "SN-AB12CD34EF" are not words."""
    words = [w for w in (t.strip(".,;:!?\"'()[]") for t in text.split()) if len(w) >= 3 and w.isalpha()]
    if not words:
        return 0.0
    return min(1.0, sum(1 for w in words if w.isupper()) / len(words))


def exclaim_score(text: str) -> float:
    return min(1.0, text.count("!") / 3.0)


def alpha_tokens(text: str) -> int:
    """Whitespace tokens that are words (letters, apostrophes, hyphens): "sara@gmail.com" and "ORD-100234" are not."""
    return sum(1 for t in (w.strip(".,;:!?\"()[]") for w in text.split()) if t and t.replace("'", "").replace("-", "").isalpha())


class SentimentAnalyzer:
    """Transformer negative probability (or lexicon fallback) + frustration features."""

    def __init__(self, cfg: dict[str, Any] | None = None, use_transformer: bool | None = None,
                 model_name: str | None = None, lexicon: FrustrationLexicon | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        sc = cfg.get("sentiment", {})
        self.use_transformer = bool(sc.get("use_transformer", True)) if use_transformer is None else use_transformer
        self.model_name = model_name or sentiment_model_name(cfg)
        self.weights = {**DEFAULT_WEIGHTS, **sc.get("frustration_weights", {})}
        self.lexicon = lexicon if lexicon is not None else FrustrationLexicon.load(cfg)
        self._model: Any = None
        self._tokenizer: Any = None
        self._neg_index: int | None = None
        self._device: Any = None
        self.available: bool | None = None if self.use_transformer else False

    # --- transformer ---------------------------------------------------------------------------
    def load(self) -> bool:
        """Load the classifier once; False (lexicon fallback) when disabled or unavailable (R6)."""
        if self.available is not None:
            return self.available
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            from chatbot.hw import get_device
            from chatbot.nlu.intent_hf import from_pretrained

            self._device = get_device(self.cfg)
            self._tokenizer = from_pretrained(AutoTokenizer, self.model_name)
            self._model = from_pretrained(AutoModelForSequenceClassification, self.model_name).to(self._device).eval()
            labels = {int(i): str(lab).lower() for i, lab in self._model.config.id2label.items()}
            neg = [i for i, lab in labels.items() if lab.startswith("neg") or lab == "label_0"]
            if not neg:
                raise ValueError(f"no negative label in {labels}")
            self._neg_index = neg[0]
            self.available = True
            logger.info("Sentiment model %s loaded on %s (negative = %s)", self.model_name, self._device, labels[neg[0]])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Sentiment model %s unavailable (%s): lexicon fallback", self.model_name, exc)
            self.available = False
        return self.available

    def transformer_neg_prob(self, text: str) -> float:
        import torch

        enc = self._tokenizer(text, truncation=True, max_length=128, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            probs = torch.softmax(self._model(**enc).logits.float(), dim=-1)[0]
        return float(probs[self._neg_index])

    # --- scoring --------------------------------------------------------------------------------
    def score(self, text: str) -> SentimentResult:
        text = text or ""
        lex = self.lexicon.score(text)
        caps = caps_ratio(text)
        excl = exclaim_score(text)
        if alpha_tokens(text) < MIN_ALPHA_TOKENS:
            neg, source = 0.0, "short"
        elif self.load():
            try:
                from chatbot.hw import with_cpu_fallback

                neg, source = with_cpu_fallback(self.transformer_neg_prob, text), "transformer"
            except Exception as exc:  # noqa: BLE001 - a failing model must not break the turn (R6)
                logger.warning("Sentiment model failed (%s); lexicon score used", exc)
                neg, source = lex, "lexicon"
        else:
            neg, source = lex, "lexicon"
        w = self.weights
        frustration = w["neg_prob"] * neg + w["lexicon"] * lex + w["caps"] * caps + w["exclaim"] * excl
        return SentimentResult(round(neg, 4), round(lex, 4), round(caps, 4), round(excl, 4),
                               round(min(1.0, max(0.0, frustration)), 4), source)
