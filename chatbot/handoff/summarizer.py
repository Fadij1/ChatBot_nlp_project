"""Handoff summaries: extractive (TF-IDF sentence scoring) and abstractive (DistilBART).

Course topic: Summarization — extractive (select the most informative
sentences, scored with TF-IDF weights and task features) vs abstractive (a
pre-trained encoder-decoder, DistilBART fine-tuned on CNN/DailyMail, writes
new sentences); both evaluated with ROUGE-1/2/L (E7). Spec §7.12
``summarizer.py`` and §18.9.

A transcript is a list of turns ``{"sender": "user" | "bot" | "agent" |
"system", "text": str, "frustration": float (optional)}`` (``"role"`` is
accepted for ``"sender"``, as in :class:`DialogueState`); a plain string is
taken as a user turn. Only USER turns are summarized.

* :func:`summarize` (extractive, every profile): the user turns are split
  into sentences (NLTK ``sent_tokenize``); pure slot answers shorter than 3
  tokens ("Sara Ali", "skip", "ORD-100234") and "/commands" are ignored.
  ``score = mean TF-IDF weight of the sentence's content lemmas`` (IDF fitted
  on the TRAIN utterances, ``data/processed/pre_train.pkl``; divided by the
  largest IDF so it lies in [0, 1]; an unseen lemma gets the largest IDF)
  ``+ 0.3`` if it contains a slot value or a regex entity ``+ 0.2 x the
  turn's frustration + 0.1`` for the first user request. The top k (default
  ``handoff.summary_sentences`` = 3) are returned in chronological order
  (a sentence without end punctuation gets a full stop when joined).
* :func:`summarize_abstractive` (GPU profile, lazy-loaded): input = the same
  user turns as "Customer said: ..." lines plus one line of collected slots
  written as words (:func:`slots_sentence`), truncated to 1024 tokens; beam search with ``gpu.summarizer`` settings
  (min 30 / max 90 tokens, 4 beams) on ``gpu.summarizer.device`` (CUDA, or
  the CPU when VRAM is tight or CUDA fails). ``min_length`` is capped at the
  input length (``cap_min_length_to_input``, default on): a 10-token request
  forced to 30 tokens makes the model invent content. The ticket shows BOTH
  summaries: "Auto summary" (abstractive) and "Key customer sentences"
  (extractive), so an agent can trust the quotes if the abstractive one is
  imperfect. transformers 5 removed the ``summarization`` pipeline, so the
  model is called directly (``AutoModelForSeq2SeqLM.generate``).

* :func:`build_ticket_summary` (P8) — what the agent sees first: a
  structured header (customer and whether the e-mail matched an account;
  main intent with its confidence, priority and escalation reason; the
  collected details, free text quoted; the frustration trend) followed by
  "Auto summary" (abstractive, when enabled) and "Key customer sentences"
  (extractive)::

      Customer: Sara Ali <sara.ali@gmail.com> (+201012345678) | verified
      Main issue: payment_issue (conf 0.93) | Priority: HIGH | Reason: frustration
      Details: order_number=ORD-100045; payment_method=credit card; issue_description='charged twice'
      Sentiment: frustration rising 0.20 -> 0.80
      Auto summary: ...
      Key customer sentences: ...
"""

from __future__ import annotations

import logging
import re
import threading
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

MIN_SENTENCE_TOKENS = 3
SLOT_BONUS = 0.3
FRUSTRATION_WEIGHT = 0.2
FIRST_REQUEST_BONUS = 0.1
MAX_INPUT_TOKENS = 1024
SUMMARIZER_DEFAULTS: dict[str, Any] = {"model": "sshleifer/distilbart-cnn-12-6", "min_length": 30, "max_length": 90,
                                       "num_beams": 4, "device": "cuda"}


# --- transcript helpers -----------------------------------------------------------------------------

def _turns(transcript: Iterable[Any]) -> list[dict[str, Any]]:
    out = []
    for t in transcript or []:
        if isinstance(t, str):
            out.append({"sender": "user", "text": t})
        elif isinstance(t, Mapping):
            turn = dict(t)
            if "sender" not in turn and "role" in turn:      # DialogueState transcripts use "role"
                turn["sender"] = turn["role"]
            out.append(turn)
    return out


def user_turns(transcript: Iterable[Any]) -> list[dict[str, Any]]:
    """User turns worth summarizing: at least 3 tokens and not a "/command"."""
    keep = []
    for t in _turns(transcript):
        text = " ".join(str(t.get("text", "")).split())
        if str(t.get("sender", "user")).lower() not in ("user", "customer") or not text or text.startswith("/"):
            continue
        if len(text.split()) < MIN_SENTENCE_TOKENS:
            continue
        keep.append({**t, "text": text})
    return keep


def format_slots(slots: Mapping[str, Any] | None) -> str:
    """``"order_number=ORD-1; city=Cairo"`` (normalized values; for logs and ticket headers)."""
    items = [(k, v) for k, v in sorted((slots or {}).items()) if v not in (None, "")]
    return "; ".join(f"{k}={getattr(v, 'normalized', v)}" for k, v in items)


def slots_sentence(slots: Mapping[str, Any] | None) -> str:
    """The collected slots as plain text ("Order number: ORD-100045. Payment method: credit card.").

    A summarizer trained on news copies its input, so the line is written as
    words, not as ``order_number=...`` code.
    """
    items = [(k, v) for k, v in sorted((slots or {}).items()) if v not in (None, "")]
    return " ".join(f"{k.replace('_', ' ').capitalize()}: {getattr(v, 'normalized', v)}." for k, v in items)


def split_user_sentences(text: str) -> list[str]:
    """Sentences of a user turn; a pure-punctuation piece ("!" of "!!!") is glued back to the previous one."""
    from chatbot.qa.kb_docs import split_sentences

    out: list[str] = []
    for sent in split_sentences(text):
        if out and not any(ch.isalnum() for ch in sent):
            out[-1] += sent
        else:
            out.append(sent)
    return out


# --- extractive -------------------------------------------------------------------------------------

class _IdfModel:
    """IDF of content lemmas over the TRAIN utterances (fit once, cached)."""

    def __init__(self, idf: dict[str, float]) -> None:
        self.idf = idf
        self.max_idf = max(idf.values()) if idf else 1.0

    @classmethod
    def fit(cls, docs: Sequence[Sequence[str]]) -> "_IdfModel":
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(analyzer=lambda toks: toks, lowercase=False, norm=None, smooth_idf=True)
        vec.fit([list(d) for d in docs])
        return cls(dict(zip(vec.get_feature_names_out(), vec.idf_.tolist())))

    def mean_weight(self, lemmas: Sequence[str]) -> float:
        """Mean TF-IDF weight (tf = 1 per occurrence) of the lemmas, divided by the largest IDF."""
        if not lemmas:
            return 0.0
        return float(sum(self.idf.get(lem, self.max_idf) for lem in lemmas) / len(lemmas) / self.max_idf)


def _content(pre: Any) -> list[str]:
    return [t for t in getattr(pre, "content_tokens", []) if not t.startswith("__")]


@lru_cache(maxsize=2)
def _idf_model(processed_dir: str) -> _IdfModel:
    import pickle
    from pathlib import Path

    path = Path(processed_dir) / "pre_train.pkl"
    with path.open("rb") as fh:
        data = pickle.load(fh)
    model = _IdfModel.fit([_content(p) for p in data["pre"]])
    logger.info("Summarizer IDF fitted on %d TRAIN utterances (%d lemmas)", len(data["pre"]), len(model.idf))
    return model


@lru_cache(maxsize=1)
def _preprocessor() -> Any:
    from chatbot.preprocessing.preprocessor import Preprocessor

    return Preprocessor.from_config()


class ExtractiveSummarizer:
    """The sentence scorer of :func:`summarize` (see module docstring)."""

    def __init__(self, cfg: dict[str, Any] | None = None, preprocessor: Any = None, idf: _IdfModel | None = None,
                 sentiment: Any = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self.k = int(cfg.get("handoff", {}).get("summary_sentences", 3))
        self._pre = preprocessor
        self._idf = idf
        self.sentiment = sentiment

    @property
    def preprocessor(self) -> Any:
        if self._pre is None:
            self._pre = _preprocessor()
        return self._pre

    @property
    def idf(self) -> _IdfModel:
        if self._idf is None:
            from chatbot.config import get_path

            self._idf = _idf_model(str(get_path("processed", self.cfg)))
        return self._idf

    def lemmas(self, sentence: str) -> list[str]:
        try:
            return _content(self.preprocessor.process(sentence))
        except Exception as exc:  # noqa: BLE001 - plain lower-cased words instead (R6)
            logger.warning("Preprocessing failed in the summarizer (%s)", exc)
            return re.findall(r"[a-z]+", sentence.lower())

    @staticmethod
    def has_slot_or_entity(sentence: str, slot_values: Sequence[str]) -> bool:
        low = sentence.lower()
        if any(v and v.lower() in low for v in slot_values):
            return True
        from chatbot.nlu.regex_entities import extract_regex_entities

        try:
            return bool(extract_regex_entities(sentence))
        except Exception:  # noqa: BLE001
            return False

    def _frustration(self, turn: Mapping[str, Any]) -> float:
        if turn.get("frustration") is not None:
            return float(turn["frustration"])
        if self.sentiment is not None:
            try:
                return float(self.sentiment.score(str(turn.get("text", ""))).frustration)
            except Exception:  # noqa: BLE001
                return 0.0
        return 0.0

    def scored_sentences(self, transcript: Iterable[Any], slots: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        """Every candidate sentence with its score parts, in chronological order."""
        values = [str(getattr(v, "normalized", v)) for v in (slots or {}).values() if v not in (None, "")]
        values += [str(getattr(v, "value", "")) for v in (slots or {}).values() if getattr(v, "value", None)]
        rows: list[dict[str, Any]] = []
        for turn in user_turns(transcript):
            frustration = self._frustration(turn)
            for sent in split_user_sentences(turn["text"]):
                if len(sent.split()) < MIN_SENTENCE_TOKENS:
                    continue
                tfidf = self.idf.mean_weight(self.lemmas(sent))
                slot = SLOT_BONUS if self.has_slot_or_entity(sent, values) else 0.0
                first = FIRST_REQUEST_BONUS if not rows else 0.0
                rows.append({"sentence": sent, "position": len(rows), "tfidf": round(tfidf, 4), "slot": slot,
                             "frustration": round(frustration, 4), "first": first,
                             "score": round(tfidf + slot + FRUSTRATION_WEIGHT * frustration + first, 4)})
        return rows

    def summarize(self, transcript: Iterable[Any], slots: Mapping[str, Any] | None = None, k: int | None = None) -> str:
        rows = self.scored_sentences(transcript, slots)
        k = self.k if k is None else int(k)
        top = sorted(rows, key=lambda r: (-r["score"], r["position"]))[:k]
        return " ".join(_end_sentence(r["sentence"]) for r in sorted(top, key=lambda r: r["position"]))


def _end_sentence(sentence: str) -> str:
    """A full stop for a quoted sentence without end punctuation, so joined quotes stay readable."""
    return sentence if re.search(r"[.!?]['\")]*$", sentence) else sentence + "."


_EXTRACTIVE: dict[int, ExtractiveSummarizer] = {}


def summarize(transcript: Iterable[Any], slots: Mapping[str, Any] | None = None, k: int | None = None,
              cfg: dict[str, Any] | None = None, sentiment: Any = None) -> str:
    """Extractive summary: the k best user sentences in chronological order ("" when there are none)."""
    key = id(cfg)
    if key not in _EXTRACTIVE:
        _EXTRACTIVE[key] = ExtractiveSummarizer(cfg)
    s = _EXTRACTIVE[key]
    s.sentiment = sentiment if sentiment is not None else s.sentiment
    return s.summarize(transcript, slots, k)


# --- abstractive ------------------------------------------------------------------------------------

def abstractive_input(transcript: Iterable[Any], slots: Mapping[str, Any] | None = None) -> str:
    """"Customer said: ..." per kept user turn + one line of collected slots."""
    lines = [f"Customer said: {t['text']}" for t in user_turns(transcript)]
    details = slots_sentence(slots)
    if lines and details:
        lines.append(details)
    return "\n".join(lines)


class AbstractiveSummarizer:
    """DistilBART-CNN, lazy-loaded on first use, CPU fallback (see module docstring)."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self.hp = {**SUMMARIZER_DEFAULTS, **cfg.get("gpu", {}).get("summarizer", {})}
        self._model: Any = None
        self._tokenizer: Any = None
        self.device: Any = None
        self.available: bool | None = None
        self._lock = threading.Lock()

    def _target_device(self) -> Any:
        import torch

        from chatbot import hw

        want = str(self.hp.get("device", "cuda")).lower()
        if want == "cpu" or not hw.cuda_available() or self.cfg.get("hardware", {}).get("device") == "cpu":
            return torch.device("cpu")
        return torch.device("cuda")

    def load(self) -> bool:
        with self._lock:
            if self.available is not None:
                return self.available
            try:
                import torch
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                from chatbot.nlu.intent_hf import from_pretrained

                self.device = self._target_device()
                self._tokenizer = from_pretrained(AutoTokenizer, self.hp["model"])
                dtype = torch.float16 if self.device.type == "cuda" else torch.float32
                model = from_pretrained(AutoModelForSeq2SeqLM, self.hp["model"], dtype=dtype)
                try:
                    self._model = model.to(self.device).eval()
                except Exception as exc:  # noqa: BLE001 - CUDA failure / OOM -> CPU (R4)
                    logger.warning("Summarizer on %s failed (%s); using the CPU", self.device, exc)
                    self.device = torch.device("cpu")
                    self._model = model.float().to(self.device).eval()
                self.available = True
                logger.info("Abstractive summarizer %s loaded on %s", self.hp["model"], self.device)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Abstractive summarizer unavailable (%s)", exc)
                self.available = False
            return self.available

    def summarize(self, transcript: Iterable[Any], slots: Mapping[str, Any] | None = None) -> str:
        """The abstractive summary, or "" when there is nothing to summarize or the model is unavailable."""
        import torch

        text = abstractive_input(transcript, slots)
        if not text or not self.load():
            return ""
        enc = self._tokenizer(text, max_length=MAX_INPUT_TOKENS, truncation=True, return_tensors="pt").to(self.device)
        min_len = int(self.hp["min_length"])
        if self.hp.get("cap_min_length_to_input", True):     # never force a summary longer than its source
            min_len = min(min_len, int(enc["input_ids"].shape[1]))
        kwargs = {"num_beams": int(self.hp["num_beams"]), "min_length": min_len,
                  "max_length": int(self.hp["max_length"]), "early_stopping": True,
                  "no_repeat_ngram_size": int(self.hp.get("no_repeat_ngram_size", 3))}
        try:
            with torch.inference_mode():
                ids = self._model.generate(**enc, **kwargs)
        except Exception as exc:  # noqa: BLE001 - e.g. CUDA OOM: retry once on the CPU (R4)
            if self.device.type != "cuda":
                raise
            logger.warning("Abstractive summary on CUDA failed (%s); moving the model to the CPU", exc)
            self.device = torch.device("cpu")
            self._model = self._model.float().to(self.device)
            with torch.inference_mode():
                ids = self._model.generate(**enc.to(self.device), **kwargs)
        out = self._tokenizer.decode(ids[0], skip_special_tokens=True)
        return " ".join(out.split())

    def unload(self) -> None:
        if self._model is not None:
            from chatbot.hw import free_gpu

            self._model = None
            self.available = None
            free_gpu()


_ABSTRACTIVE: dict[int, AbstractiveSummarizer] = {}


def summarize_abstractive(transcript: Iterable[Any], slots: Mapping[str, Any] | None = None,
                          cfg: dict[str, Any] | None = None) -> str:
    """DistilBART summary of the user turns (lazy model, CPU fallback); "" if unavailable."""
    key = id(cfg)
    if key not in _ABSTRACTIVE:
        _ABSTRACTIVE[key] = AbstractiveSummarizer(cfg)
    try:
        return _ABSTRACTIVE[key].summarize(transcript, slots)
    except Exception as exc:  # noqa: BLE001 - the extractive summary is always there (R6)
        logger.warning("Abstractive summary failed (%s)", exc)
        return ""


# --- ticket summary (P8) ----------------------------------------------------------------------------

TREND_MIN_CHANGE = 0.1


def _customer_line(customer: Mapping[str, Any]) -> str:
    name = customer.get("customer_name") or "unknown customer"
    parts = [str(name)]
    if customer.get("email"):
        parts.append(f"<{customer['email']}>")
    if customer.get("phone"):
        parts.append(f"({customer['phone']})")
    return f"Customer: {' '.join(parts)} | {'verified' if customer.get('verified') else 'not verified'}"


def _details_line(slots: Mapping[str, Any], free_text: Iterable[str]) -> str:
    free = set(free_text)
    items = [(k, getattr(v, "normalized", v)) for k, v in sorted((slots or {}).items()) if v not in (None, "")]
    if not items:
        return "Details: none collected"
    return "Details: " + "; ".join(f"{k}='{v}'" if k in free else f"{k}={v}" for k, v in items)


def frustration_trend(history: Sequence[float]) -> str:
    """"frustration rising 0.20 -> 0.80" / "falling ..." / "steady at 0.30" / "no data"."""
    h = [float(x) for x in history or []]
    if not h:
        return "no data"
    first, last, peak = h[0], h[-1], max(h)
    if len(h) == 1 or abs(last - first) < TREND_MIN_CHANGE:
        text = f"frustration steady at {last:.2f}"
    else:
        text = f"frustration {'rising' if last > first else 'falling'} {first:.2f} -> {last:.2f}"
    return text + (f" (peak {peak:.2f})" if peak - max(first, last) >= TREND_MIN_CHANGE else "")


def _main_intent(state: Any) -> tuple[str, float | None]:
    intent = getattr(state, "active_intent", None) or (getattr(state, "context", {}) or {}).get("last_intent")
    if not intent:
        return "unclear (no request recognised)", None
    conf = None
    for name, c in reversed(list(getattr(state, "intent_history", []) or [])):
        if name == intent:
            conf = float(c)
            break
    if conf is None and getattr(state, "active_confidence", 0.0):
        conf = float(state.active_confidence)
    return str(intent), conf


def build_ticket_summary(state: Any, abstractive: bool = False, cfg: dict[str, Any] | None = None,
                         extractive: Any = None, k: int | None = None) -> str:
    """The agent-facing ticket summary of a :class:`DialogueState` (see module docstring).

    ``abstractive=True`` adds the DistilBART "Auto summary" (skipped when the model is unavailable);
    ``extractive`` replaces :func:`summarize` (a callable ``(transcript, slots, k) -> str``, for tests).
    """
    transcript = list(getattr(state, "transcript", []) or [])
    slots = dict(getattr(state, "slots", {}) or {})
    intent, conf = _main_intent(state)
    priority = str(getattr(state, "escalation_priority", None) or "n/a").upper()
    reason = getattr(state, "escalation_reason", None) or "n/a"
    conf_text = f" (conf {conf:.2f})" if conf is not None else ""
    try:
        from chatbot.dialogue.schema import DialogueSchema

        schema = DialogueSchema.load()
        free_text = [s for s in schema.slots if schema.is_free_text(s)]
    except Exception:  # noqa: BLE001 - the header is still useful without quoting
        free_text = []
    lines = [_customer_line(getattr(state, "customer", {}) or {}),
             f"Main issue: {intent}{conf_text} | Priority: {priority} | Reason: {reason}",
             _details_line(slots, free_text),
             f"Sentiment: {frustration_trend(getattr(state, 'frustration_history', []))}"]
    if abstractive:
        auto = summarize_abstractive(transcript, slots, cfg)
        if auto:
            lines.append(f"Auto summary: {auto}")
    try:
        extract = (extractive or (lambda t, s, n: summarize(t, s, n, cfg=cfg)))(transcript, slots, k)
    except Exception as exc:  # noqa: BLE001 - never block a handoff on the summary (R6)
        logger.warning("Extractive summary failed (%s)", exc)
        extract = ""
    lines.append(f"Key customer sentences: {extract or '(none)'}")
    return "\n".join(lines)
