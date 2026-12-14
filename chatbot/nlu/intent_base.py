"""Common interface of every intent classifier, plus the data container it trains on.

Course topic: NLP with Machine Learning — text classification as supervised
learning: a model maps a pre-processed utterance to a probability distribution
over the intent labels (``predict_proba``), so different families (TF-IDF + LR,
word2vec + LR, RNNs, transformers) can be compared and soft-voted.

* :class:`IntentData` — the pre-processed utterances of one split and their
  gold labels (loaded from ``data/processed/pre_<split>.pkl``).
* :class:`IntentModel` — abstract base class (spec §7.5): ``fit``,
  ``predict_proba``, ``predict``, ``save``, ``load``.
* :func:`load_intent_model` — loads any saved model by its directory, using
  the ``meta.json`` written by :meth:`IntentModel.save`.
"""

from __future__ import annotations

import importlib
import logging
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np

from chatbot.utils.io import ensure_dir, read_json, write_json

logger = logging.getLogger(__name__)

META_FILE = "meta.json"

# model name -> "module:Class" (imported lazily, so loading TF-IDF never imports torch models)
MODEL_CLASSES: dict[str, str] = {
    "nb": "chatbot.nlu.intent_classical:ClassicalIntentModel",
    "tfidf_lr": "chatbot.nlu.intent_classical:ClassicalIntentModel",
    "tfidf_svm": "chatbot.nlu.intent_classical:ClassicalIntentModel",
    "w2v_lr": "chatbot.nlu.intent_w2v:W2VIntentModel",
    "simple_rnn": "chatbot.nlu.intent_rnn:RNNIntentModel",
    "bigru": "chatbot.nlu.intent_rnn:RNNIntentModel",
    "sbert_lr": "chatbot.nlu.intent_transformer:SBERTIntentModel",
    "distilbert": "chatbot.nlu.intent_transformer:DistilBERTIntentModel",
    "ensemble": "chatbot.nlu.intent_ensemble:EnsembleIntentModel",
    # GPU profile (P-G1, spec §18.5)
    "bigru_gpu": "chatbot.nlu.intent_rnn:RNNIntentModel",
    "roberta": "chatbot.nlu.intent_hf:HFIntentModel",
    "deberta": "chatbot.nlu.intent_hf:HFIntentModel",
    "joint": "chatbot.nlu.joint_model:JointIntentModel",
    "ensemble_gpu": "chatbot.nlu.intent_ensemble:EnsembleIntentModel",
}


@dataclass
class IntentData:
    """Pre-processed utterances of one split and their gold intents."""

    pre: list[Any]                       # list[PreprocessedText]
    labels: list[str]
    texts: list[str] = field(default_factory=list)
    split: str = ""

    def __post_init__(self) -> None:
        if len(self.pre) != len(self.labels):
            raise ValueError(f"{len(self.pre)} utterances but {len(self.labels)} labels")
        if not self.texts:
            self.texts = [getattr(p, "raw", "") for p in self.pre]

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, idx: Sequence[int]) -> "IntentData":
        return IntentData([self.pre[i] for i in idx], [self.labels[i] for i in idx],
                          [self.texts[i] for i in idx], self.split)


def load_split(split: str, cfg: dict[str, Any] | None = None) -> IntentData:
    """Load ``data/processed/pre_<split>.pkl`` (written by ``train_all.py --only preprocess``).

    Raises:
        FileNotFoundError: with the command that creates the file.
    """
    from chatbot.config import get_path, load_config

    cfg = cfg if cfg is not None else load_config()
    path = get_path("processed", cfg) / f"pre_{split}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python scripts/train_all.py --only preprocess")
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    return IntentData(list(data["pre"]), [str(y) for y in data["intents"]], [str(t) for t in data["texts"]], split)


class IntentModel(ABC):
    """Abstract intent classifier (spec §7.5).

    Subclasses set ``name`` and ``labels`` and implement :meth:`fit`,
    :meth:`predict_proba`, :meth:`_save` and :meth:`_load`. Column ``j`` of
    ``predict_proba`` is the probability of ``labels[j]``.
    """

    name: str = "base"
    family: ClassVar[str] = "base"

    def __init__(self, name: str | None = None, cfg: dict[str, Any] | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        if name is not None:
            self.name = name
        self.labels: list[str] = []
        self.train_info: dict[str, Any] = {}

    # --- API ---------------------------------------------------------------------
    @abstractmethod
    def fit(self, train: IntentData, val: IntentData) -> "IntentModel":
        """Train on ``train``; ``val`` is used only for model selection / early stopping."""

    @abstractmethod
    def predict_proba(self, pre: Sequence[Any]) -> np.ndarray:
        """Probabilities, shape [n, len(labels)], rows sum to 1."""

    def predict(self, pre: Sequence[Any]) -> list[str]:
        if len(pre) == 0:
            return []
        proba = self.predict_proba(pre)
        return [self.labels[i] for i in proba.argmax(axis=1)]

    @property
    def is_fitted(self) -> bool:
        return bool(self.labels)

    # --- persistence -------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        """Save the model to ``directory`` (``meta.json`` + model-specific files)."""
        directory = ensure_dir(directory)
        self._save(directory)
        write_json(directory / META_FILE, {"name": self.name, "family": self.family, "class": MODEL_CLASSES.get(self.name, ""),
                                            "labels": self.labels, "train_info": self.train_info})
        return directory

    @classmethod
    def load(cls, directory: str | Path, cfg: dict[str, Any] | None = None) -> "IntentModel":
        directory = Path(directory)
        meta = read_json(directory / META_FILE)
        model = cls(name=meta["name"], cfg=cfg)
        model.labels = list(meta["labels"])
        model.train_info = dict(meta.get("train_info", {}))
        model._load(directory)
        return model

    @abstractmethod
    def _save(self, directory: Path) -> None: ...

    @abstractmethod
    def _load(self, directory: Path) -> None: ...


def _resolve_class(spec: str) -> type[IntentModel]:
    module, cls_name = spec.split(":")
    return getattr(importlib.import_module(module), cls_name)


def model_class(name: str) -> type[IntentModel]:
    if name not in MODEL_CLASSES:
        raise KeyError(f"Unknown intent model {name!r}; known: {sorted(MODEL_CLASSES)}")
    return _resolve_class(MODEL_CLASSES[name])


def create_intent_model(name: str, cfg: dict[str, Any] | None = None) -> IntentModel:
    """An untrained model by name (``nb``, ``tfidf_lr``, ``bigru``, ...)."""
    return model_class(name)(name=name, cfg=cfg)


def intent_models_dir(cfg: dict[str, Any] | None = None) -> Path:
    from chatbot.config import get_path

    return get_path("models", cfg) / "intent"


def load_intent_model(name_or_dir: str | Path, cfg: dict[str, Any] | None = None) -> IntentModel:
    """Load a saved model from ``models/intent/<name>/`` (or an explicit directory).

    Raises:
        FileNotFoundError: telling the user which ``train_all.py`` step builds it.
    """
    path = Path(name_or_dir)
    if not (path / META_FILE).exists():
        path = intent_models_dir(cfg) / str(name_or_dir)
    if not (path / META_FILE).exists():
        raise FileNotFoundError(f"Intent model {name_or_dir!r} not found in {path}: "
                                "run python scripts/train_all.py --only intent")
    meta = read_json(path / META_FILE)
    cls = _resolve_class(meta.get("class") or MODEL_CLASSES[meta["name"]])
    return cls.load(path, cfg=cfg)


def align_proba(proba: np.ndarray, src_labels: Sequence[str], dst_labels: Sequence[str]) -> np.ndarray:
    """Re-order the columns of ``proba`` from ``src_labels`` to ``dst_labels`` (missing -> 0)."""
    if list(src_labels) == list(dst_labels):
        return proba
    index = {lab: j for j, lab in enumerate(src_labels)}
    out = np.zeros((proba.shape[0], len(dst_labels)), dtype=np.float64)
    for j, lab in enumerate(dst_labels):
        if lab in index:
            out[:, j] = proba[:, index[lab]]
    return out
