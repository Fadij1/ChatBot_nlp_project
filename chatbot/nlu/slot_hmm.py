"""HMM BIO slot tagger (the classical baseline), built on the from-scratch HMM.

Course topic: Hidden Markov Models — supervised MLE estimation of the start,
transition and emission probabilities, Viterbi decoding, and the
forward-backward posteriors P(tag_t | sentence). Spec §7.6 ``slot_hmm.py``.

States are the BIO tags; observations are the slot tokens normalized by
:func:`chatbot.nlu.slot_base.normalize_slot_token` (lower case, e-mail and
number shape classes). The model is :class:`chatbot.tagging.hmm.HMM` (add-k
smoothing, rare words -> ``<UNK>`` shape classes), trained on
``slots_train.jsonl``. Decoding uses Viterbi; each token's confidence is the
forward-backward posterior of its Viterbi tag.
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np

from chatbot.nlu.slot_base import SlotTagger, bio_repair, normalize_slot_token
from chatbot.tagging.hmm import HMM

logger = logging.getLogger(__name__)

MODEL_FILE = "hmm.pkl"


class HMMSlotTagger(SlotTagger):
    """``hmm``: first-order HMM over normalized tokens, Viterbi decoding."""

    family: ClassVar[str] = "hmm"

    def __init__(self, name: str | None = "hmm", cfg: dict[str, Any] | None = None) -> None:
        super().__init__(name, cfg)
        pos = self.cfg.get("pos", {})
        hc = self.cfg.get("slots", {}).get("hmm", {})
        self.k = float(hc.get("smoothing_k", pos.get("hmm_smoothing_k", 0.01)))
        self.min_count = int(hc.get("min_count", pos.get("hmm_min_count", 2)))
        self.hmm: HMM | None = None

    def fit(self, train: Sequence[dict[str, Any]], val: Sequence[dict[str, Any]] = ()) -> "HMMSlotTagger":
        t0 = time.perf_counter()
        sents = [[(normalize_slot_token(tok), tag) for tok, tag in zip(r["tokens"], r["tags"])] for r in train]
        self.hmm = HMM(unk_classes=True).fit_supervised(sents, k=self.k, min_count=self.min_count)
        self.tags = list(self.hmm.states)
        self.train_info = {"train_rows": len(sents), "states": len(self.tags), "vocab": len(self.hmm.vocab),
                           "smoothing_k": self.k, "min_count": self.min_count,
                           "fit_seconds": round(time.perf_counter() - t0, 2)}
        if val:
            from chatbot.evaluation.metrics import entity_prf

            gold = [list(r["tags"]) for r in val]
            pred = self.predict_tags([r["tokens"] for r in val])
            self.train_info["val_entity_f1"] = round(entity_prf(gold, pred)[0].f1, 5)
        return self

    def predict(self, token_lists: Sequence[Sequence[str]]) -> list[tuple[list[str], list[float]]]:
        if self.hmm is None:
            raise RuntimeError("hmm slot tagger is not fitted")
        out = []
        for tokens in token_lists:
            if not tokens:
                out.append(([], []))
                continue
            obs = [normalize_slot_token(t) for t in tokens]
            path, _ = self.hmm.viterbi(obs)
            log_z, alpha = self.hmm.forward(obs)
            posterior = np.exp(alpha + self.hmm.backward(obs) - log_z)          # P(tag_t = j | obs)
            probs = [float(posterior[t, self.hmm.state_index[tag]]) for t, tag in enumerate(path)]
            out.append((bio_repair(path), probs))
        return out

    def _save(self, directory: Path) -> None:
        with open(directory / MODEL_FILE, "wb") as fh:
            pickle.dump(self.hmm, fh)

    def _load(self, directory: Path) -> None:
        with open(directory / MODEL_FILE, "rb") as fh:
            self.hmm = pickle.load(fh)
