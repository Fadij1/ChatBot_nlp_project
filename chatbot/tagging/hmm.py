"""Hidden Markov Model written from scratch with numpy.

Course topic: Hidden Markov Models — Markov chains, the three HMM problems
(Jurafsky, Speech and Language Processing, Appendix A): likelihood with the
Forward algorithm, decoding with Viterbi, learning with Baum-Welch
(forward-backward); "HMM for POS tagging" (supervised MLE training).

All probabilities are stored and combined in log space (no underflow on long
sentences); add-k smoothing avoids log(0).

Parameters (N states, V vocabulary symbols, U unknown-word classes):
    pi [N]        log P(state at t=0)
    A  [N, N]     log a_ij = log P(s_j | s_i)
    B  [N, V+U]   log b_j(o); the last U columns are the <UNK> classes

Unknown words (spec §7.3): the vocabulary holds words seen at least twice;
words seen once (hapax legomena) are replaced by an <UNK> symbol during
training, so P(<UNK> | tag) is learned from rare words. With
``unk_classes=True`` (the spec's bonus) the <UNK> symbol depends on the word
shape: <UNK-ing>, <UNK-ed>, <UNK-s>, <UNK-ly>, <UNK-num>, <UNK-hyph>,
<UNK-cap>, <UNK>. At inference a word is looked up as-is, then lowercase,
then mapped to its <UNK> class.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Hashable, Iterable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

UNK = "<UNK>"
_NUM_RE = re.compile(r"^[+-]?[\d.,:/-]*\d[\d.,:/-]*$")
UNK_CLASSES: tuple[str, ...] = (
    "<UNK-num>", "<UNK-hyph>", "<UNK-ing>", "<UNK-ed>", "<UNK-ly>", "<UNK-s>", "<UNK-cap>", UNK,
)

Obs = Hashable


def unk_class(word: str) -> str:
    """Shape class of an unknown word (first matching rule wins)."""
    if _NUM_RE.match(word):
        return "<UNK-num>"
    if "-" in word.strip("-"):
        return "<UNK-hyph>"
    low = word.lower()
    if low.endswith("ing"):
        return "<UNK-ing>"
    if low.endswith("ed"):
        return "<UNK-ed>"
    if low.endswith("ly"):
        return "<UNK-ly>"
    if low.endswith("s") and len(low) > 3:
        return "<UNK-s>"
    if word[:1].isupper():
        return "<UNK-cap>"
    return UNK


def _logsumexp(x: np.ndarray, axis: int | None = None) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis) if axis is not None else out.item()


def _safe_log(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(p)


class HMM:
    """First-order HMM over discrete observations (words or symbols)."""

    def __init__(self, unk_classes: bool = True) -> None:
        self.unk_classes = unk_classes
        self.states: list[str] = []
        self.state_index: dict[str, int] = {}
        self.vocab: dict[Obs, int] = {}
        self.unk_symbols: list[str] = []
        self.pi: np.ndarray = np.zeros(0)
        self.A: np.ndarray = np.zeros((0, 0))
        self.B: np.ndarray = np.zeros((0, 0))

    # --- construction ----------------------------------------------------------

    @classmethod
    def from_probabilities(
        cls,
        states: Sequence[str],
        symbols: Sequence[Obs],
        pi: Sequence[float],
        A: Sequence[Sequence[float]],
        B: Sequence[Sequence[float]],
    ) -> "HMM":
        """Build a model from probability tables (e.g. the ice-cream HMM). No <UNK> columns."""
        hmm = cls(unk_classes=False)
        hmm.states = list(states)
        hmm.state_index = {s: i for i, s in enumerate(hmm.states)}
        hmm.vocab = {o: i for i, o in enumerate(symbols)}
        hmm.unk_symbols = []
        pi_a, A_a, B_a = (np.asarray(x, dtype=np.float64) for x in (pi, A, B))
        n, v = len(hmm.states), len(hmm.vocab)
        if pi_a.shape != (n,) or A_a.shape != (n, n) or B_a.shape != (n, v):
            raise ValueError(f"shape mismatch: pi {pi_a.shape}, A {A_a.shape}, B {B_a.shape} for N={n}, V={v}")
        hmm.pi, hmm.A, hmm.B = _safe_log(pi_a), _safe_log(A_a), _safe_log(B_a)
        return hmm

    @property
    def n_states(self) -> int:
        return len(self.states)

    def fit_supervised(
        self,
        tagged_sents: Iterable[Sequence[tuple[str, str]]],
        k: float = 0.01,
        min_count: int = 2,
    ) -> "HMM":
        """MLE estimation with add-k smoothing from tagged sentences.

            pi_i   = (C(start -> i) + k) / (#sents + kN)
            a_ij   = (C(i -> j) + k) / (C(i ->) + kN)
            b_j(w) = (C(j emits w) + k) / (C(j) + k(V+U))

        Words with count < ``min_count`` become <UNK> symbols (hapax legomena
        with the default ``min_count=2``).
        """
        sents = [list(s) for s in tagged_sents if len(s) > 0]
        if not sents:
            raise ValueError("fit_supervised needs at least one non-empty sentence")
        word_counts = Counter(w for s in sents for w, _ in s)
        self.states = sorted({t for s in sents for _, t in s})
        self.state_index = {s: i for i, s in enumerate(self.states)}
        kept = sorted(w for w, c in word_counts.items() if c >= min_count)
        self.vocab = {w: i for i, w in enumerate(kept)}
        self.unk_symbols = list(UNK_CLASSES) if self.unk_classes else [UNK]
        for j, sym in enumerate(self.unk_symbols):
            self.vocab[sym] = len(kept) + j

        n, m = self.n_states, len(self.vocab)
        c_pi = np.zeros(n)
        c_a = np.zeros((n, n))
        c_b = np.zeros((n, m))
        for sent in sents:
            tag_ids = [self.state_index[t] for _, t in sent]
            obs_ids = [self.vocab[w] if word_counts[w] >= min_count else self.vocab[self._unk_symbol(w)]
                       for w, _ in sent]
            c_pi[tag_ids[0]] += 1
            np.add.at(c_a, (tag_ids[:-1], tag_ids[1:]), 1)
            np.add.at(c_b, (tag_ids, obs_ids), 1)

        self.pi = np.log((c_pi + k) / (len(sents) + k * n))
        self.A = np.log((c_a + k) / (c_a.sum(axis=1, keepdims=True) + k * n))
        self.B = np.log((c_b + k) / (c_b.sum(axis=1, keepdims=True) + k * m))
        logger.info("HMM fitted: %d states, %d words + %d <UNK> symbols, %d sentences",
                    n, len(kept), len(self.unk_symbols), len(sents))
        return self

    # --- observation lookup ----------------------------------------------------

    def _unk_symbol(self, word: Obs) -> str:
        if self.unk_classes and isinstance(word, str):
            return unk_class(word)
        return UNK

    def obs_index(self, word: Obs) -> int:
        """Column of ``word`` in B: as-is, lowercase, then its <UNK> class."""
        if word in self.vocab:
            return self.vocab[word]
        if isinstance(word, str) and word.lower() in self.vocab:
            return self.vocab[word.lower()]
        if not self.unk_symbols:
            raise KeyError(f"unknown observation {word!r} and the model has no <UNK> symbol")
        sym = self._unk_symbol(word)
        return self.vocab.get(sym, self.vocab[self.unk_symbols[-1]])

    def _emissions(self, obs: Sequence[Obs]) -> np.ndarray:
        """log b_j(o_t) as a [T, N] matrix."""
        return self.B[:, [self.obs_index(o) for o in obs]].T

    # --- Problem 1: likelihood -------------------------------------------------

    def forward(self, obs: Sequence[Obs]) -> tuple[float, np.ndarray]:
        """Forward algorithm. Returns ``(log P(obs), log alpha [T, N])``.

        alpha_1(j) = pi_j b_j(o_1); alpha_t(j) = sum_i alpha_{t-1}(i) a_ij b_j(o_t).
        """
        if len(obs) == 0:
            return 0.0, np.zeros((0, self.n_states))
        em = self._emissions(obs)
        alpha = np.empty_like(em)
        alpha[0] = self.pi + em[0]
        for t in range(1, len(obs)):
            alpha[t] = _logsumexp(alpha[t - 1][:, None] + self.A, axis=0) + em[t]
        return float(_logsumexp(alpha[-1])), alpha

    def backward(self, obs: Sequence[Obs]) -> np.ndarray:
        """Backward algorithm. Returns log beta [T, N] (beta_T(i) = 1).

        beta_t(i) = sum_j a_ij b_j(o_{t+1}) beta_{t+1}(j).
        """
        if len(obs) == 0:
            return np.zeros((0, self.n_states))
        em = self._emissions(obs)
        beta = np.zeros_like(em)
        for t in range(len(obs) - 2, -1, -1):
            beta[t] = _logsumexp(self.A + (em[t + 1] + beta[t + 1])[None, :], axis=1)
        return beta

    # --- Problem 2: decoding ---------------------------------------------------

    def viterbi(self, obs: Sequence[Obs]) -> tuple[list[str], float]:
        """Most likely state sequence (log-space DP with backpointers)."""
        if len(obs) == 0:
            return [], 0.0
        em = self._emissions(obs)
        T, n = em.shape
        delta = np.empty((T, n))
        back = np.zeros((T, n), dtype=np.int64)
        delta[0] = self.pi + em[0]
        for t in range(1, T):
            scores = delta[t - 1][:, None] + self.A          # [from i, to j]
            back[t] = np.argmax(scores, axis=0)
            delta[t] = scores[back[t], np.arange(n)] + em[t]
        best = [int(np.argmax(delta[-1]))]
        for t in range(T - 1, 0, -1):
            best.append(int(back[t, best[-1]]))
        best.reverse()
        return [self.states[i] for i in best], float(delta[-1, best[-1]])

    def tag(self, tokens: Sequence[str]) -> list[tuple[str, str]]:
        """``[(token, tag)]`` from the Viterbi path."""
        path, _ = self.viterbi(list(tokens))
        return list(zip(tokens, path))

    def tag_sents(self, sents: Iterable[Sequence[str]]) -> list[list[tuple[str, str]]]:
        return [self.tag(s) for s in sents]

    def accuracy(self, gold: Iterable[Sequence[tuple[str, str]]]) -> float:
        """Token accuracy on tagged sentences (same interface as NLTK taggers)."""
        correct = total = 0
        for sent in gold:
            words = [w for w, _ in sent]
            pred, _ = self.viterbi(words)
            correct += sum(p == g for p, (_, g) in zip(pred, sent))
            total += len(sent)
        return correct / total if total else 0.0

    # --- Problem 3: learning ---------------------------------------------------

    def baum_welch(self, obs_seqs: Sequence[Sequence[Obs]], n_iter: int = 10, tol: float = 1e-6) -> list[float]:
        """Re-estimate pi, A, B with forward-backward (EM).

        Unsupervised learning; only used on toy models in tests. Returns the
        total log-likelihood before each iteration (non-decreasing for EM).
        """
        seqs = [list(s) for s in obs_seqs if len(s) > 0]
        history: list[float] = []
        n, m = self.n_states, self.B.shape[1]
        for _ in range(n_iter):
            pi_num = np.full(n, -np.inf)
            a_num = np.full((n, n), -np.inf)
            b_num = np.full((n, m), -np.inf)
            total = 0.0
            for obs in seqs:
                loglik, alpha = self.forward(obs)
                beta = self.backward(obs)
                total += loglik
                gamma = alpha + beta - loglik                     # log P(q_t = i | O)
                em = self._emissions(obs)
                pi_num = np.logaddexp(pi_num, gamma[0])
                for t in range(len(obs) - 1):                   # log xi_t(i, j)
                    xi = alpha[t][:, None] + self.A + (em[t + 1] + beta[t + 1])[None, :] - loglik
                    a_num = np.logaddexp(a_num, xi)
                cols = np.array([self.obs_index(o) for o in obs])
                for t, c in enumerate(cols):
                    b_num[:, c] = np.logaddexp(b_num[:, c], gamma[t])
            history.append(total)
            self.pi = pi_num - _logsumexp(pi_num)
            self.A = a_num - _logsumexp(a_num, axis=1)[:, None]
            self.B = b_num - _logsumexp(b_num, axis=1)[:, None]
            if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
                break
        return history
