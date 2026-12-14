"""Word2vec (skip-gram and CBOW with negative sampling) trained on the GPU with PyTorch.

Course topic: Embeddings — Word2vec, CBOW vs Skip-gram, skip-gram with negative
sampling (SGNS). Same algorithm as gensim / the original word2vec.c, written
out in PyTorch so it runs on CUDA (rule R4; gensim is CPU-only).

Two embedding tables: ``W_in`` (the word vectors we keep) and ``W_out`` (the
context / output vectors). For a training example with input vector ``h``,
true output word ``o`` and K noise words ``n_1..n_K`` drawn from the unigram
distribution raised to 0.75, SGNS maximizes::

    log s(u_o . h) + sum_k log s(-u_nk . h)          s = sigmoid

* **Skip-gram**: ``h = W_in[centre]`` and ``o`` is one context word, so every
  (centre, context) pair inside the window is one example.
* **CBOW**: ``h = mean(W_in[context words])`` and ``o`` is the centre word.

The gradient is applied by hand, exactly like word2vec.c: with ``g_o = 1 -
s(u_o . h)`` and ``g_k = -s(u_nk . h)``, ``u_o += lr g_o h``, ``u_nk += lr g_k h``
and ``h``'s input word(s) get ``lr (g_o u_o + sum_k g_k u_nk)``. Updates for a
mini-batch of examples are summed with ``index_add_`` (mini-batch "Hogwild"),
and the learning rate decays linearly from ``alpha`` to ``min_alpha``
(0.025 for skip-gram and 0.05 for CBOW, the word2vec.c defaults).

A frequent word can appear thousands of times in one mini-batch. Summing all
its updates matches word2vec.c for skip-gram, but CBOW sends every update to
up to ``2 * window`` context words and the sums overshoot (the loss becomes
NaN). With ``average_duplicates`` (on for CBOW) a row hit m times in a batch
gets the mean of its m updates instead.

Also as in word2vec.c: words below ``min_count`` are dropped, frequent words
are sub-sampled (``sample``), and each centre word uses a random reduced
window ``b`` in 1..window. Windows never cross sentence boundaries.

The result is a gensim ``KeyedVectors`` object, so the rest of the project
(``most_similar``, ``doesnt_match``, sentence vectors, RNN initialization)
does not care which trainer produced it.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch
from gensim.models import KeyedVectors

logger = logging.getLogger(__name__)


@dataclass
class TorchW2VConfig:
    vector_size: int = 100
    window: int = 5
    min_count: int = 2
    sg: int = 1
    negative: int = 5
    epochs: int = 15
    batch_size: int = 8192
    alpha: float = 0.025
    min_alpha: float = 0.0001
    sample: float = 1e-3
    ns_exponent: float = 0.75
    average_duplicates: bool = False
    seed: int = 42

    @classmethod
    def from_config(cls, cfg: dict[str, Any], sg: int | None = None, vector_size: int | None = None) -> "TorchW2VConfig":
        wc = cfg.get("word2vec", {})
        tc = wc.get("torch", {})
        sg_eff = int(sg if sg is not None else wc.get("sg", 1))
        return cls(
            vector_size=int(vector_size if vector_size is not None else wc.get("vector_size", 100)),
            window=int(wc.get("window", 5)),
            min_count=int(wc.get("min_count", 2)),
            sg=sg_eff,
            negative=int(wc.get("negative", 5)),
            epochs=int(wc.get("epochs", 15)),
            batch_size=int(tc.get("batch_size", 8192)),
            alpha=float(tc.get("alpha_sg" if sg_eff else "alpha_cbow", 0.025 if sg_eff else 0.05)),
            min_alpha=float(tc.get("min_alpha", 0.0001)),
            sample=float(tc.get("sample", 1e-3)),
            ns_exponent=float(tc.get("ns_exponent", 0.75)),
            average_duplicates=bool(tc.get("average_duplicates_sg" if sg_eff else "average_duplicates_cbow", not sg_eff)),
            seed=int(cfg.get("seed", 42)),
        )


@dataclass
class TrainResult:
    kv: KeyedVectors
    epoch_loss: list[float] = field(default_factory=list)
    examples_per_epoch: list[int] = field(default_factory=list)
    seconds: float = 0.0
    device: str = "cpu"


def build_vocab(sentences: Sequence[Sequence[str]], min_count: int) -> tuple[list[str], np.ndarray]:
    """Words with count >= min_count, most frequent first (ties alphabetical), and their counts."""
    counts = Counter(t for s in sentences for t in s)
    items = sorted(((w, c) for w, c in counts.items() if c >= min_count), key=lambda wc: (-wc[1], wc[0]))
    return [w for w, _ in items], np.array([c for _, c in items], dtype=np.int64)


def keep_probabilities(counts: np.ndarray, sample: float) -> np.ndarray:
    """word2vec.c sub-sampling: P(keep) = (sqrt(c / (s T)) + 1) * s T / c, capped at 1."""
    if sample <= 0:
        return np.ones(len(counts), dtype=np.float32)
    threshold = sample * counts.sum()
    p = (np.sqrt(counts / threshold) + 1.0) * threshold / counts
    return np.minimum(p, 1.0).astype(np.float32)


class TorchWord2Vec:
    """SGNS skip-gram / CBOW trainer on a torch device."""

    def __init__(self, config: TorchW2VConfig, device: torch.device | str | None = None) -> None:
        self.cfg = config
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(config.seed)

    # --- data ---------------------------------------------------------------------------

    def _corpus_tensors(self, sentences: Sequence[Sequence[str]], index: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Flat word ids and sentence ids of the in-vocabulary tokens (OOV dropped, as in word2vec.c)."""
        ids: list[int] = []
        sids: list[int] = []
        for si, s in enumerate(sentences):
            for t in s:
                j = index.get(t)
                if j is not None:
                    ids.append(j)
                    sids.append(si)
        return (torch.tensor(ids, dtype=torch.long, device=self.device),
                torch.tensor(sids, dtype=torch.long, device=self.device))

    def _rand(self, n: int) -> torch.Tensor:
        return torch.rand(n, generator=self.gen, device=self.device)

    def _reduced_windows(self, n: int) -> torch.Tensor:
        return torch.randint(1, self.cfg.window + 1, (n,), generator=self.gen, device=self.device)

    def _sg_pairs(self, ids: torch.Tensor, sids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """All (centre, context) pairs of one epoch, shuffled."""
        n = ids.numel()
        b = self._reduced_windows(n)
        centres, contexts = [], []
        for d in range(1, self.cfg.window + 1):
            if d >= n:
                break
            same = sids[:-d] == sids[d:]
            left = same & (d <= b[:-d])       # centre i, context i + d
            right = same & (d <= b[d:])       # centre i + d, context i
            centres += [ids[:-d][left], ids[d:][right]]
            contexts += [ids[d:][left], ids[:-d][right]]
        c, o = torch.cat(centres), torch.cat(contexts)
        perm = torch.randperm(c.numel(), generator=self.gen, device=self.device)
        return c[perm], o[perm]

    def _cbow_examples(self, ids: torch.Tensor, sids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Centre ids [n] and context id matrix [n, 2*window] (-1 = no word), shuffled; empty contexts dropped."""
        n, w = ids.numel(), self.cfg.window
        b = self._reduced_windows(n)
        pos = torch.arange(n, device=self.device)
        ctx = torch.full((n, 2 * w), -1, dtype=torch.long, device=self.device)
        for d in range(1, w + 1):
            for col, j in ((d - 1, pos - d), (w + d - 1, pos + d)):
                ok = (j >= 0) & (j < n) & (d <= b)
                jj = j.clamp(0, n - 1)
                ok &= sids[jj] == sids
                ctx[:, col] = torch.where(ok, ids[jj], torch.full_like(jj, -1))
        has = (ctx >= 0).any(dim=1)
        centres, ctx = ids[has], ctx[has]
        perm = torch.randperm(centres.numel(), generator=self.gen, device=self.device)
        return centres[perm], ctx[perm]

    # --- training -----------------------------------------------------------------------

    def _apply(self, table: torch.Tensor, idx: torch.Tensor, upd: torch.Tensor) -> None:
        """Add the updates of one mini-batch; with ``average_duplicates`` a row hit m times gets the mean."""
        if self.cfg.average_duplicates:
            cnt = torch.bincount(idx, minlength=table.shape[0]).clamp_(min=1).to(upd.dtype)
            upd = upd / cnt[idx].unsqueeze(1)
        table.index_add_(0, idx, upd)

    def train(self, sentences: Sequence[Sequence[str]]) -> TrainResult:
        cfg = self.cfg
        t0 = time.perf_counter()
        words, counts = build_vocab(sentences, cfg.min_count)
        if not words:
            raise ValueError("empty vocabulary: no word reaches min_count")
        index = {w: i for i, w in enumerate(words)}
        ids, sids = self._corpus_tensors(sentences, index)
        V, D, K = len(words), cfg.vector_size, cfg.negative

        g = torch.Generator(device="cpu").manual_seed(cfg.seed)   # word2vec.c init: U(-0.5/D, 0.5/D), output zeros
        w_in = ((torch.rand(V, D, generator=g) - 0.5) / D).to(self.device)
        w_out = torch.zeros(V, D, device=self.device)
        keep_p = torch.tensor(keep_probabilities(counts, cfg.sample), device=self.device)
        noise = torch.tensor(counts, dtype=torch.float64) ** cfg.ns_exponent
        noise_cdf = (noise.cumsum(0) / noise.sum()).float().to(self.device)

        # Estimate the number of steps for the linear learning-rate decay.
        expected_tokens = float(keep_p[ids].sum())
        per_token = (self.cfg.window + 1) if cfg.sg else 1      # E[2b] = window + 1 pairs per centre
        total_steps = max(1, int(cfg.epochs * expected_tokens * per_token / cfg.batch_size))
        step = 0
        result = TrainResult(kv=KeyedVectors(D), device=str(self.device))

        for epoch in range(cfg.epochs):
            kept = self._rand(ids.numel()) < keep_p[ids]
            e_ids, e_sids = ids[kept], sids[kept]
            if cfg.sg:
                inputs, targets = self._sg_pairs(e_ids, e_sids)
            else:
                targets, inputs = self._cbow_examples(e_ids, e_sids)
            n_ex = targets.numel()
            loss_sum = torch.zeros((), device=self.device, dtype=torch.float64)
            for start in range(0, n_ex, cfg.batch_size):
                lr = max(cfg.min_alpha, cfg.alpha - (cfg.alpha - cfg.min_alpha) * step / total_steps)
                inp = inputs[start:start + cfg.batch_size]
                tgt = targets[start:start + cfg.batch_size]
                B = tgt.numel()
                neg = torch.searchsorted(noise_cdf, self._rand(B * K)).clamp_(max=V - 1).view(B, K)
                if cfg.sg:
                    h = w_in[inp]                                        # [B, D]
                else:
                    mask = (inp >= 0).unsqueeze(-1).float()              # [B, 2W, 1]
                    cnt = mask.sum(1)                                    # [B, 1]
                    h = (w_in[inp.clamp(min=0)] * mask).sum(1) / cnt     # mean of the context vectors
                outs = torch.cat([tgt.unsqueeze(1), neg], dim=1)         # [B, 1+K]
                u = w_out[outs]                                          # [B, 1+K, D]
                score = torch.bmm(u, h.unsqueeze(2)).squeeze(2)          # [B, 1+K]
                label = torch.zeros_like(score)
                label[:, 0] = 1.0
                sig = torch.sigmoid(score)
                grad = (label - sig) * lr                                # g_o = 1 - s, g_k = -s (times lr)
                loss_sum += -(torch.nn.functional.logsigmoid(score[:, 0]).sum()
                              + torch.nn.functional.logsigmoid(-score[:, 1:]).sum()).double()
                grad_h = torch.bmm(grad.unsqueeze(1), u).squeeze(1)      # [B, D]
                self._apply(w_out, outs.reshape(-1), (grad.unsqueeze(2) * h.unsqueeze(1)).reshape(-1, D))
                if cfg.sg:
                    self._apply(w_in, inp, grad_h)
                else:
                    flat = inp.reshape(-1)
                    valid = flat >= 0
                    upd = grad_h.unsqueeze(1).expand(-1, inp.shape[1], -1).reshape(-1, D)
                    self._apply(w_in, flat[valid], upd[valid])
                step += 1
            mean_loss = float(loss_sum) / max(n_ex, 1)
            result.epoch_loss.append(round(mean_loss, 4))
            result.examples_per_epoch.append(int(n_ex))
            logger.info("w2v-torch %s epoch %d/%d: %d examples, loss %.4f", "sg" if cfg.sg else "cbow",
                        epoch + 1, cfg.epochs, n_ex, mean_loss)

        kv = KeyedVectors(D)   # no count=: it would pre-allocate V empty (None) slots
        kv.add_vectors(words, w_in.float().cpu().numpy())
        for w, c in zip(words, counts.tolist()):
            kv.set_vecattr(w, "count", c)
        result.kv = kv
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        result.seconds = round(time.perf_counter() - t0, 1)
        del w_in, w_out, ids, sids
        return result


def train_torch_word2vec(sentences: Sequence[Sequence[str]], cfg: dict[str, Any], sg: int | None = None,
                         vector_size: int | None = None, device: torch.device | str | None = None) -> TrainResult:
    """Train SGNS skip-gram (``sg=1``) or CBOW (``sg=0``) with the ``word2vec`` config block."""
    return TorchWord2Vec(TorchW2VConfig.from_config(cfg, sg=sg, vector_size=vector_size), device=device).train(sentences)
