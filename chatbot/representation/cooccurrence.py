"""Term-term co-occurrence matrix and SVD word vectors (count-based embeddings).

Course topic: Text Representations — occurrence (document-term) and
co-occurrence (term-term) matrices, dimensionality reduction with SVD.

:func:`build_cooccurrence` counts, for every pair of vocabulary words, how
often they appear within ``window`` positions of each other (a symmetric
window: "the order was late" with window 2 counts (order, the), (order, was),
(order, late) ...). Row i of the matrix is a sparse, |V|-dimensional
distributional vector for word i ("you shall know a word by the company it
keeps").

:func:`reduce_svd` factorizes the matrix with truncated SVD, ``M ~ U_k S_k
V_k^T``, and keeps ``U_k S_k`` as dense k-dimensional word vectors (LSA when
the input is a TF-IDF document-term matrix). Raw counts are dominated by
frequent words, so :func:`ppmi` (positive pointwise mutual information,
``max(0, log P(w, c) / (P(w) P(c)))``) can re-weight the counts first.

These count-based vectors are a reported baseline next to word2vec
(``reports/w2v.json``); the LSA similarity feature of P6 uses
:func:`reduce_svd` on the TF-IDF matrix. With ``device="cuda"`` the SVD runs
on the GPU (``torch.svd_lowrank``, randomized SVD); otherwise sklearn's
``TruncatedSVD`` on the CPU.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

logger = logging.getLogger(__name__)


def build_vocab(sents: Iterable[Sequence[str]], vocab_size: int = 5000, min_count: int = 1) -> list[str]:
    """The ``vocab_size`` most frequent tokens (ties broken alphabetically, so the order is deterministic)."""
    counts = Counter(tok for s in sents for tok in s)
    items = sorted(((w, c) for w, c in counts.items() if c >= min_count), key=lambda wc: (-wc[1], wc[0]))
    return [w for w, _ in items[:vocab_size]]


def build_cooccurrence(sents: Sequence[Sequence[str]], window: int = 2, vocab_size: int = 5000,
                       vocab: Sequence[str] | None = None, distance_weighting: bool = False
                       ) -> tuple[sp.csr_matrix, list[str]]:
    """Symmetric window co-occurrence counts.

    Args:
        sents: tokenized sentences.
        window: words at distance 1..window on each side are context.
        vocab_size: keep the most frequent words (ignored when ``vocab`` is given).
        vocab: an explicit vocabulary.
        distance_weighting: add 1/d instead of 1 for a pair at distance d.

    Returns:
        (|V| x |V| float32 CSR matrix, vocab). Out-of-vocabulary words keep
        their position (they still separate words) but are not counted.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    sents = [list(s) for s in sents]
    vocab = list(vocab) if vocab is not None else build_vocab(sents, vocab_size)
    index = {w: i for i, w in enumerate(vocab)}
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for s in sents:
        ids = np.fromiter((index.get(t, -1) for t in s), dtype=np.int64, count=len(s))
        for d in range(1, min(window, len(ids) - 1) + 1):
            a, b = ids[:-d], ids[d:]
            keep = (a >= 0) & (b >= 0)
            if not keep.any():
                continue
            a, b = a[keep], b[keep]
            w = np.full(a.shape, 1.0 / d if distance_weighting else 1.0, dtype=np.float32)
            rows += [a, b]          # symmetric: (a, b) and (b, a)
            cols += [b, a]
            vals += [w, w]
    n = len(vocab)
    if not rows:
        return sp.csr_matrix((n, n), dtype=np.float32), vocab
    m = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n), dtype=np.float32)
    m = m.tocsr()          # duplicates are summed
    m.sum_duplicates()
    return m, vocab


def ppmi(matrix: sp.spmatrix) -> sp.csr_matrix:
    """Positive PMI re-weighting of a co-occurrence matrix (zeros stay zero)."""
    m = sp.csr_matrix(matrix, dtype=np.float64)
    total = m.sum()
    if total == 0:
        return m.astype(np.float32)
    row = np.asarray(m.sum(axis=1)).ravel()
    col = np.asarray(m.sum(axis=0)).ravel()
    coo = m.tocoo()
    pmi = np.log((coo.data * total) / (row[coo.row] * col[coo.col]))
    keep = pmi > 0
    out = sp.coo_matrix((pmi[keep], (coo.row[keep], coo.col[keep])), shape=m.shape)
    return out.tocsr().astype(np.float32)


@dataclass
class TorchSVD:
    """Result of the GPU SVD, with the sklearn-style ``components_`` / ``transform`` used by LSA."""

    components_: np.ndarray          # [k, n_features] = V_k^T
    singular_values_: np.ndarray

    @property
    def n_components(self) -> int:
        return int(self.components_.shape[0])

    def transform(self, x: sp.spmatrix | np.ndarray) -> np.ndarray:
        return np.asarray(x @ self.components_.T, dtype=np.float32)


def _svd_torch(matrix: sp.spmatrix | np.ndarray, k: int, seed: int, device: str) -> tuple[np.ndarray, TorchSVD]:
    """Randomized truncated SVD (``torch.svd_lowrank``) of a sparse matrix on ``device``."""
    import torch

    if sp.issparse(matrix):
        coo = sp.coo_matrix(matrix)
        t = torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), coo.data.astype(np.float32),
                                    size=coo.shape, device=device, check_invariants=True).coalesce()
    else:
        t = torch.as_tensor(np.asarray(matrix, dtype=np.float32), device=device)
    devices = [torch.device(device).index or 0] if str(device).startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        u, s, v = torch.svd_lowrank(t, q=min(k + 10, min(matrix.shape)), niter=7)
    u, s, v = u[:, :k], s[:k], v[:, :k]
    dense = (u * s).float().cpu().numpy()
    return dense, TorchSVD(components_=v.T.float().cpu().numpy(), singular_values_=s.float().cpu().numpy())


def reduce_svd(matrix: sp.spmatrix | np.ndarray, k: int, seed: int = 42, normalize: bool = True,
               return_model: bool = False, device: str | None = None) -> np.ndarray | tuple[np.ndarray, Any]:
    """Dense k-dimensional rows ``U_k S_k`` of a (sparse) matrix (truncated SVD).

    ``device="cuda"`` runs randomized SVD with ``torch.svd_lowrank`` on the GPU
    (falls back to the CPU on any CUDA error); otherwise sklearn's
    ``TruncatedSVD``. ``k`` is capped at ``min(matrix.shape) - 1``. With
    ``normalize`` the rows are L2-normalized, so dot product = cosine.
    """
    k_eff = max(1, min(int(k), min(matrix.shape) - 1))
    if k_eff < k:
        logger.info("reduce_svd: k=%d capped to %d for a %s matrix", k, k_eff, matrix.shape)
    model: Any = None
    dense: np.ndarray | None = None
    if device is not None and str(device).startswith("cuda"):
        try:
            dense, model = _svd_torch(matrix, k_eff, seed, str(device))
        except Exception as exc:  # noqa: BLE001 - CUDA problem -> CPU (R4)
            logger.warning("GPU SVD failed (%s); using TruncatedSVD on the CPU", exc)
    if dense is None:
        model = TruncatedSVD(n_components=k_eff, random_state=seed, algorithm="randomized", n_iter=7)
        dense = model.fit_transform(matrix).astype(np.float32)
    if normalize:
        dense = l2_normalize(dense)
    return (dense, model) if return_model else dense


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


class DenseEmbeddings:
    """Word -> dense vector table with cosine ``most_similar`` (used for the SVD vectors)."""

    def __init__(self, vocab: Sequence[str], vectors: np.ndarray) -> None:
        if len(vocab) != len(vectors):
            raise ValueError("vocab and vectors must have the same length")
        self.vocab = list(vocab)
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self._unit = l2_normalize(self.vectors)

    @property
    def vector_size(self) -> int:
        return int(self.vectors.shape[1])

    def __contains__(self, word: str) -> bool:
        return word in self.index

    def __getitem__(self, word: str) -> np.ndarray:
        return self.vectors[self.index[word]]

    def similarity(self, a: str, b: str) -> float:
        return float(self._unit[self.index[a]] @ self._unit[self.index[b]])

    def most_similar(self, word: str, topn: int = 10) -> list[tuple[str, float]]:
        if word not in self.index:
            raise KeyError(f"{word!r} not in vocabulary")
        sims = self._unit @ self._unit[self.index[word]]
        sims[self.index[word]] = -np.inf
        top = np.argsort(-sims)[:topn]
        return [(self.vocab[i], float(sims[i])) for i in top]

    def doesnt_match(self, words: Sequence[str]) -> str:
        """The word whose vector is farthest from the mean of the others (as in gensim)."""
        known = [w for w in words if w in self.index]
        if not known:
            raise KeyError("none of the words is in the vocabulary")
        unit = self._unit[[self.index[w] for w in known]]
        mean = l2_normalize(unit.mean(axis=0))
        return known[int(np.argmin(unit @ mean))]


def svd_word_vectors(sents: Sequence[Sequence[str]], window: int = 2, vocab_size: int = 5000, k: int = 100,
                     use_ppmi: bool = True, seed: int = 42, device: str | None = None) -> DenseEmbeddings:
    """Co-occurrence (-> PPMI) -> truncated SVD word vectors in one call (``device="cuda"`` for the GPU SVD)."""
    m, vocab = build_cooccurrence(sents, window=window, vocab_size=vocab_size)
    if use_ppmi:
        m = ppmi(m)
    return DenseEmbeddings(vocab, reduce_svd(m, k, seed=seed, device=device))
