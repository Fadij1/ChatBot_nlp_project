"""Tests for the from-scratch HMM (chatbot/tagging/hmm.py).

The toy model is the hot/cold ice-cream HMM of Jurafsky & Martin, Appendix A:
hidden weather (HOT / COLD), observed number of ice creams eaten (1, 2, 3).
Every algorithm is checked against brute-force enumeration of all state paths.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from chatbot.tagging.hmm import HMM, UNK, unk_class

STATES = ["HOT", "COLD"]
SYMBOLS = [1, 2, 3]
PI = [0.8, 0.2]
A = [[0.6, 0.4],
     [0.5, 0.5]]
B = [[0.2, 0.4, 0.4],
     [0.5, 0.4, 0.1]]
SEQUENCES = [[3], [1, 3], [3, 1, 3], [3, 3, 1, 1, 2], [2, 3, 3, 2, 3, 2, 3, 2, 2, 3, 1, 3]]


@pytest.fixture()
def ice_cream() -> HMM:
    return HMM.from_probabilities(STATES, SYMBOLS, PI, A, B)


def path_prob(path: tuple[int, ...], obs: list[int]) -> float:
    """P(path, obs) in probability space."""
    o = [SYMBOLS.index(x) for x in obs]
    p = PI[path[0]] * B[path[0]][o[0]]
    for t in range(1, len(obs)):
        p *= A[path[t - 1]][path[t]] * B[path[t]][o[t]]
    return p


def brute_force(obs: list[int]) -> tuple[float, tuple[int, ...], float]:
    """(P(obs), argmax path, max path probability) by enumerating all N^T paths."""
    paths = list(itertools.product(range(len(STATES)), repeat=len(obs)))
    probs = [path_prob(p, obs) for p in paths]
    best = int(np.argmax(probs))
    return sum(probs), paths[best], probs[best]


def forward_prob_space(obs: list[int]) -> float:
    o = [SYMBOLS.index(x) for x in obs]
    alpha = [PI[j] * B[j][o[0]] for j in range(2)]
    for t in range(1, len(obs)):
        alpha = [sum(alpha[i] * A[i][j] for i in range(2)) * B[j][o[t]] for j in range(2)]
    return sum(alpha)


# --- Problem 1: likelihood -----------------------------------------------------------

@pytest.mark.parametrize("obs", SEQUENCES[:4])
def test_forward_equals_brute_force(ice_cream: HMM, obs: list[int]) -> None:
    loglik, alpha = ice_cream.forward(obs)
    total, _, _ = brute_force(obs)
    assert math.exp(loglik) == pytest.approx(total, rel=1e-10)
    assert alpha.shape == (len(obs), 2)


def test_forward_hand_computed(ice_cream: HMM) -> None:
    # P(3 1) by hand: sum over the 4 paths of pi * b * a * b
    by_hand = (0.8 * 0.4 * 0.6 * 0.2 + 0.8 * 0.4 * 0.4 * 0.5
               + 0.2 * 0.1 * 0.5 * 0.2 + 0.2 * 0.1 * 0.5 * 0.5)
    loglik, _ = ice_cream.forward([3, 1])
    assert math.exp(loglik) == pytest.approx(by_hand, rel=1e-12)


@pytest.mark.parametrize("obs", SEQUENCES)
def test_log_space_matches_prob_space(ice_cream: HMM, obs: list[int]) -> None:
    loglik, _ = ice_cream.forward(obs)
    assert loglik == pytest.approx(math.log(forward_prob_space(obs)), rel=1e-10)


@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_likelihoods_sum_to_one(ice_cream: HMM, length: int) -> None:
    total = sum(math.exp(ice_cream.forward(list(o))[0]) for o in itertools.product(SYMBOLS, repeat=length))
    assert total == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("obs", SEQUENCES)
def test_forward_backward_consistency(ice_cream: HMM, obs: list[int]) -> None:
    loglik, alpha = ice_cream.forward(obs)
    beta = ice_cream.backward(obs)
    for t in range(len(obs)):
        assert np.logaddexp.reduce(alpha[t] + beta[t]) == pytest.approx(loglik, rel=1e-10)
    # posteriors sum to one at every time step
    gamma = np.exp(alpha + beta - loglik)
    assert np.allclose(gamma.sum(axis=1), 1.0)


def test_no_underflow_on_long_sequences(ice_cream: HMM) -> None:
    obs = [3, 1, 2] * 400  # prob-space value would underflow to 0.0
    loglik, _ = ice_cream.forward(obs)
    path, logp = ice_cream.viterbi(obs)
    assert np.isfinite(loglik) and loglik < -700
    assert np.isfinite(logp) and logp <= loglik
    assert len(path) == len(obs)


# --- Problem 2: decoding -------------------------------------------------------------

@pytest.mark.parametrize("obs", SEQUENCES[:4])
def test_viterbi_equals_brute_force(ice_cream: HMM, obs: list[int]) -> None:
    path, logp = ice_cream.viterbi(obs)
    _, best_path, best_prob = brute_force(obs)
    assert path == [STATES[i] for i in best_path]
    assert math.exp(logp) == pytest.approx(best_prob, rel=1e-10)


def test_empty_sequence(ice_cream: HMM) -> None:
    assert ice_cream.viterbi([]) == ([], 0.0)
    assert ice_cream.forward([])[0] == 0.0
    assert ice_cream.tag([]) == []


def test_unknown_symbol_without_unk_raises(ice_cream: HMM) -> None:
    with pytest.raises(KeyError):
        ice_cream.forward([4])


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        HMM.from_probabilities(STATES, SYMBOLS, PI, A, [[0.5, 0.5], [0.5, 0.5]])


# --- Problem 3: learning (Baum-Welch) ------------------------------------------------

def test_baum_welch_increases_likelihood() -> None:
    hmm = HMM.from_probabilities(STATES, SYMBOLS, [0.5, 0.5], [[0.5, 0.5], [0.5, 0.5]],
                                 [[0.3, 0.3, 0.4], [0.4, 0.3, 0.3]])
    rng = np.random.default_rng(42)
    true = HMM.from_probabilities(STATES, SYMBOLS, PI, A, B)
    seqs = []
    for _ in range(20):  # sample sequences from the true model
        s = rng.choice(2, p=PI)
        seq = []
        for _ in range(15):
            seq.append(SYMBOLS[rng.choice(3, p=B[s])])
            s = rng.choice(2, p=A[s])
        seqs.append(seq)
    history = hmm.baum_welch(seqs, n_iter=15)
    assert len(history) >= 2
    assert all(b >= a - 1e-8 for a, b in zip(history, history[1:]))
    assert history[-1] > history[0]
    # parameters stay proper distributions
    assert np.exp(hmm.pi).sum() == pytest.approx(1.0)
    assert np.allclose(np.exp(hmm.A).sum(axis=1), 1.0)
    assert np.allclose(np.exp(hmm.B).sum(axis=1), 1.0)
    # the learned model explains the data better than it did at the start
    assert sum(hmm.forward(s)[0] for s in seqs) >= history[0]
    assert true.n_states == hmm.n_states


# --- supervised training (POS tagging) -----------------------------------------------

CORPUS = [
    [("the", "DET"), ("dog", "NOUN"), ("runs", "VERB")],
    [("the", "DET"), ("cat", "NOUN"), ("runs", "VERB")],
    [("a", "DET"), ("dog", "NOUN"), ("sleeps", "VERB")],
    [("the", "DET"), ("cat", "NOUN"), ("sleeps", "VERB")],
    [("a", "DET"), ("bird", "NOUN"), ("sings", "VERB")],
]


def test_fit_supervised_distributions() -> None:
    hmm = HMM(unk_classes=False).fit_supervised(CORPUS, k=0.01)
    assert hmm.states == ["DET", "NOUN", "VERB"]
    assert np.exp(hmm.pi).sum() == pytest.approx(1.0)
    assert np.allclose(np.exp(hmm.A).sum(axis=1), 1.0)
    assert np.allclose(np.exp(hmm.B).sum(axis=1), 1.0)
    # hapax legomena ("bird", "sings") are <UNK>, not vocabulary words
    assert "bird" not in hmm.vocab and "sings" not in hmm.vocab
    assert UNK in hmm.vocab


def test_fit_supervised_add_k_formulas() -> None:
    k = 0.5
    hmm = HMM(unk_classes=False).fit_supervised(CORPUS, k=k)
    n = 3
    det, noun = hmm.state_index["DET"], hmm.state_index["NOUN"]
    # pi_DET = (5 + k) / (5 + kN)
    assert math.exp(hmm.pi[det]) == pytest.approx((5 + k) / (5 + k * n))
    # a_DET,NOUN = (5 + k) / (5 + kN)
    assert math.exp(hmm.A[det, noun]) == pytest.approx((5 + k) / (5 + k * n))
    # b_NOUN(dog) = (2 + k) / (5 + k(V+1)); V = {the, a, dog, cat, runs, sleeps}
    v_plus_unk = len(hmm.vocab)
    assert v_plus_unk == 7
    assert math.exp(hmm.B[noun, hmm.vocab["dog"]]) == pytest.approx((2 + k) / (5 + k * v_plus_unk))


def test_tag_known_and_unknown_words() -> None:
    hmm = HMM(unk_classes=False).fit_supervised(CORPUS, k=0.01)
    assert hmm.tag(["the", "dog", "runs"]) == [("the", "DET"), ("dog", "NOUN"), ("runs", "VERB")]
    # unseen word in noun position: context decides
    assert [t for _, t in hmm.tag(["a", "zebra", "sleeps"])] == ["DET", "NOUN", "VERB"]
    # lowercase fallback
    assert hmm.tag(["The", "cat", "runs"])[0] == ("The", "DET")
    assert hmm.accuracy(CORPUS[:4]) == 1.0


def test_unk_classes() -> None:
    assert unk_class("2026") == "<UNK-num>"
    assert unk_class("3.5") == "<UNK-num>"
    assert unk_class("well-known") == "<UNK-hyph>"
    assert unk_class("flickering") == "<UNK-ing>"
    assert unk_class("rebooted") == "<UNK-ed>"
    assert unk_class("quickly") == "<UNK-ly>"
    assert unk_class("laptops") == "<UNK-s>"
    assert unk_class("Nova") == "<UNK-cap>"
    assert unk_class("zorp") == UNK
    hmm = HMM(unk_classes=True).fit_supervised(CORPUS, k=0.01)
    assert hmm.obs_index("flickering") == hmm.vocab["<UNK-ing>"]
    assert len(hmm.tag(["a", "flickering", "screens"])) == 3
