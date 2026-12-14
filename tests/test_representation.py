"""Unit tests for chatbot/representation (bow, cooccurrence, word2vec, sentence_vectors)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp

from chatbot.config import get_path, load_config
from chatbot.representation import bow
from chatbot.representation import word2vec as w2v
from chatbot.representation.cooccurrence import (
    DenseEmbeddings,
    build_cooccurrence,
    build_vocab,
    ppmi,
    reduce_svd,
    svd_word_vectors,
)
from chatbot.representation.sentence_vectors import (
    SBERTEncoder,
    cosine,
    fit_idf,
    idf_from_vectorizer,
    mean_vector,
    sentence_matrix,
    tfidf_weighted_vector,
)
from chatbot.utils.io import read_json

CFG = load_config()


class ToyKV:
    """Minimal KeyedVectors stand-in (``in``, ``[]``, ``vector_size``)."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = {k: np.asarray(v, dtype=np.float32) for k, v in table.items()}
        self.vector_size = len(next(iter(self.table.values())))

    def __contains__(self, w: str) -> bool:
        return w in self.table

    def __getitem__(self, w: str) -> np.ndarray:
        return self.table[w]


KV = ToyKV({"man": [1, 0, 0], "bites": [0, 1, 0], "dog": [0, 0, 1], "refund": [2, 2, 0]})


# --- bow ------------------------------------------------------------------------------

def test_tf_idf_manual_course_example() -> None:
    tf, idf, tfidf = bow.tf_idf_manual(5, 100, 10_000_000, 1_000)
    assert tf == pytest.approx(0.05)
    assert idf == pytest.approx(4.0)
    assert tfidf == pytest.approx(0.20)


def test_tf_idf_manual_rejects_bad_counts() -> None:
    with pytest.raises(ValueError):
        bow.tf_idf_manual(1, 0, 10, 1)
    with pytest.raises(ValueError):
        bow.tf_idf_manual(1, 10, 10, 0)
    assert bow.tf_idf_manual(3, 10, 5, 5)[1] == 0.0  # in every document -> IDF 0


def test_one_hot_encode_round_trip() -> None:
    labels = ["refund", "cancel_order", "refund", "greeting"]
    oh = bow.one_hot_encode(labels)
    assert oh.classes == ["cancel_order", "greeting", "refund"]
    assert oh.matrix.shape == (4, 3)
    assert (oh.matrix.sum(axis=1) == 1).all()
    assert oh.decode(oh.matrix) == labels
    assert oh.encode(["greeting"]).tolist() == [[0.0, 1.0, 0.0]]
    # one-hot vectors are orthogonal: no similarity between different labels
    assert float(oh.matrix[0] @ oh.matrix[1]) == 0.0


DOCS = ["cancel my order __ORDER__", "i want a refund", "refund my order please", "track order __ORDER__"]


def test_count_vectorizer_keeps_short_words_and_placeholders() -> None:
    cv = bow.build_count_vectorizer()
    x = cv.fit_transform(DOCS)
    vocab = set(cv.get_feature_names_out())
    assert {"i", "my", "__order__", "refund"} <= vocab
    assert x[2, cv.vocabulary_["order"]] == 1
    binary = bow.build_count_vectorizer(binary=True).fit_transform(["order order order"])
    assert binary.max() == 1


def test_tfidf_word_and_char_follow_config() -> None:
    word = bow.build_tfidf_word(cfg=CFG, min_df=1)
    char = bow.build_tfidf_char(cfg=CFG, min_df=1)
    assert word.ngram_range == tuple(CFG["intent"]["tfidf"]["word_ngram_range"])
    assert char.ngram_range == tuple(CFG["intent"]["tfidf"]["char_ngram_range"])
    assert char.analyzer == "char_wb"
    assert word.sublinear_tf is CFG["intent"]["tfidf"]["sublinear_tf"]
    xw = word.fit_transform(DOCS)
    assert "refund my" in word.vocabulary_          # bigrams
    norms = np.sqrt(np.asarray(xw.multiply(xw).sum(axis=1))).ravel()
    assert np.allclose(norms, 1.0)                  # rows are L2-normalized
    # rarer term gets a higher IDF than the frequent one
    assert word.idf_[word.vocabulary_["refund"]] > word.idf_[word.vocabulary_["order"]]


def test_char_ngrams_are_robust_to_typos() -> None:
    char = bow.build_tfidf_char(cfg=CFG, min_df=1).fit(["refund", "password", "invoice"])
    word = bow.build_tfidf_word(cfg=CFG, min_df=1).fit(["refund", "password", "invoice"])
    typo = "refnud"
    sim_char = (char.transform([typo]) @ char.transform(["refund"]).T).toarray()[0, 0]
    sim_word = (word.transform([typo]) @ word.transform(["refund"]).T).toarray()[0, 0]
    assert sim_word == 0.0
    assert sim_char > 0.2


def test_tfidf_union_concatenates_spaces() -> None:
    union = bow.build_tfidf_union(cfg=CFG, min_df=1)
    x = union.fit_transform(DOCS)
    n_word = len(union.transformer_list[0][1].vocabulary_)
    n_char = len(union.transformer_list[1][1].vocabulary_)
    assert x.shape == (len(DOCS), n_word + n_char)


def test_top_terms() -> None:
    tv = bow.build_tfidf_word(cfg=CFG, min_df=1, ngram_range=(1, 1))
    x = tv.fit_transform(DOCS)
    top = bow.top_terms(tv, x[1], k=3)
    assert top and top[0][1] >= top[-1][1]
    assert {t for t, _ in top} <= {"i", "want", "a", "refund"}


# --- cooccurrence ----------------------------------------------------------------------

def test_build_cooccurrence_symmetric_window_counts() -> None:
    sents = [["a", "b", "c", "d"]]
    m, vocab = build_cooccurrence(sents, window=2, vocab=["a", "b", "c", "d"])
    d = m.toarray()
    i = {w: k for k, w in enumerate(vocab)}
    assert (d == d.T).all()
    assert d[i["a"], i["b"]] == 1 and d[i["a"], i["c"]] == 1
    assert d[i["a"], i["d"]] == 0                   # distance 3 > window
    assert d.diagonal().sum() == 0
    assert d.sum() == 2 * 5                         # 3 pairs at d=1 + 2 at d=2, both directions


def test_build_cooccurrence_oov_keeps_positions_and_weighting() -> None:
    m, vocab = build_cooccurrence([["a", "x", "b"]], window=1, vocab=["a", "b"])
    assert m.nnz == 0                               # "x" separates a and b
    m2, _ = build_cooccurrence([["a", "x", "b"]], window=2, vocab=["a", "b"], distance_weighting=True)
    assert m2.toarray()[0, 1] == pytest.approx(0.5)
    m3, _ = build_cooccurrence([["a", "b"], ["b", "a"]], window=1, vocab=["a", "b"])
    assert m3.toarray()[0, 1] == 2                  # counts summed over sentences
    empty, v = build_cooccurrence([["a"]], window=2)
    assert empty.shape == (1, 1) and empty.nnz == 0 and v == ["a"]
    with pytest.raises(ValueError):
        build_cooccurrence([["a"]], window=0)


def test_build_vocab_frequency_order_and_limit() -> None:
    vocab = build_vocab([["b", "a", "a", "c", "b", "a"]], vocab_size=2)
    assert vocab == ["a", "b"]
    assert build_vocab([["z", "y"]], vocab_size=5) == ["y", "z"]   # ties alphabetical


def test_ppmi_is_nonnegative_and_keeps_shape() -> None:
    m, _ = build_cooccurrence([["a", "b", "c"], ["a", "b"], ["c", "d"]], window=1)
    p = ppmi(m)
    assert p.shape == m.shape and (p.toarray() >= 0).all()
    assert ppmi(sp.csr_matrix((3, 3))).nnz == 0


def test_reduce_svd_shape_norm_and_cap() -> None:
    rng = np.random.default_rng(0)
    x = sp.random(30, 20, density=0.3, random_state=0, format="csr")
    emb = reduce_svd(x, 5)
    assert emb.shape == (30, 5)
    assert np.allclose(np.linalg.norm(emb, axis=1)[np.linalg.norm(emb, axis=1) > 0], 1.0, atol=1e-5)
    capped = reduce_svd(rng.random((4, 3)), 10, normalize=False)
    assert capped.shape == (4, 2)                   # k capped at min(shape) - 1
    _, model = reduce_svd(x, 3, return_model=True)
    assert model.n_components == 3


def test_svd_word_vectors_put_similar_contexts_together() -> None:
    sents = ([["i", "want", "a", "refund", "now"]] * 20 + [["i", "want", "a", "reimbursement", "now"]] * 20
             + [["the", "laptop", "screen", "is", "broken"]] * 20)
    emb = svd_word_vectors(sents, window=2, vocab_size=50, k=6)
    assert isinstance(emb, DenseEmbeddings)
    assert emb.most_similar("refund", topn=1)[0][0] == "reimbursement"
    assert emb.similarity("refund", "reimbursement") > emb.similarity("refund", "screen")
    assert emb.doesnt_match(["refund", "reimbursement", "screen"]) == "screen"
    with pytest.raises(KeyError):
        emb.most_similar("unknownword")


# --- word2vec --------------------------------------------------------------------------

def test_replace_response_placeholders() -> None:
    out = w2v.replace_response_placeholders(
        "Order {{Order Number}} ships soon; call {{Customer Support Phone Number}} or see {{Website URL}}, {{Salutation}}.")
    assert "__ORDER__" in out and "__PHONE__" in out and "__URL__" in out
    assert "{{" not in out and "Salutation" not in out


def test_tokenize_for_w2v() -> None:
    toks = w2v.tokenize_for_w2v("I can't find order ORD-100234, email sara@x.com!!")
    assert toks == ["i", "can", "not", "find", "order", "__ORDER__", "email", "__EMAIL__"]
    assert w2v.tokenize_for_w2v("") == []


def test_train_word2vec_small_corpus_uses_config() -> None:
    sents = [["i", "want", "a", "refund"], ["i", "want", "my", "money", "back"], ["cancel", "my", "order"]] * 30
    cfg = {**CFG, "word2vec": {**CFG["word2vec"], "vector_size": 16, "epochs": 2, "workers": 1}}
    sg = w2v.train_word2vec(sents, cfg)
    cbow = w2v.train_word2vec(sents, cfg, sg=0, vector_size=8)
    assert sg.sg == 1 and sg.vector_size == 16
    assert sg.negative == CFG["word2vec"]["negative"] and sg.window == CFG["word2vec"]["window"]
    assert cbow.sg == 0 and cbow.vector_size == 8
    assert "refund" in sg.wv and sg.wv["refund"].shape == (16,)
    rep = w2v.intrinsic_report({"sg": sg.wv}, ["refund", "zzz"], ["refund", "money", "zzz"], topn=3)
    assert len(rep["sg"]["most_similar"]["refund"]) == 3
    assert rep["sg"]["most_similar"]["zzz"] is None
    assert rep["sg"]["doesnt_match"]["in_vocab"] == ["refund", "money"]
    chk = w2v.neighbour_check(sg.wv, "refund", ["money", "back", "want"], topn=10)
    assert chk["pass"] and chk["found"]


def test_load_pretrained_sample() -> None:
    try:
        kv = w2v.load_pretrained_sample()
    except LookupError:
        pytest.skip("NLTK word2vec_sample not installed")
    assert kv.vector_size == 300 and len(kv) > 40_000
    assert "refund" in kv


# --- sentence vectors ------------------------------------------------------------------

def test_mean_vector_ignores_word_order_and_oov() -> None:
    a = mean_vector(["man", "bites", "dog"], KV)
    b = mean_vector(["dog", "bites", "man"], KV)
    assert np.allclose(a, b)                        # the course limitation
    assert np.allclose(mean_vector(["man", "unknownword"], KV), [1, 0, 0])
    assert not mean_vector(["zzz"], KV).any() and mean_vector([], KV).shape == (3,)


def test_tfidf_weighted_vector() -> None:
    idf = {"man": 1.0, "dog": 3.0}
    v = tfidf_weighted_vector(["man", "dog"], KV, idf)
    assert np.allclose(v, [0.25, 0, 0.75])
    v2 = tfidf_weighted_vector(["man", "dog", "dog"], KV, idf)     # tf counts
    assert np.allclose(v2, np.array([1, 0, 6]) / 7)
    v3 = tfidf_weighted_vector(["man", "bites"], KV, idf)          # missing idf -> max idf
    assert np.allclose(v3, np.array([1, 3, 0]) / 4)
    assert not tfidf_weighted_vector(["zzz"], KV, idf).any()


def test_fit_idf_and_idf_from_vectorizer_agree() -> None:
    docs = [["refund", "my", "order"], ["my", "order"], ["track", "order"]]
    idf = fit_idf(docs)
    assert idf["order"] == pytest.approx(1.0)
    assert idf["refund"] > idf["my"] > idf["order"]
    tv = bow.build_tfidf_word(cfg=CFG, min_df=1, ngram_range=(1, 1)).fit([" ".join(d) for d in docs])
    sk = idf_from_vectorizer(tv)
    for t in idf:
        assert sk[t] == pytest.approx(idf[t])


def test_sentence_matrix_and_cosine() -> None:
    m = sentence_matrix([["man"], ["dog", "zzz"], ["zzz"]], KV)
    assert m.shape == (3, 3) and m.dtype == np.float32
    assert not m[2].any()
    mi = sentence_matrix([["man", "dog"]], KV, idf={"man": 1.0, "dog": 3.0})
    assert np.allclose(mi[0], [0.25, 0, 0.75])
    assert sentence_matrix([], KV).shape == (0, 3)
    assert cosine(np.array([1.0, 0]), np.array([0.0, 2])) == 0.0
    assert cosine(np.array([1.0, 1]), np.array([2.0, 2])) == pytest.approx(1.0)
    assert cosine(np.zeros(2), np.array([1.0, 0])) == 0.0


def test_sbert_encoder_unavailable_model_falls_back() -> None:
    enc = SBERTEncoder("this-org/does-not-exist-model-xyz", cfg=CFG, device="cpu")
    assert enc.available is None                    # lazy
    assert enc.load() is False and enc.available is False and enc.error
    with pytest.raises(RuntimeError):
        enc.encode(["hello"])


@pytest.mark.slow
def test_sbert_encoder_real_model(tmp_path) -> None:  # noqa: ANN001
    enc = SBERTEncoder(cfg=CFG)
    if not enc.load():
        pytest.skip(f"SBERT unavailable: {enc.error}")
    emb = enc.encode(["i want my money back", "how do i get a refund", "my laptop screen is broken"])
    assert emb.shape == (3, 384) and emb.dtype == np.float32
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-3)
    assert emb[0] @ emb[1] > emb[0] @ emb[2]
    word_order = enc.encode(["man bites dog", "dog bites man"])
    assert float(word_order[0] @ word_order[1]) < 0.999          # SBERT sees word order
    cache = tmp_path / "emb.npy"
    first = enc.encode_cached(["a", "b"], cache)
    assert cache.exists() and np.allclose(enc.encode_cached(["a", "b"], cache), first)
    assert enc.encode_cached(["a", "c"], cache).shape == (2, 384)  # different texts -> re-encoded
    assert enc.encode([]).shape == (0, 384)
    enc.unload()
    assert enc.available is None


# --- artefacts produced by train_all.py --only w2v ---------------------------------------

@pytest.mark.slow
def test_w2v_report_and_models() -> None:
    report_path = get_path("reports", CFG) / "w2v.json"
    if not report_path.exists():
        pytest.skip("reports/w2v.json missing (run scripts/train_all.py --only w2v)")
    rep = read_json(report_path)
    assert {"skipgram", "cbow", "cooc_svd"} <= set(rep["models"])
    for name in ("skipgram", "cbow"):
        ms = rep["models"][name]["most_similar"]
        assert set(ms) == set(CFG["word2vec"]["probe_words"])
        assert all(v is not None and len(v) == CFG["word2vec"]["report_topn"] for v in ms.values())
    assert rep["acceptance"]["skipgram"]["refund"]["pass"] is True
    assert rep["models"]["skipgram"]["doesnt_match"]["answer"] == "keyboard"
    demo = {(r["a"], r["b"]): r for r in rep["sentence_demo"]["pairs"]}
    assert demo[("man bites dog", "dog bites man")]["w2v_mean"] == pytest.approx(1.0, abs=1e-4)
    kv = w2v.load_domain_vectors(CFG, "sg")
    assert kv is not None and kv.vector_size == CFG["word2vec"]["vector_size"]
    assert all(isinstance(k, str) for k in kv.index_to_key) and len(kv) == rep["models"]["skipgram"]["vocab_size"]
    neighbours = [t for t, _ in kv.most_similar("refund", topn=10)]
    assert set(neighbours) & set(CFG["word2vec"]["acceptance_neighbours"]["refund"])
    assert math.isfinite(float(kv["order"].sum()))


# --- GPU word2vec trainer (w2v_torch) and GPU SVD ----------------------------------------

import torch  # noqa: E402

from chatbot.representation.w2v_torch import (  # noqa: E402
    TorchW2VConfig,
    TorchWord2Vec,
    build_vocab as torch_build_vocab,
    keep_probabilities,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# Two "topics" that never share a sentence: money words vs device words.
TOPIC_SENTS = ([["i", "want", "a", "refund", "for", "my", "payment"],
                ["i", "want", "my", "money", "back", "for", "my", "payment"],
                ["please", "refund", "the", "money", "of", "my", "payment"]] * 60
               + [["my", "laptop", "screen", "is", "broken"],
                  ["the", "keyboard", "of", "my", "laptop", "is", "broken"],
                  ["my", "screen", "and", "keyboard", "stopped", "working"]] * 60)


def test_torch_vocab_and_subsampling() -> None:
    words, counts = torch_build_vocab([["a", "b", "a"], ["c", "a", "b"]], min_count=2)
    assert words == ["a", "b"] and counts.tolist() == [3, 2]
    p = keep_probabilities(np.array([1_000_000, 10]), 1e-3)
    assert p[0] < 0.1 and p[1] == 1.0            # frequent words are dropped more often
    assert (keep_probabilities(np.array([5, 7]), 0) == 1).all()


def test_torch_config_from_config() -> None:
    c = TorchW2VConfig.from_config(CFG, sg=0, vector_size=32)
    tc = CFG["word2vec"]["torch"]
    assert c.sg == 0 and c.vector_size == 32
    assert c.alpha == tc["alpha_cbow"] and c.average_duplicates is tc["average_duplicates_cbow"]
    s = TorchW2VConfig.from_config(CFG)
    assert s.sg == 1 and s.alpha == tc["alpha_sg"] and s.average_duplicates is tc["average_duplicates_sg"]
    assert c.window == CFG["word2vec"]["window"] and c.negative == CFG["word2vec"]["negative"]
    assert c.batch_size == CFG["word2vec"]["torch"]["batch_size"] and c.seed == 42


def test_sg_pairs_stay_inside_sentences_and_window() -> None:
    tr = TorchWord2Vec(TorchW2VConfig(window=2, sample=0), device="cpu")
    ids = torch.tensor([0, 1, 2, 3, 4, 5])
    sids = torch.tensor([0, 0, 0, 1, 1, 1])
    c, o = tr._sg_pairs(ids, sids)
    pairs = set(zip(c.tolist(), o.tolist()))
    assert all((a < 3) == (b < 3) for a, b in pairs)          # never across sentences
    assert all(0 < abs(a - b) <= 2 for a, b in pairs)
    assert (0, 1) in pairs and (1, 0) in pairs                # d = 1 is always inside the reduced window


def test_cbow_examples_contexts() -> None:
    tr = TorchWord2Vec(TorchW2VConfig(window=2, sample=0), device="cpu")
    ids = torch.tensor([10, 11, 12, 13])
    sids = torch.tensor([0, 0, 0, 1])                         # 13 is alone in its sentence -> no context
    centres, ctx = tr._cbow_examples(ids, sids)
    assert sorted(centres.tolist()) == [10, 11, 12]
    for c, row in zip(centres.tolist(), ctx.tolist()):
        ctx_ids = {x for x in row if x >= 0}
        assert ctx_ids and c not in ctx_ids and ctx_ids <= {10, 11, 12}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sg", [1, 0])
def test_torch_word2vec_learns_topics(device: str, sg: int) -> None:
    # Tiny vocabulary (~25 words): CBOW's duplicate averaging needs small batches to make progress.
    cfg = TorchW2VConfig(vector_size=16, window=3, min_count=2, sg=sg, negative=5, epochs=15,
                         batch_size=256 if sg else 16, sample=0, seed=42, alpha=0.025 if sg else 0.05,
                         average_duplicates=not sg)
    res = TorchWord2Vec(cfg, device=device).train(TOPIC_SENTS)
    kv = res.kv
    assert res.device.startswith(device) and len(res.epoch_loss) == 15
    assert all(math.isfinite(x) for x in res.epoch_loss) and res.epoch_loss[-1] < res.epoch_loss[0]
    assert kv.vector_size == 16 and "refund" in kv and kv.get_vecattr("refund", "count") == 120
    words, _ = torch_build_vocab(TOPIC_SENTS, 2)
    assert kv.index_to_key == words and len(kv) == len(words) and None not in kv.key_to_index
    assert kv.similarity("refund", "money") > kv.similarity("refund", "keyboard")
    assert kv.similarity("laptop", "screen") > kv.similarity("laptop", "payment")
    money = np.mean([kv.similarity(a, b) for a in ("refund", "money", "payment") for b in ("refund", "money", "payment") if a != b])
    across = np.mean([kv.similarity(a, b) for a in ("refund", "money", "payment") for b in ("laptop", "screen", "keyboard")])
    assert money > across


def test_torch_word2vec_is_deterministic_on_cpu() -> None:
    cfg = TorchW2VConfig(vector_size=8, window=2, epochs=2, batch_size=128, seed=7)
    a = TorchWord2Vec(cfg, device="cpu").train(TOPIC_SENTS[:60]).kv
    b = TorchWord2Vec(cfg, device="cpu").train(TOPIC_SENTS[:60]).kv
    assert np.allclose(a.vectors, b.vectors)
    with pytest.raises(ValueError):
        TorchWord2Vec(TorchW2VConfig(min_count=5), device="cpu").train([["a"]])


def test_train_all_saves_loadable_vectors(tmp_path) -> None:  # noqa: ANN001
    cfg = {**CFG, "word2vec": {**CFG["word2vec"], "vector_size": 8, "epochs": 2, "workers": 1}}
    out = w2v.train_all(cfg, TOPIC_SENTS, tmp_path, gpu_profile=False)
    assert set(out) == {"skipgram", "cbow"}
    backend, _ = w2v.resolve_backend(cfg)
    assert out["skipgram"]["backend"] == backend
    for info in out.values():
        kv = w2v.load_keyed_vectors(tmp_path / info["file"])
        assert kv.vector_size == 8 and np.allclose(kv["refund"], info["kv"]["refund"])
    gensim_cfg = {**cfg, "word2vec": {**cfg["word2vec"], "backend": "gensim"}}
    assert w2v.resolve_backend(gensim_cfg) == ("gensim", "cpu")
    gdir = tmp_path / "g"
    gdir.mkdir()
    g = w2v.train_all(gensim_cfg, TOPIC_SENTS, gdir)
    assert g["cbow"]["backend"] == "gensim"
    assert w2v.load_keyed_vectors(gdir / g["cbow"]["file"]).vector_size == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.gpu
def test_reduce_svd_gpu_matches_cpu() -> None:
    rng = np.random.default_rng(0)       # clear low-rank structure: decaying singular values + noise
    u, _ = np.linalg.qr(rng.normal(size=(200, 10)))
    v, _ = np.linalg.qr(rng.normal(size=(120, 10)))
    dense = (u * np.geomspace(50, 5, 10)) @ v.T + 0.01 * rng.normal(size=(200, 120))
    x = sp.csr_matrix(dense.astype(np.float32))
    cpu = reduce_svd(x, 10, normalize=False)
    gpu, model = reduce_svd(x, 10, normalize=False, device="cuda", return_model=True)
    assert gpu.shape == cpu.shape == (200, 10)
    # singular directions agree up to sign: compare |cosine| of the leading columns
    for j in range(10):
        c = abs(float(cpu[:, j] @ gpu[:, j]) / (np.linalg.norm(cpu[:, j]) * np.linalg.norm(gpu[:, j])))
        assert c > 0.99
    assert model.n_components == 10
    # TF32 matmuls (hardware.allow_tf32, enabled by hw.setup_backends) give ~1e-4 relative error
    assert np.allclose(model.transform(x), gpu, rtol=5e-3, atol=5e-3)
