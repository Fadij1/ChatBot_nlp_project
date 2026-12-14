"""Tests for the intent classifiers (chatbot/nlu/intent_*.py) and E2 helpers.

Fast tests train tiny models on a handmade dataset (stand-in PreprocessedText
objects, no POS tagger or SBERT needed). The ``slow`` test loads the trained
production classifier when it exists.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import pytest
import torch

from chatbot.config import load_config
from chatbot.evaluation.eval_intent import (
    classification_metrics,
    oos_precision_recall,
    top_confused_pairs,
    upsert_report,
)
from chatbot.nlu.intent_base import (
    IntentData,
    align_proba,
    create_intent_model,
    intent_models_dir,
    load_intent_model,
)
from chatbot.nlu.intent_ensemble import (
    OOS_LABEL,
    EnsembleIntentModel,
    IntentPrediction,
    OOSThresholds,
    final_labels,
    oos_decision,
    tune_thresholds,
)
from chatbot.nlu.intent_rnn import NUM, RNNClassifier, RNNIntentModel, build_vocab, collate, encode, normalize_token


@dataclass
class FakePre:
    """Stand-in for PreprocessedText with the fields the intent models read."""

    raw: str
    corrected: list[str] = field(default_factory=list)
    text_for_classical: str = ""
    text_for_neural: str = ""

    @classmethod
    def of(cls, text: str) -> "FakePre":
        toks = text.lower().split()
        return cls(text, toks, " ".join(toks), " ".join(toks))


TEMPLATES = {
    "cancel_order": ["cancel my order {n}", "i want to cancel order {n}", "please cancel the order {n}",
                     "how do i cancel order {n}", "cancel purchase {n} now", "stop my order {n} please"],
    "get_refund": ["i want a refund", "give me my money back", "refund for order {n}", "how do i get a refund",
                   "request a refund please", "i need my money back now"],
    "track_order": ["where is my order {n}", "track order {n}", "track my package {n}", "status of order {n}",
                    "where is my package", "when will order {n} arrive"],
    OOS_LABEL: ["what is the weather today", "tell me a joke", "who won the football match",
                "recommend a good movie", "what is the capital of france", "sing me a song"],
}


def make_data(n_per_template: int, seed: int) -> IntentData:
    rng = random.Random(seed)
    pre, labels = [], []
    for intent, temps in TEMPLATES.items():
        for t in temps:
            for _ in range(n_per_template):
                pre.append(FakePre.of(t.format(n=rng.randint(100000, 999999))))
                labels.append(intent)
    return IntentData(pre, labels)


@pytest.fixture(scope="module")
def cfg() -> dict:
    c = copy.deepcopy(load_config())
    c["intent"]["classical"]["n_jobs"] = 1
    c["intent"]["tfidf"]["min_df"] = 1
    c["intent"]["rnn"].update({"epochs": 15, "patience": 15, "lr": 0.01, "batch_size": 16, "init_from_word2vec": False, "min_freq": 1,
                               "embedding_dim": 16, "hidden_dim": 16})
    c["intent"]["ensemble"]["similarity"] = "tfidf"
    return c


@pytest.fixture(scope="module")
def train() -> IntentData:
    return make_data(4, 1)


@pytest.fixture(scope="module")
def val() -> IntentData:
    return make_data(2, 2)


@pytest.fixture(scope="module")
def tfidf_lr(cfg: dict, train: IntentData, val: IntentData):
    return create_intent_model("tfidf_lr", cfg).fit(train, val)


@pytest.fixture(scope="module")
def bigru(cfg: dict, train: IntentData, val: IntentData):
    torch.manual_seed(0)
    model = RNNIntentModel("bigru", cfg, device="cpu")
    return model.fit(train, val)


# --- data container / base ------------------------------------------------------------

def test_intent_data_length_mismatch() -> None:
    with pytest.raises(ValueError):
        IntentData([FakePre.of("a")], ["x", "y"])


def test_intent_data_subset(train: IntentData) -> None:
    sub = train.subset([0, 5])
    assert len(sub) == 2 and sub.labels == [train.labels[0], train.labels[5]]


def test_align_proba() -> None:
    p = np.array([[0.2, 0.8]])
    out = align_proba(p, ["a", "b"], ["b", "c", "a"])
    assert out.tolist() == [[0.8, 0.0, 0.2]]


def test_unknown_model_name(cfg: dict) -> None:
    with pytest.raises(KeyError):
        create_intent_model("nope", cfg)


def test_load_missing_model_message(cfg: dict, tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="train_all.py --only intent"):
        load_intent_model(tmp_path / "missing", cfg)


# --- classical ------------------------------------------------------------------------

def test_tfidf_lr_smoke(tfidf_lr, val: IntentData) -> None:
    proba = tfidf_lr.predict_proba(val.pre)
    assert proba.shape == (len(val), 4)
    assert np.allclose(proba.sum(axis=1), 1.0)
    acc = np.mean(np.array(tfidf_lr.predict(val.pre)) == np.array(val.labels))
    assert acc >= 0.9
    assert len(tfidf_lr.train_info["grid"]) == 5          # C in {0.1, 0.5, 1, 2, 5}
    assert tfidf_lr.train_info["best_C"] in (0.1, 0.5, 1.0, 2.0, 5.0)
    assert tfidf_lr.estimator.class_weight == "balanced"


def test_tfidf_lr_save_load(tfidf_lr, cfg: dict, val: IntentData, tmp_path) -> None:
    tfidf_lr.save(tmp_path / "m")
    loaded = load_intent_model(tmp_path / "m", cfg)
    assert loaded.labels == tfidf_lr.labels
    assert np.allclose(loaded.predict_proba(val.pre), tfidf_lr.predict_proba(val.pre))


@pytest.mark.parametrize("name", ["tfidf_svm", "nb"])
def test_other_classical_models(name: str, cfg: dict, train: IntentData, val: IntentData) -> None:
    model = create_intent_model(name, cfg).fit(train, val)
    proba = model.predict_proba(val.pre)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.mean(np.array(model.predict(val.pre)) == np.array(val.labels)) >= 0.85
    grid_key = "alpha" if name == "nb" else "estimator__C"
    assert grid_key in model.train_info["best_params"]


def test_empty_input(tfidf_lr) -> None:
    assert tfidf_lr.predict_proba([]).shape == (0, 4)
    assert tfidf_lr.predict([]) == []


# --- word2vec + LR --------------------------------------------------------------------

class ToyKV:
    def __init__(self, words: list[str], dim: int = 8, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.table = {w: rng.normal(size=dim).astype(np.float32) for w in words}
        self.vector_size = dim

    def __contains__(self, w: str) -> bool:
        return w in self.table

    def __getitem__(self, w: str) -> np.ndarray:
        return self.table[w]


def test_w2v_lr(cfg: dict, train: IntentData, val: IntentData) -> None:
    from chatbot.nlu.intent_w2v import W2VIntentModel

    words = sorted({t for p in train.pre for t in p.corrected})
    model = W2VIntentModel("w2v_lr", cfg, kv=ToyKV(words, dim=32)).fit(train, val)
    assert np.mean(np.array(model.predict(val.pre)) == np.array(val.labels)) >= 0.8
    # an all-OOV utterance gets the zero vector, not an error
    assert np.allclose(model.features([FakePre.of("zzz qqq")]), 0.0)


# --- RNN ------------------------------------------------------------------------------

def test_digit_normalization_and_vocab() -> None:
    assert normalize_token("ord-12345") == NUM and normalize_token("refund") == "refund"
    vocab = build_vocab([["a", "b", "a"], ["a", "c"]], min_freq=2)
    assert vocab[:3] == ["<PAD>", "<UNK>", NUM] and vocab[3:] == ["a"]
    index = {w: i for i, w in enumerate(vocab)}
    assert encode(["a", "zzz"], index, 10) == [3, 1]
    assert encode([], index, 10) == [1]                   # empty -> [<UNK>], length >= 1
    assert len(encode(["a"] * 50, index, 40)) == 40


@pytest.mark.parametrize("cell,bi,pooling", [("gru", True, "last_max"), ("lstm", True, "last_max"), ("rnn", False, "last")])
def test_padding_does_not_change_output(cell: str, bi: bool, pooling: str) -> None:
    torch.manual_seed(0)
    net = RNNClassifier(20, 3, embedding_dim=8, hidden_dim=6, bidirectional=bi, cell=cell, pooling=pooling).eval()
    short = collate([([4, 5, 6], 0)])
    padded = collate([([4, 5, 6], 0), ([7, 8, 9, 10, 11, 12, 13], 1)])
    with torch.no_grad():
        a = net(short["ids"], short["lengths"])[0]
        b = net(padded["ids"], padded["lengths"])[0]
    assert torch.allclose(a, b, atol=1e-5)


def test_rnn_forward_returns_loss() -> None:
    net = RNNClassifier(20, 3, embedding_dim=8, hidden_dim=6)
    batch = collate([([4, 5], 0), ([6], 2)])
    out = net(**batch)
    assert out["loss"].ndim == 0 and out["logits"].shape == (2, 3)


def test_simple_rnn_hyper_parameters(cfg: dict) -> None:
    hp = RNNIntentModel.hyper_parameters(cfg, "simple_rnn")
    assert hp["cell"] == "rnn" and hp["bidirectional"] is False and hp["pooling"] == "last"
    assert RNNIntentModel.hyper_parameters(cfg, "bigru")["cell"] == "gru"


def test_bigru_trains_and_reloads(bigru, cfg: dict, val: IntentData, tmp_path) -> None:
    assert bigru.train_info["epochs_run"] >= 1
    proba = bigru.predict_proba(val.pre)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert np.mean(np.array(bigru.predict(val.pre)) == np.array(val.labels)) >= 0.7
    bigru.save(tmp_path / "rnn")
    loaded = load_intent_model(tmp_path / "rnn", cfg)
    loaded._device = torch.device("cpu")
    loaded.net.to("cpu")
    assert np.allclose(loaded.predict_proba(val.pre), proba, atol=1e-5)


def test_init_from_vectors() -> None:
    from chatbot.nlu.intent_rnn import init_from_vectors

    emb = torch.nn.Embedding(4, 8, padding_idx=0)
    kv = ToyKV(["hello"], dim=8)
    n = init_from_vectors(emb, ["<PAD>", "<UNK>", "<NUM>", "hello"], kv)
    assert n == 1
    assert torch.allclose(emb.weight[3], torch.from_numpy(kv["hello"]))
    assert torch.all(emb.weight[0] == 0)


# --- ensemble / OOS -------------------------------------------------------------------

def test_oos_decision_rule() -> None:
    labels = ["a", "b", OOS_LABEL]
    proba = np.array([[0.9, 0.05, 0.05],     # confident -> in scope
                      [0.4, 0.35, 0.25],     # low conf + low sim -> OOS
                      [0.4, 0.35, 0.25],     # low conf but similar to train -> in scope
                      [0.1, 0.2, 0.7]])      # predicted out_of_scope -> OOS
    sims = np.array([0.1, 0.1, 0.9, 0.9])
    flags = oos_decision(proba, labels, sims, OOSThresholds(0.5, 0.5))
    assert flags.tolist() == [False, True, False, True]
    assert final_labels(proba, labels, sims, OOSThresholds(0.5, 0.5)) == ["a", OOS_LABEL, "a", OOS_LABEL]


def test_tune_thresholds_finds_separating_values() -> None:
    labels = ["a", "b", OOS_LABEL]
    proba = np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 0.0], [0.5, 0.4, 0.1], [0.45, 0.45, 0.1]])
    gold = ["a", "b", OOS_LABEL, OOS_LABEL]
    sims = np.array([0.9, 0.9, 0.2, 0.2])
    thr, info = tune_thresholds(proba, labels, sims, gold, np.arange(0, 1.0, 0.1), np.arange(0, 1.0, 0.1),
                                OOSThresholds(0.45, 0.35))
    assert info["val_macro_f1"] == 1.0 and info["val_oos_recall"] == 1.0
    assert final_labels(proba, labels, sims, thr) == gold


def test_ensemble_handles_missing_member(cfg: dict, tfidf_lr, bigru, train: IntentData, val: IntentData, tmp_path) -> None:
    models_dir = tmp_path / "intent"
    tfidf_lr.save(models_dir / "tfidf_lr")
    bigru.save(models_dir / "bigru")
    ens = EnsembleIntentModel(cfg=cfg, member_names=["tfidf_lr", "bigru", "does_not_exist"])
    ens.load_members(models_dir)
    assert ens.missing == ["does_not_exist"] and set(ens.members) == {"tfidf_lr", "bigru"}
    for m in ens.members.values():                       # keep the test on the CPU
        if isinstance(m, RNNIntentModel):
            m._device = torch.device("cpu")
    ens.fit(train, val)
    assert set(ens.weights) == {"tfidf_lr", "bigru"}
    assert abs(sum(ens.weights.values()) - 1.0) < 1e-9
    preds = ens.predict_intents(val.pre[:5] + [FakePre.of("")])
    assert all(isinstance(p, IntentPrediction) for p in preds)
    assert len(preds[0].top_k) == 3 and set(preds[0].model_scores) == {"tfidf_lr", "bigru"}
    assert 0.0 <= preds[0].confidence <= 1.0
    assert np.mean(np.array(ens.predict(val.pre)) == np.array(val.labels)) >= 0.8

    ens.save(models_dir / "ensemble")
    assert (models_dir / "ensemble" / "ensemble.json").exists()


def test_ensemble_without_members_raises(cfg: dict, tmp_path) -> None:
    ens = EnsembleIntentModel(cfg=cfg, member_names=["nothing_here"])
    with pytest.raises(RuntimeError):
        ens.load_members(tmp_path)


def test_ensemble_skips_member_failing_at_inference(cfg: dict, tfidf_lr, val: IntentData) -> None:
    class Broken:
        labels = tfidf_lr.labels
        train_info: dict = {}

        def predict_proba(self, pre):
            raise RuntimeError("boom")

    ens = EnsembleIntentModel(cfg=cfg, members={"tfidf_lr": tfidf_lr, "broken": Broken()})  # type: ignore[dict-item]
    ens.labels = list(tfidf_lr.labels)
    probas = ens.member_probas(val.pre[:3])
    assert list(probas) == ["tfidf_lr"]


# --- evaluation helpers ---------------------------------------------------------------

def test_eval_helpers(tmp_path) -> None:
    gold = ["a", "b", OOS_LABEL, OOS_LABEL]
    pred = ["a", OOS_LABEL, OOS_LABEL, "b"]
    assert oos_precision_recall(gold, pred) == (0.5, 0.5)
    assert classification_metrics(gold, gold)["macro_f1"] == 1.0
    pairs = top_confused_pairs(gold, pred)
    assert {"gold": "b", "pred": OOS_LABEL, "count": 1} in pairs and len(pairs) == 2
    path = tmp_path / "r.csv"
    upsert_report(path, [{"model": "x", "clean_macro_f1": 0.5}, {"model": "y", "clean_macro_f1": 0.6}])
    table = upsert_report(path, [{"model": "x", "clean_macro_f1": 0.9}])
    assert sorted(table["model"]) == ["x", "y"]
    assert float(table.set_index("model").loc["x", "clean_macro_f1"]) == 0.9


# --- trained production classifier ----------------------------------------------------

@pytest.mark.slow
def test_production_classifier_on_real_messages() -> None:
    cfg = load_config()
    if not (intent_models_dir(cfg) / "ensemble" / "meta.json").exists():
        pytest.skip("models/intent/ensemble missing (run scripts/train_all.py --only intent ensemble)")
    from chatbot.nlu.intent_ensemble import load_intent_classifier
    from chatbot.preprocessing.preprocessor import Preprocessor

    clf = load_intent_classifier(cfg)
    pre = Preprocessor.from_config(cfg)
    cases = {"i want to cancel my order ORD-123456": "cancel_order",
             "where is my package?": "track_order",
             "i want my money back": "get_refund",
             "hello there": "greeting",
             "thanks a lot!": "thanks",
             "what's the capital of france?": OOS_LABEL}
    preds = clf.predict_intents([pre.process(t) for t in cases])
    got = {t: p.intent for t, p in zip(cases, preds)}
    assert sum(got[t] == want for t, want in cases.items()) >= 5, got


# --- class weights (spec §14) ---------------------------------------------------------

def test_class_weight_tensor() -> None:
    from chatbot.nlu.intent_rnn import class_weight_tensor

    labels = [0] * 100 + [1] * 25
    assert class_weight_tensor(labels, 2, "none") is None
    sq = class_weight_tensor(labels, 2, "sqrt_inv")
    bal = class_weight_tensor(labels, 2, "balanced")
    assert sq is not None and bal is not None
    assert torch.isclose(sq[1] / sq[0], torch.tensor(2.0)) and torch.isclose(bal[1] / bal[0], torch.tensor(4.0))
    assert torch.isclose(sq.mean(), torch.tensor(1.0)) and torch.isclose(bal.mean(), torch.tensor(1.0))
    with pytest.raises(ValueError):
        class_weight_tensor(labels, 2, "bogus")


def test_class_weights_change_loss_but_not_state_dict() -> None:
    torch.manual_seed(0)
    net = RNNClassifier(20, 2, embedding_dim=8, hidden_dim=6)
    batch = collate([([4, 5], 0), ([6], 1)])
    plain = net(**batch)["loss"].item()
    net.set_class_weights(torch.tensor([1.0, 5.0]))
    assert net(**batch)["loss"].item() != pytest.approx(plain)
    assert "class_weights" not in net.state_dict()          # training-only, checkpoints unchanged


def test_bigru_records_class_weights(bigru) -> None:
    w = bigru.train_info["class_weights"]
    assert w is not None and len(w) == len(bigru.labels)


# --- DistilBERT -----------------------------------------------------------------------

def test_distilbert_plan() -> None:
    from chatbot.nlu.intent_transformer import distilbert_plan

    off = {"intent": {"distilbert": {"enabled": False}}}
    on = {"intent": {"distilbert": {"enabled": True}}}
    assert distilbert_plan(off, cuda=True)[0] is False
    assert distilbert_plan(on, cuda=True)[0] is True
    ok, why = distilbert_plan(on, cuda=False)
    assert ok is False and "--force-distilbert" in why
    assert distilbert_plan(off, force=True, cuda=False)[0] is True


def test_train_all_distilbert_flag() -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("train_all", Path(__file__).resolve().parents[1] / "scripts" / "train_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    assert mod.parse_args(["--force-distilbert"]).force_distilbert is True
    c = {"intent": {"train_models": ["nb", "distilbert"], "distilbert": {"enabled": False}}}
    assert mod.intent_model_names(c) == ["nb"]
    c["intent"]["distilbert"]["force"] = True
    assert mod.intent_model_names(c) == ["nb", "distilbert"]


@pytest.mark.slow
def test_distilbert_tiny_fit(cfg: dict, train: IntentData, val: IntentData, tmp_path) -> None:
    from chatbot.nlu.intent_transformer import DistilBERTIntentModel

    c = copy.deepcopy(cfg)
    c["intent"]["distilbert"].update({"epochs": 1, "train_subset": None, "batch_size": 16})
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(c["intent"]["distilbert"]["model"], local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("DistilBERT not downloaded (scripts/download_resources.py)")
    model = DistilBERTIntentModel(cfg=c).fit(train, val)
    proba = model.predict_proba(val.pre)
    assert proba.shape == (len(val), 4) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    model.save(tmp_path / "db")
    assert np.allclose(load_intent_model(tmp_path / "db", c).predict_proba(val.pre), proba, atol=1e-4)
