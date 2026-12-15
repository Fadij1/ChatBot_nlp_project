"""Tests for the GPU-profile intent models (P-G1): RoBERTa/DeBERTa wrapper, joint model, bigru_gpu, ensemble_gpu.

Course topic: Transformers / NLP with Deep Learning — fine-tuning, sub-word
label alignment, calibration. No download: the encoders are tiny random BERTs
with a hand-written WordPiece vocabulary, trained on the CPU in seconds. The
``slow`` + ``gpu`` test loads the trained GPU production classifier.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import torch

from chatbot.config import load_config
from chatbot.evaluation.eval_intent import intent_errors_frame, proba_ece
from chatbot.nlu.intent_base import IntentData, intent_models_dir, load_intent_model
from chatbot.nlu.intent_ensemble import GPU_ENSEMBLE, OOS_LABEL, EnsembleIntentModel
from chatbot.nlu.intent_hf import HFIntentModel, add_mask_tokens, percentile_max_len, transformer_text
from chatbot.nlu.joint_model import IGNORE, JointIntentModel, JointIntentSlotModel, align_word_labels
from chatbot.nlu.intent_rnn import RNNIntentModel

WORDS = ("cancel my order where is package refund money back i want to the please how do a get track status "
         "of hello hi thanks weather joke tell me what capital france , . ? number email at for").split()


@dataclass
class FakePre:
    """Stand-in for PreprocessedText (raw / cleaned / masked / corrected fields)."""

    raw: str
    cleaned: str = ""
    masked: str = ""
    corrected: list[str] = field(default_factory=list)
    text_for_classical: str = ""
    text_for_neural: str = ""

    @classmethod
    def of(cls, text: str, masked: str | None = None) -> "FakePre":
        toks = text.lower().split()
        return cls(text, text, masked or text, toks, " ".join(toks), " ".join(toks))


TEMPLATES = {
    "cancel_order": ["cancel my order {n}", "i want to cancel my order {n}", "please cancel the order {n}"],
    "get_refund": ["i want a refund", "give me my money back", "how do i get a refund"],
    "track_order": ["where is my order {n}", "track my package", "status of order {n}"],
    OOS_LABEL: ["tell me a joke", "what is the weather", "what is the capital of france"],
}


def make_data(n: int, seed: int, split: str = "") -> IntentData:
    rng = random.Random(seed)
    pre, labels = [], []
    for intent, temps in TEMPLATES.items():
        for t in temps:
            for _ in range(n):
                num = str(rng.randint(100000, 999999))
                pre.append(FakePre.of(t.format(n=num), t.format(n="__ORDER__")))
                labels.append(intent)
    return IntentData(pre, labels, split=split)


@pytest.fixture(scope="module")
def tiny_bert_dir(tmp_path_factory) -> Path:
    """A saved tiny random BERT + WordPiece tokenizer (loadable with Auto* classes)."""
    from transformers import BertConfig, BertModel, BertTokenizer

    d = tmp_path_factory.mktemp("tiny_bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS, *[str(i) for i in range(10)], "##0", "##1", "##2",
             "##3", "##4", "##5", "##6", "##7", "##8", "##9", "__", "order"]
    vocab = list(dict.fromkeys(vocab))
    tok = BertTokenizer(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    tok.save_pretrained(d)
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=64)).save_pretrained(d)
    return d


@pytest.fixture(scope="module")
def cfg(tiny_bert_dir: Path, tmp_path_factory) -> dict:
    c = copy.deepcopy(load_config())
    c["hardware"] = {**c["hardware"], "device": "cpu", "precision": "fp32", "profile": "gpu"}
    c["paths"] = {**c["paths"], "models": str(tmp_path_factory.mktemp("models")),
                  "reports": str(tmp_path_factory.mktemp("reports"))}
    common = {"batch_size": 16, "epochs": 25, "patience": 25, "warmup_ratio": 0.0, "predict_batch_size": 32,
              "label_smoothing": 0.0}
    c["gpu"]["intent_roberta"] = {**c["gpu"]["intent_roberta"], **common, "model": str(tiny_bert_dir), "lr_grid": [5e-3]}
    c["gpu"]["joint"] = {**c["gpu"]["joint"], **common, "encoder": str(tiny_bert_dir), "lr": 5e-3, "max_len": 32}
    c["gpu"]["bigru"] = {**c["gpu"]["bigru"], "embedding_dim": 16, "hidden_dim": 16, "num_layers": 1, "batch_size": 16,
                         "epochs": 3, "patience": 3, "lr": 0.01}
    c["intent"]["rnn"] = {**c["intent"]["rnn"], "init_from_word2vec": False, "min_freq": 1}
    return c


@pytest.fixture(scope="module")
def train() -> IntentData:
    return make_data(6, 1, "train")


@pytest.fixture(scope="module")
def val() -> IntentData:
    return make_data(2, 2, "val")


SLOT_ROWS = [
    {"tokens": ["cancel", "my", "order", "123456"], "tags": ["O", "O", "O", "B-order_number"], "intent": "cancel_order"},
    {"tokens": ["where", "is", "order", "654321"], "tags": ["O", "O", "O", "B-order_number"], "intent": "track_order"},
    {"tokens": ["123456"], "tags": ["B-order_number"], "intent": "inform"},
    {"tokens": ["my", "email", "a@b.com"], "tags": ["O", "O", "B-email"], "intent": "inform"},
] * 6


# --- text / tokenizer helpers -----------------------------------------------------------

def test_transformer_text_turns_masks_into_special_tokens() -> None:
    pre = FakePre.of("cancel ORD-100234", masked="cancel order __ORDER__ for __EMAIL__")
    assert transformer_text(pre) == "cancel order [ORDER] for [EMAIL]"
    assert transformer_text("mail me at sara.ali@gmail.com") == "mail me at [EMAIL]"


def test_percentile_max_len() -> None:
    assert percentile_max_len([5] * 99 + [300]) == 8           # p99 of mostly-5 -> rounded up to 8
    assert percentile_max_len(list(range(1, 60))) == 64
    assert percentile_max_len([500] * 10) == 128               # capped
    assert percentile_max_len([]) == 8


def test_mask_tokens_are_single_tokens(tiny_bert_dir: Path) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_bert_dir)
    assert add_mask_tokens(tok) == 6
    ids = tok("cancel order [ORDER] for [EMAIL]")["input_ids"]
    pieces = tok.convert_ids_to_tokens(ids)
    assert "[ORDER]" in pieces and "[EMAIL]" in pieces and "[UNK]" not in pieces
    assert add_mask_tokens(tok) == 0                            # idempotent


def test_align_word_labels_first_subword_only() -> None:
    # word_ids of "[CLS] can ##cel order 12 ##34 [SEP]"
    word_ids = [None, 0, 0, 1, 2, 2, None]
    assert align_word_labels(word_ids, [5, 0, 7]) == [IGNORE, 5, IGNORE, 0, 7, IGNORE, IGNORE]
    assert align_word_labels(word_ids, None) == [IGNORE] * 7


def test_alignment_with_real_tokenizer(tiny_bert_dir: Path) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_bert_dir)
    words = ["cancel", "order", "123456"]
    enc = tok(words, is_split_into_words=True)
    labels = align_word_labels(enc.word_ids(), [0, 0, 1])
    kept = [lab for lab in labels if lab != IGNORE]
    assert kept == [0, 0, 1]                                    # exactly one label per word
    first_number_piece = enc.word_ids().index(2)
    assert labels[first_number_piece] == 1


# --- RoBERTa / DeBERTa wrapper (tiny BERT stand-in) ---------------------------------------

@pytest.fixture(scope="module")
def hf_model(cfg: dict, train: IntentData, val: IntentData) -> HFIntentModel:
    torch.manual_seed(0)
    return HFIntentModel("roberta", cfg).fit(train, val)


def test_hf_intent_model_trains_and_calibrates(hf_model: HFIntentModel, val: IntentData) -> None:
    info = hf_model.train_info
    assert len(hf_model.tokenizer) > 0 and "[ORDER]" in hf_model.tokenizer.get_vocab()
    assert hf_model.net.get_input_embeddings().num_embeddings == len(hf_model.tokenizer)   # resized
    assert info["val_macro_f1"] > 0.5 and info["epochs_run"] >= 1
    assert 0.05 <= hf_model.temperature <= 20 and "val_ece_after" in info
    proba = hf_model.predict_proba(val.pre)
    assert proba.shape == (len(val), 4) and np.allclose(proba.sum(axis=1), 1.0)
    assert not (Path(load_config_models(hf_model)) / "roberta" / "trainer").exists()          # checkpoints removed


def load_config_models(model) -> Path:
    return intent_models_dir(model.cfg)


def test_hf_intent_model_save_load_roundtrip(hf_model: HFIntentModel, val: IntentData, cfg: dict, tmp_path: Path) -> None:
    hf_model.save(tmp_path / "rob")
    loaded = load_intent_model(tmp_path / "rob", cfg=cfg)
    assert isinstance(loaded, HFIntentModel)
    assert loaded.temperature == pytest.approx(hf_model.temperature) and loaded.max_len == hf_model.max_len
    assert np.allclose(loaded.predict_proba(val.pre), hf_model.predict_proba(val.pre), atol=1e-5)


def test_deberta_needs_bf16(cfg: dict) -> None:
    model = HFIntentModel("deberta", cfg)
    assert model.hp["precision"] == "bf16" and model.hardware_cfg()["precision"] == "bf16"


# --- joint intent + slot model --------------------------------------------------------------

def test_joint_module_loss_ignores_missing_labels() -> None:
    from transformers import BertConfig, BertModel

    enc = BertModel(BertConfig(vocab_size=30, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                               intermediate_size=32), add_pooling_layer=False)
    net = JointIntentSlotModel(enc, n_intents=3, n_tags=4)
    ids, mask = torch.randint(1, 30, (2, 5)), torch.ones(2, 5, dtype=torch.long)
    only_slots = net(ids, mask, torch.full((2,), IGNORE), torch.randint(0, 4, (2, 5)))
    only_intent = net(ids, mask, torch.tensor([0, 2]), torch.full((2, 5), IGNORE))
    assert torch.isfinite(only_slots["loss"]) and torch.isfinite(only_intent["loss"])
    assert only_slots["intent_logits"].shape == (2, 3) and only_slots["slot_logits"].shape == (2, 5, 4)
    only_intent["loss"].backward()                       # graph is intact


@pytest.fixture(scope="module")
def joint(cfg: dict, train: IntentData, val: IntentData) -> JointIntentModel:
    torch.manual_seed(0)
    return JointIntentModel("joint", cfg).fit(train, val, slot_train=SLOT_ROWS, slot_val=SLOT_ROWS[:4])


def test_joint_model_trains(joint: JointIntentModel, val: IntentData) -> None:
    info = joint.train_info
    assert joint.tags[0] == "O" and "B-order_number" in joint.tags
    assert info["train_rows"] == {"slot": len(SLOT_ROWS), "intent": 72}
    assert 0 <= info["val_metric"] <= 1 and "val_slot_entity_f1" in info
    proba = joint.predict_proba(val.pre)
    assert proba.shape == (len(val), 4) and np.allclose(proba.sum(axis=1), 1.0)
    tags = joint.predict_tags([["cancel", "my", "order", "123456"], ["hi"]])
    assert [len(t) for t in tags] == [4, 1] and all(t in joint.tags for row in tags for t in row)
    scores = joint.slot_scores(SLOT_ROWS[:4])
    assert 0 <= scores["slot_entity_f1"] <= 1


def test_joint_model_save_load(joint: JointIntentModel, val: IntentData, cfg: dict, tmp_path: Path) -> None:
    joint.save(tmp_path / "joint")
    loaded = load_intent_model(tmp_path / "joint", cfg=cfg)
    assert isinstance(loaded, JointIntentModel) and loaded.tags == joint.tags
    assert np.allclose(loaded.predict_proba(val.pre), joint.predict_proba(val.pre), atol=1e-5)


def test_joint_val_dataset_refuses_augmentation(cfg: dict) -> None:
    from chatbot.nlu.joint_model import _JointDataset

    with pytest.raises(ValueError):
        _JointDataset(JointIntentModel("joint", cfg), [], [], "val", refill=True)


# --- bigru_gpu ----------------------------------------------------------------------------

def test_bigru_gpu_hyper_parameters() -> None:
    c = load_config()
    hp = RNNIntentModel.hyper_parameters(c, "bigru_gpu")
    assert hp["embedding_dim"] == 300 and hp["hidden_dim"] == 256 and hp["num_layers"] == 2
    assert hp["w2v_vectors"] == "sg_gpu" and hp["calibrate"] is True
    assert hp["class_weights"] == c["intent"]["rnn"]["class_weights"]       # inherited from intent.rnn
    assert RNNIntentModel.hyper_parameters(c, "bigru")["calibrate"] is False


def test_bigru_gpu_calibrated_roundtrip(cfg: dict, train: IntentData, val: IntentData, tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = RNNIntentModel("bigru_gpu", cfg, device="cpu").fit(train, val)
    assert "temperature" in model.train_info and model.temperature > 0
    model.save(tmp_path / "bg")
    assert (tmp_path / "bg" / "calibration.json").exists()
    loaded = load_intent_model(tmp_path / "bg", cfg=cfg)
    assert loaded.temperature == pytest.approx(model.temperature)
    assert np.allclose(loaded.predict_proba(val.pre), model.predict_proba(val.pre), atol=1e-6)


# --- multi-seed driver ------------------------------------------------------------------------

def test_train_intent_multiseed_keeps_best_val_run(cfg: dict, train: IntentData, val: IntentData, tmp_path: Path) -> None:
    from chatbot.nlu.intent_gpu import train_intent_multiseed

    data = {"train": train, "val": val, "test": make_data(2, 3, "test"), "noisy": make_data(1, 4, "noisy")}
    model, report = train_intent_multiseed("bigru_gpu", cfg, data, seeds=[42, 7], csv_path=tmp_path / "gpu.csv")
    final = intent_models_dir(cfg) / "bigru_gpu"
    assert (final / "meta.json").exists() and not (final / "runs").exists()
    assert sorted(p.name for p in (final / "seeds").iterdir()) == ["seed_42.json", "seed_7.json", "summary.json"]
    assert report.best_seed == max(report.runs, key=lambda r: r.val_metric).seed
    assert {"clean_macro_f1", "noisy_macro_f1", "clean_ece", "clean_ece_uncalibrated"} <= set(report.test_mean)
    assert model.train_info["multiseed"]["best_seed"] == report.best_seed
    assert len((tmp_path / "gpu.csv").read_text(encoding="utf-8").strip().splitlines()) == 3   # header + 2 runs


# --- ensemble_gpu -----------------------------------------------------------------------------

def test_ensemble_gpu_defaults_and_tie_break(cfg: dict) -> None:
    ens = EnsembleIntentModel(name=GPU_ENSEMBLE, cfg=cfg)
    assert ens.member_names == list(cfg["intent"]["gpu_ensemble_members"])
    assert ens.initial_weights == cfg["intent"]["gpu_ensemble_members"]
    ens.labels = ["a", "b"]
    same = np.array([[0.9, 0.1], [0.2, 0.8]])                          # all members agree -> every weight ties
    probas = {n: same for n in ens.member_names}
    weights, f1 = ens._tune_weights(probas, ["a", "b"], 0.1)
    assert f1 == 1.0
    assert weights == pytest.approx(cfg["intent"]["gpu_ensemble_members"])   # ties -> the start weights


def test_gpu_ensemble_spec_prefers_better_transformer(cfg: dict) -> None:
    from chatbot.nlu.intent_gpu import gpu_ensemble_spec
    from chatbot.utils.io import write_json

    root = intent_models_dir(cfg)
    for name, f1 in (("roberta", 0.97), ("deberta", 0.98)):
        write_json(root / name / "meta.json", {"name": name, "labels": [], "train_info": {"val_macro_f1": f1}})
    members, weights = gpu_ensemble_spec(cfg)
    assert members[0] == "deberta" and weights["deberta"] == pytest.approx(0.6)
    write_json(root / "deberta" / "meta.json", {"name": "deberta", "labels": [], "train_info": {"val_macro_f1": 0.9}})
    assert gpu_ensemble_spec(cfg)[0][0] == "roberta"


def test_load_intent_classifier_falls_back_without_gpu_models(cfg: dict, monkeypatch) -> None:
    from chatbot.nlu import intent_ensemble

    monkeypatch.setattr("chatbot.hw.cuda_available", lambda: True)
    assert intent_ensemble._load_gpu_classifier(cfg) is None       # nothing trained in the tmp models dir
    monkeypatch.setattr("chatbot.hw.cuda_available", lambda: False)
    assert intent_ensemble._load_gpu_classifier(cfg) is None


# --- reports ------------------------------------------------------------------------------------

def test_intent_errors_frame_and_ece() -> None:
    labels = ["a", "b", "c"]
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.6, 0.3, 0.1]])
    gold, pred = ["a", "b", "b"], ["a", "b", "a"]
    df = intent_errors_frame(["x", "y", "z"], gold, pred, proba, labels)
    errors = df[df["kind"] == "error"]
    assert list(errors["text"]) == ["z"] and errors.iloc[0]["top3"].startswith("a:0.600")
    pairs = df[df["kind"] == "confused_pair"]
    assert list(zip(pairs["gold"], pairs["pred"], pairs["count"])) == [("b", "a", 1)]
    assert 0.0 <= proba_ece(proba, labels, gold) <= 1.0


# --- trained GPU production classifier ------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_production_classifier_on_real_messages() -> None:
    real = load_config()
    if not (intent_models_dir(real) / GPU_ENSEMBLE / "meta.json").exists():
        pytest.skip("models/intent/ensemble_gpu missing (run scripts/train_all.py --profile gpu)")
    from chatbot.nlu.intent_ensemble import load_intent_classifier
    from chatbot.preprocessing.preprocessor import Preprocessor

    clf = load_intent_classifier(real, profile="gpu")
    assert clf.name == GPU_ENSEMBLE
    pre = Preprocessor.from_config(real)
    cases = {"i want to cancel my order ORD-123456": "cancel_order",
             "where is my package?": "track_order",
             "i want my money back": "get_refund",
             "hello there": "greeting",
             "thanks a lot!": "thanks",
             "my NovaBook Pro 14 screen keeps flickering": "technical_issue",
             "what's the capital of france?": OOS_LABEL}
    preds = clf.predict_intents([pre.process(t) for t in cases])
    got = {t: p.intent for t, p in zip(cases, preds)}
    assert sum(got[t] == want for t, want in cases.items()) >= 6, got


def test_gpu_ensemble_oos_similarity_with_biencoder(cfg: dict, train: IntentData, monkeypatch) -> None:
    """intent.gpu_oos_similarity = biencoder: the similarity test embeds with the (stub) bi-encoder, not MiniLM."""

    class StubBi:
        def encode(self, texts):
            vecs = np.array([[float("cancel" in t), float("refund" in t) + float("money" in t),
                              float("track" in t) + float("where" in t) + float("status" in t), float("joke" in t), 0.1]
                             for t in texts], dtype=np.float32)
            return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    c = copy.deepcopy(cfg)
    c["intent"]["gpu_oos_similarity"] = "biencoder"
    ens = EnsembleIntentModel(name=GPU_ENSEMBLE, cfg=c, member_names=[])
    assert ens._wants_biencoder()
    monkeypatch.setattr(EnsembleIntentModel, "_biencoder", lambda self: StubBi())
    texts = [p.text_for_neural for p in train.pre]
    ens.sim.fit(train, StubBi().encode(texts))
    ens.sim.encoder = "biencoder"
    assert ens.sim.kind == "biencoder" and ens._embeddings(train.pre[:2]) is None     # no MiniLM needed
    sims, kind = ens.max_similarity([FakePre.of("cancel my order 123456"), FakePre.of("tell me a joke")], None)
    assert kind == "biencoder" and sims[0] == pytest.approx(1.0, abs=1e-5) and sims[1] < sims[0]
    single = EnsembleIntentModel(name="ensemble", cfg=c, member_names=[])
    assert not single._wants_biencoder()                                             # only the GPU ensemble
