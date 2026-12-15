"""Tests for the GPU-profile slot taggers (P-G2): BERT token classification and the joint slot head.

Course topic: Transformers / NLP with Deep Learning — token classification with
sub-word label alignment (spec §18.12: "a misalignment silently ruins slot F1 —
unit-test the alignment"), offset mapping, production-tagger selection. No
download: the encoder is a tiny random cased BERT with a hand-written WordPiece
vocabulary, trained on the CPU in seconds. The ``slow`` + ``gpu`` tests load
the trained taggers.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from chatbot.config import load_config
from chatbot.evaluation.eval_slots import comparison_frame
from chatbot.nlu import slot_base
from chatbot.nlu.entity_extractor import EntityExtractor
from chatbot.nlu.regex_entities import Entity
from chatbot.nlu.slot_base import (
    IGNORE_INDEX,
    align_word_labels,
    choose_gpu_tagger,
    first_subword_predictions,
    load_slot_tagger,
    production_tagger_name,
    subword_char_spans,
)
from chatbot.nlu.slot_transformer import BertSlotTagger, JointSlotTagger, spans_to_entities
from chatbot.utils.io import write_json

WORDS = ("cancel order please where is my name i am ship to deliver email at the , . - @ ORD com gmail yahoo "
         "Sara Ali Omar Khaled Cairo Giza Port Said sara omar").split()


def row(tokens: str, tags: str, intent: str = "x") -> dict:
    return {"tokens": tokens.split(), "tags": tags.split(), "intent": intent}


TRAIN = [
    row("cancel order ORD-100234 please", "O O B-order_number O"),
    row("where is order ORD-100555", "O O O B-order_number"),
    row("my name is Sara Ali", "O O O B-customer_name I-customer_name"),
    row("i am Omar Khaled", "O O B-customer_name I-customer_name"),
    row("ship to Cairo", "O O B-city"),
    row("deliver to Giza please", "O O B-city O"),
] * 8
VAL = TRAIN[:6]


@pytest.fixture(scope="module")
def tiny_bert_dir(tmp_path_factory) -> Path:
    """A saved tiny random CASED BERT + WordPiece tokenizer (digits split into ##pieces)."""
    from transformers import BertConfig, BertModel, BertTokenizer

    d = tmp_path_factory.mktemp("tiny_bert_cased")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS, *[str(i) for i in range(10)],
             *[f"##{i}" for i in range(10)]]
    vocab = list(dict.fromkeys(vocab))
    BertTokenizer(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=False).save_pretrained(d)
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
    c["gpu"]["slots_bert"] = {**c["gpu"]["slots_bert"], "model": str(tiny_bert_dir), "max_len": 32, "batch_size": 8,
                              "epochs": 40, "patience": 40, "warmup_ratio": 0.0, "lr_grid": [1e-2],
                              "dynamic_refill": False, "predict_batch_size": 4}
    c["gpu"]["joint"] = {**c["gpu"]["joint"], "encoder": str(tiny_bert_dir), "max_len": 32, "predict_batch_size": 4}
    return c


@pytest.fixture(scope="module")
def tok(tiny_bert_dir: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tiny_bert_dir)


# --- alignment (spec §18.12) ---------------------------------------------------------------------

def test_alignment_labels_first_subword_of_every_word(tok) -> None:
    words = ["cancel", "order", "ORD-100234", "please"]
    enc = tok(words, is_split_into_words=True)
    pieces = tok.convert_ids_to_tokens(enc["input_ids"])
    assert "[UNK]" not in pieces and "##0" in pieces              # "ORD-100234" -> ORD - 1 ##0 ##0 ##2 ##3 ##4
    labels = align_word_labels(enc.word_ids(), [0, 0, 7, 0])
    assert [lab for lab in labels if lab != IGNORE_INDEX] == [0, 0, 7, 0]
    first = enc.word_ids().index(2)
    assert labels[first] == 7
    assert all(lab == IGNORE_INDEX for pos, lab in enumerate(labels) if enc.word_ids()[pos] == 2 and pos != first)
    assert labels[0] == IGNORE_INDEX and labels[-1] == IGNORE_INDEX     # [CLS], [SEP]


def test_alignment_with_truncation(tok) -> None:
    words = ["ship", "to", "ORD-100234", "Cairo"]
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=6)
    labels = align_word_labels(enc.word_ids(), [0, 0, 1, 2])
    surviving = sorted({w for w in enc.word_ids() if w is not None})
    assert [lab for lab in labels if lab != IGNORE_INDEX] == [[0, 0, 1, 2][w] for w in surviving]
    assert 3 not in surviving                                     # "Cairo" was cut


def test_bert_encode_aligns_labels(cfg: dict, tok) -> None:
    tagger = BertSlotTagger("bert", cfg, device="cpu")
    tagger.tokenizer, tagger.tags = tok, ["O", "B-order_number", "I-order_number"]
    item = tagger.encode(["cancel", "ORD-100234"], ["O", "B-order_number"])
    assert [lab for lab in item["labels"] if lab != IGNORE_INDEX] == [0, 1]
    assert len(item["labels"]) == len(item["input_ids"])
    assert all(lab == IGNORE_INDEX for lab in tagger.encode(["cancel"])["labels"])


def test_refill_dataset_keeps_alignment(cfg: dict, tok) -> None:
    from chatbot.training.augment import SlotExample, SlotRefillDataset, load_slot_values

    tagger = BertSlotTagger("bert", cfg, device="cpu")
    tagger.tokenizer = tok
    slots = sorted({t[2:] for r in TRAIN for t in r["tags"] if t != "O"})
    tagger.tags = ["O", *sorted(f"{p}-{s}" for s in slots for p in ("B", "I"))]
    examples = [SlotExample(r["tokens"], r["tags"]) for r in TRAIN[:6]]
    ds = SlotRefillDataset(examples, load_slot_values(), tagger.encode, split="train", p_word=0.1, seed=42)
    for epoch in (1, 2):
        ds.set_epoch(epoch)
        for i in range(len(ds)):
            ex, item = ds.example(i), ds[i]
            kept = [lab for lab in item["labels"] if lab != IGNORE_INDEX]
            assert kept == [tagger.tag_index[t] for t in ex.tags][:len(kept)]
    with pytest.raises(ValueError):
        SlotRefillDataset(examples, {}, tagger.encode, split="val")


# --- inference helpers -----------------------------------------------------------------------------

def test_first_subword_predictions_repairs_bio_and_marks_truncation() -> None:
    tags = ["O", "B-city", "I-city"]
    word_ids = [None, 0, 1, 1, 2, None]
    probs = np.array([[1, 0, 0], [0.9, 0.05, 0.05], [0.1, 0.1, 0.8], [0.9, 0.05, 0.05], [0.2, 0.1, 0.7],
                      [1, 0, 0]], dtype=float)
    out_tags, out_probs, first = first_subword_predictions(word_ids, probs, 4, tags)
    assert out_tags == ["O", "B-city", "I-city", "O"]              # I-city after O -> B-city; word 3 truncated
    assert out_probs == pytest.approx([0.9, 0.8, 0.7, 0.0])
    assert first == [1, 2, 4, None]


def test_subword_char_spans_and_entities_keep_original_whitespace() -> None:
    text = "ship to Port   Said now"
    word_spans = [(0, 4), (5, 7), (8, 12), (15, 19), (20, 23)]
    word_ids = [None, 0, 1, 2, 3, 3, 4, None]
    offsets = [(0, 0), (0, 4), (0, 2), (0, 4), (0, 2), (2, 4), (0, 3), (0, 0)]
    assert subword_char_spans(word_ids, offsets, word_spans) == word_spans
    ents = spans_to_entities(text, word_spans, word_ids, offsets, ["O", "O", "B-city", "I-city", "O"],
                             [1.0, 1.0, 0.9, 0.7, 1.0], "tagger:bert")
    assert len(ents) == 1
    e = ents[0]
    assert (e.slot, e.value, e.start, e.end, e.source) == ("city", "Port   Said", 8, 19, "tagger:bert")
    assert e.confidence == pytest.approx(0.8)


# --- BERT tagger (tiny stand-in) ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def bert(cfg: dict) -> BertSlotTagger:
    torch.manual_seed(0)
    return BertSlotTagger("bert", cfg, device="cpu").fit(TRAIN, VAL)


def test_bert_tagger_trains(bert: BertSlotTagger) -> None:
    info = bert.train_info
    assert info["val_entity_f1"] >= 0.9 and info["device"] == "cpu" and info["precision"] == "fp32"
    assert bert.tags[0] == "O" and info["history"]
    assert {"B-order_number", "I-order_number", "B-city", "I-city"} <= set(bert.tags)   # every slot gets B- and I-
    toks = [["ship", "to", "Giza"], ["i", "am", "Sara", "Ali"], []]
    assert bert.predict_tags(toks) == [["O", "O", "B-city"], ["O", "O", "B-customer_name", "I-customer_name"], []]
    tags, probs = bert.predict(toks[:1])[0]
    assert len(probs) == 3 and all(0.0 <= p <= 1.0 for p in probs)


def test_bert_tag_text_offsets(bert: BertSlotTagger) -> None:
    text = "please  deliver to   Giza"
    ents = bert.tag_text(text)
    assert [(e.slot, e.value, text[e.start:e.end]) for e in ents] == [("city", "Giza", "Giza")]
    assert ents[0].source == "tagger:bert" and 0.0 < ents[0].confidence <= 1.0
    assert bert.tag_text("") == []


def test_bert_save_load_roundtrip(bert: BertSlotTagger, cfg: dict, tmp_path: Path) -> None:
    bert.save(tmp_path / "bert")
    loaded = load_slot_tagger(tmp_path / "bert", cfg=cfg)
    assert isinstance(loaded, BertSlotTagger) and loaded.tags == bert.tags
    toks = [["cancel", "order", "ORD-100234", "please"], ["i", "am", "Omar", "Khaled"]]
    assert loaded.predict_tags(toks) == bert.predict_tags(toks)
    assert loaded.train_info["val_entity_f1"] == bert.train_info["val_entity_f1"]


def test_train_bert_multiseed_keeps_best_val_run(cfg: dict) -> None:
    from chatbot.nlu.slot_transformer import train_bert_multiseed

    c = copy.deepcopy(cfg)
    c["gpu"]["slots_bert"]["epochs"] = 3
    reports = Path(c["paths"]["reports"])
    tagger, report = train_bert_multiseed(c, TRAIN, VAL, VAL, seeds=[42, 1337], lr_grid=[5e-3, 1e-3],
                                          csv_path=reports / "gpu_training.csv")
    final = slot_base.slot_models_dir(c) / "bert"
    assert not (final / "runs").exists() and (final / "hf").exists()
    assert {p.name for p in (final / "seeds").iterdir()} >= {"seed_42.json", "seed_1337.json", "summary.json"}
    assert report.lr in (5e-3, 1e-3) and len(report.runs) == 2 and "entity_f1" in report.test_mean
    best = max(report.runs, key=lambda r: r.val_metric)
    assert report.best_seed == best.seed
    meta = json.loads((final / "meta.json").read_text(encoding="utf-8"))
    assert meta["train_info"]["multiseed"]["best_seed"] == best.seed and len(meta["train_info"]["multiseed"]["lr_search"]) == 2
    assert isinstance(tagger, BertSlotTagger)
    assert len((reports / "gpu_training.csv").read_text(encoding="utf-8").strip().splitlines()) == 1 + 3


# --- joint slot head as a tagger -----------------------------------------------------------------------

def test_joint_slot_tagger_wraps_slot_head(cfg: dict, tiny_bert_dir: Path) -> None:
    from transformers import AutoTokenizer

    from chatbot.nlu.joint_model import JointIntentModel

    torch.manual_seed(0)
    joint = JointIntentModel("joint", cfg)
    joint.labels = ["cancel_order", "track_order"]
    joint.tags = ["O", "B-city", "I-city"]
    joint.tag_index = {t: i for i, t in enumerate(joint.tags)}
    joint.tokenizer = AutoTokenizer.from_pretrained(tiny_bert_dir)
    joint.net = joint._build_net()
    joint._device = torch.device("cpu")
    tagger = JointSlotTagger(cfg=cfg, model=joint)
    assert tagger.name == "joint" and tagger.tags == joint.tags
    toks = [["ship", "to", "Port", "Said"], [], ["ORD-100234"]]
    preds = tagger.predict(toks)
    assert [len(t) for t, _ in preds] == [4, 0, 1]
    assert tagger.predict_tags(toks) == joint.predict_tags(toks)
    text = "ship to Port Said"
    for e in tagger.tag_text(text):
        assert text[e.start:e.end] == e.value and e.source == "tagger:joint"
    with pytest.raises(NotImplementedError):
        tagger.fit(TRAIN, VAL)


def test_joint_tagger_missing_model(cfg: dict) -> None:
    with pytest.raises(FileNotFoundError, match="--only joint"):
        load_slot_tagger("joint", cfg=cfg)


# --- production tagger selection -------------------------------------------------------------------------

def _fake_trained(models: Path, bert_f1: float | None, joint_f1: float | None) -> None:
    if bert_f1 is not None:
        write_json(models / "slots" / "bert" / "meta.json", {"name": "bert", "tags": ["O"],
                                                             "train_info": {"val_entity_f1": bert_f1}})
    if joint_f1 is not None:
        write_json(models / "intent" / "joint" / "meta.json", {"name": "joint",
                                                               "train_info": {"val_slot_entity_f1": joint_f1}})


@pytest.fixture()
def sel_cfg(tmp_path: Path, monkeypatch) -> dict:
    from chatbot import hw

    monkeypatch.setattr(hw, "cuda_available", lambda: True)
    c = copy.deepcopy(load_config())
    c["paths"] = {**c["paths"], "models": str(tmp_path)}
    c["hardware"] = {**c["hardware"], "profile": "gpu"}
    c["slots"] = {**c["slots"], "production_tagger": "bilstm", "gpu_production_tagger": "auto"}
    return c


def test_production_tagger_auto_picks_better_val(sel_cfg: dict, tmp_path: Path) -> None:
    assert production_tagger_name(sel_cfg) == "bilstm"             # nothing trained -> CPU tagger
    _fake_trained(tmp_path, 0.990, None)
    assert production_tagger_name(sel_cfg) == "bert"
    _fake_trained(tmp_path, None, 0.995)
    assert choose_gpu_tagger(sel_cfg) == "joint" and production_tagger_name(sel_cfg) == "joint"
    _fake_trained(tmp_path, 0.995, None)
    assert production_tagger_name(sel_cfg) == "bert"               # tie -> bert
    assert production_tagger_name(sel_cfg, profile="cpu") == "bilstm"


def test_production_tagger_explicit_alias_and_no_cuda(sel_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    from chatbot import hw

    sel_cfg["slots"]["gpu_production_tagger"] = "transformer"
    assert production_tagger_name(sel_cfg) == "bilstm"             # BERT not trained
    _fake_trained(tmp_path, 0.9, 0.99)
    assert production_tagger_name(sel_cfg) == "bert"               # explicit choice wins over a better joint
    monkeypatch.setattr(hw, "cuda_available", lambda: False)
    assert production_tagger_name(sel_cfg) == "bilstm"             # rule R4: CPU fallback


def test_extractor_falls_back_to_cpu_tagger(sel_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    _fake_trained(tmp_path, 0.99, None)
    calls: list[str] = []

    class Stub:
        name = "bilstm"

        def tag_text(self, text: str) -> list[Entity]:
            return [Entity("city", "Port Said", "Port Said", 11, 20, "tagger:bilstm", 0.97)]

    def fake_load(name, cfg=None):
        calls.append(str(name))
        if name == "bert":
            raise OSError("broken checkpoint")
        return Stub()

    monkeypatch.setattr(slot_base, "load_slot_tagger", fake_load)
    ex = EntityExtractor(sel_cfg, use_ner=False)
    assert ex.extract("ship it to Port Said")["city"].normalized == "Port Said"
    assert calls == ["bert", "bilstm"]


def test_extractor_without_any_tagger(sel_cfg: dict, monkeypatch) -> None:
    def broken(name, cfg=None):
        raise FileNotFoundError(name)

    monkeypatch.setattr(slot_base, "load_slot_tagger", broken)
    ex = EntityExtractor(sel_cfg, use_ner=False)
    assert ex.tagger is None
    assert ex.extract("cancel ORD-100234")["order_number"].normalized == "ORD-100234"


# --- reports --------------------------------------------------------------------------------------------

def test_comparison_frame_is_wide_per_slot() -> None:
    rows = [{"model": m, "slot": s, "f1": f, "support": n}
            for m, vals in {"hmm": (0.95, 0.9, 1.0), "bert": (0.99, 1.0, 0.98)}.items()
            for s, f, n in zip(("ALL", "city", "email"), vals, (30, 10, 20))]
    df = comparison_frame(rows)
    assert list(df.index) == ["ALL", "city", "email"] and list(df.columns) == ["hmm", "bert", "support"]
    assert df.loc["city", "bert"] == 1.0 and df.loc["email", "support"] == 20


def test_train_all_has_slots_bert_step() -> None:
    spec = importlib.util.spec_from_file_location("train_all", Path(__file__).resolve().parents[1] / "scripts" / "train_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    steps = list(mod.STEPS)
    assert steps.index("slots") < steps.index("slots_bert") < steps.index("joint")
    assert mod.E3_TARGET["bert"] == 0.95 and mod.E3_TARGET["joint"] == 0.95


# --- trained taggers (E3, GPU target) ----------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", ["bert", "joint"])
def test_trained_gpu_tagger_entity_f1(name: str) -> None:
    from chatbot.evaluation.metrics import entity_prf
    from chatbot.nlu.slot_base import load_slot_split, trained_tagger_val_f1

    if trained_tagger_val_f1(None, name) is None:
        pytest.skip(f"{name} not trained (python scripts/train_all.py --profile gpu --only slots_bert joint)")
    tagger = load_slot_tagger(name)
    test = load_slot_split("test")
    overall, _ = entity_prf([r["tags"] for r in test], tagger.predict_tags([r["tokens"] for r in test]))
    assert overall.f1 >= 0.95


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_extractor_on_real_messages() -> None:
    cfg = load_config()
    if cfg["hardware"].get("profile") != "gpu" or choose_gpu_tagger(cfg) is None:
        pytest.skip("GPU profile with a trained GPU slot tagger needed")
    ex = EntityExtractor(cfg, use_ner=False)
    assert ex.tagger is not None and ex.tagger.name in ("bert", "joint")
    got = ex.extract("Hi, I'm Mariam Fawzy, please send order ORD-100234 to Alexandria")
    assert got["order_number"].normalized == "ORD-100234" and got["order_number"].source == "regex"
    assert got["customer_name"].normalized == "Mariam Fawzy"
    assert got["city"].normalized == "Alexandria"


def test_reload_best_model_uses_from_pretrained(tiny_bert_dir: Path, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from transformers import AutoModelForTokenClassification

    from chatbot.training.hf_utils import reload_best_model

    torch.manual_seed(1)
    best = AutoModelForTokenClassification.from_pretrained(tiny_bert_dir, num_labels=3)
    best.save_pretrained(tmp_path / "checkpoint-7")
    torch.manual_seed(2)
    last = AutoModelForTokenClassification.from_pretrained(tiny_bert_dir, num_labels=3)
    trainer = SimpleNamespace(model=last, state=SimpleNamespace(best_model_checkpoint=str(tmp_path / "checkpoint-7")))
    got = reload_best_model(trainer, AutoModelForTokenClassification)
    for (k, v), (_, w) in zip(got.state_dict().items(), best.state_dict().items()):
        assert torch.equal(v, w), k
    assert not got.training
    trainer.state.best_model_checkpoint = None
    assert reload_best_model(trainer, AutoModelForTokenClassification) is last
