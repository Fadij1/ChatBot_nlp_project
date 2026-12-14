"""Tests for chatbot.training.augment.

Course topic: Text Pre-Processing — noisy text / data augmentation.
"""

from __future__ import annotations

import random

import pytest

from chatbot.training.augment import (
    KEYBOARD_NEIGHBOURS,
    AugmentedTextDataset,
    SlotExample,
    SlotRefillDataset,
    assert_train_split,
    casing_noise,
    default_value_tokenizer,
    delete_char,
    duplicate_char,
    epoch_rng,
    is_noisable,
    keyboard_replace,
    refill_slots,
    swap_adjacent,
    typo_noise,
)


def test_keyboard_neighbours() -> None:
    assert set("wsa") <= set(KEYBOARD_NEIGHBOURS["q"])
    assert "p" not in KEYBOARD_NEIGHBOURS["a"]


@pytest.mark.parametrize("op,delta", [(swap_adjacent, 0), (delete_char, -1), (duplicate_char, 1), (keyboard_replace, 0)])
def test_char_ops_change_length_as_expected(op, delta) -> None:
    rng = random.Random(0)
    for _ in range(20):
        out = op("refund", rng)
        assert len(out) == 6 + delta


def test_is_noisable() -> None:
    assert is_noisable("refund")
    assert is_noisable("refund,")
    assert not is_noisable("the")
    assert not is_noisable("[ORDER]")
    assert not is_noisable("__EMAIL__")
    assert not is_noisable("{{Order Number}}")
    assert not is_noisable("ORD-100234")
    assert not is_noisable("abc123")


def test_typo_noise_p1_changes_every_long_word_only() -> None:
    text = "i want a refund for order [ORDER] please"
    out = typo_noise(text, p_word=1.0, rng=random.Random(1))
    src, dst = text.split(), out.split()
    assert len(src) == len(dst)
    for s, d in zip(src, dst):
        if is_noisable(s):
            assert s != d or s == d[::-1]  # (a swap of equal letters could be a no-op)
        else:
            assert s == d


def test_typo_noise_p0_is_identity() -> None:
    text = "Where is my package?"
    assert typo_noise(text, p_word=0.0, rng=random.Random(0)) == text


def test_casing_noise_keeps_special_tokens() -> None:
    rng = random.Random(0)
    outs = {casing_noise("Cancel ORDER [ORDER] Now", rng, p_lower=1.0) for _ in range(3)}
    assert outs == {"cancel order [ORDER] now"}
    title = casing_noise("cancel my ORDER [EMAIL]", random.Random(0), p_lower=0.0, p_title=1.0)
    assert title == "Cancel My Order [EMAIL]"


def test_split_guard() -> None:
    assert_train_split("train")
    for split in ("val", "test", "noisy_test"):
        with pytest.raises(ValueError):
            assert_train_split(split)
    with pytest.raises(ValueError):
        AugmentedTextDataset(["a"], [0], lambda t, l: t, split="test")
    with pytest.raises(ValueError):
        SlotRefillDataset([], {}, lambda t, g: t, split="val")


def test_epoch_streams_differ_and_repeat() -> None:
    assert epoch_rng(42, 1).random() == epoch_rng(42, 1).random()
    assert epoch_rng(42, 1).random() != epoch_rng(42, 2).random()
    # different from the plain seed stream used by the noisy test generator
    assert epoch_rng(42, 0).random() != random.Random(42).random()


def test_augmented_dataset_fresh_each_epoch() -> None:
    texts = [f"please help me with the refund number {i} quickly" for i in range(200)]
    ds = AugmentedTextDataset(texts, [0] * 200, lambda t, l: (t, l), split="train", augment_prob=0.3)
    changed = sum(ds.text(i) != texts[i] for i in range(len(ds)))
    assert 40 <= changed <= 80  # ~30% of 200 augmented, each with at least one typo
    first = [ds.text(i) for i in range(len(ds))]
    ds.set_epoch(1)
    assert [ds.text(i) for i in range(len(ds))] != first
    assert ds[0][1] == 0 and len(ds) == 200


SLOT_VALUES = {
    "order_number": ["ORD-111111", "ORD-222222"],
    "customer_name": ["Nour Adel", "Mohamed Hassan"],
    "email": ["sara.ali@gmail.com"],
}


def test_refill_slots_replaces_values_and_tags() -> None:
    tokens = ["my", "order", "ORD-100234", "for", "Sara", "Ali", "please"]
    tags = ["O", "O", "B-order_number", "O", "B-customer_name", "I-customer_name", "O"]
    ex = refill_slots(tokens, tags, SLOT_VALUES, random.Random(3), p_word=0.0)
    assert len(ex.tokens) == len(ex.tags)
    assert ex.tokens[2] in {"ORD-111111", "ORD-222222"}
    name_idx = ex.tags.index("B-customer_name")
    assert " ".join(ex.tokens[name_idx:name_idx + 2]) in SLOT_VALUES["customer_name"]
    assert ex.tags[name_idx + 1] == "I-customer_name"
    assert ex.tokens[:2] == ["my", "order"] and ex.tokens[-1] == "please"


def test_refill_keeps_unknown_slot_and_noises_only_o_tokens() -> None:
    tokens = ["send", "invoice", "INV-2026-00123", "tomorrow", "please"]
    tags = ["O", "O", "B-invoice_number", "O", "O"]
    ex = refill_slots(tokens, tags, SLOT_VALUES, random.Random(0), p_word=1.0)
    assert ex.tokens[2] == "INV-2026-00123"  # no pool -> unchanged, never noised
    assert ex.tags == tags
    assert ex.tokens[1] != "invoice" and ex.tokens[3] != "tomorrow"


def test_default_value_tokenizer() -> None:
    assert default_value_tokenizer("sara.ali@gmail.com") == ["sara.ali@gmail.com"]
    assert default_value_tokenizer("12 Tahrir Street, Cairo") == ["12", "Tahrir", "Street", ",", "Cairo"]


def test_slot_refill_dataset_changes_values_per_epoch() -> None:
    examples = [{"tokens": ["it's", "ORD-100234"], "tags": ["O", "B-order_number"]}] * 30
    ds = SlotRefillDataset(examples, SLOT_VALUES, lambda t, g: (t, g), split="train", p_word=0.0)
    vals_e0 = [ds.example(i).tokens[1] for i in range(len(ds))]
    assert set(vals_e0) <= set(SLOT_VALUES["order_number"])
    assert len(set(vals_e0)) == 2
    ds.set_epoch(1)
    assert [ds.example(i).tokens[1] for i in range(len(ds))] != vals_e0
    tokens, tags = ds[0]
    assert tags == ["O", "B-order_number"]
    assert isinstance(ds.example(0), SlotExample)
