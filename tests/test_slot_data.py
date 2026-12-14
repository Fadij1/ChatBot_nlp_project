"""Tests for chatbot/nlu/slot_data.py: placeholder mapping, span-tracked filling, BIO tags."""

from __future__ import annotations

from chatbot.nlu.slot_data import (
    OTHER_SLOT,
    Marker,
    Span,
    bio_spans,
    canonical_template,
    fill_template,
    find_placeholders,
    make_bio_example,
    merge_adjacent_spans,
    placeholder_to_slot,
    slot_tokens,
    spans_to_bio,
    tokenize_with_spans,
)
from chatbot.training.augment import default_value_tokenizer

VALUES = {
    "order_number": "ORD-100234", "invoice_number": "INV-2026-00123", "customer_name": "Nour Adel",
    "account_type": "premium", "city": "Cairo", "country": "Egypt", "currency_symbol": "$",
    "amount_number": "120", "device_model": "NovaBook Pro 14", "serial_number": "SN-AB12CD34EF",
    "email": "sara.ali+news@gmail.com", "phone": "+44 7700 900123",
}


def fixed(marker: Marker) -> str:
    return VALUES[marker.pool]


def test_placeholder_mapping() -> None:
    assert placeholder_to_slot("Order Number") == "order_number"
    assert placeholder_to_slot(" Account Category ") == "account_type"
    assert placeholder_to_slot("Person Name") == "customer_name"
    assert placeholder_to_slot("Delivery Country") == "country"
    assert placeholder_to_slot("Currency Symbol") == "refund_amount"
    assert placeholder_to_slot("Some Unknown Thing") == OTHER_SLOT


def test_find_placeholders_uses_spec_regex() -> None:
    assert find_placeholders("cancel {{Order Number}} and {{ Person Name }}") == ["Order Number", "Person Name"]


def test_fill_template_tracks_span() -> None:
    text, spans = fill_template("track order {{Order Number}} please", fixed)
    assert text == "track order ORD-100234 please"
    assert spans == [Span(12, 22, "order_number")]
    assert text[spans[0].start:spans[0].end] == "ORD-100234"


def test_fill_template_inserts_space_when_glued() -> None:
    text, spans = fill_template("locate bill{{Invoice Number}}", fixed)
    assert text == "locate bill INV-2026-00123"
    assert text[spans[0].start:spans[0].end] == "INV-2026-00123"


def test_currency_and_amount_merge_into_one_span() -> None:
    text, spans = fill_template("I paid {{Currency Symbol}}{{Refund Amount}} for it", fixed)
    assert text == "I paid $120 for it"
    assert spans == [Span(7, 11, "refund_amount")]
    tokens, tags = spans_to_bio(text, spans)
    assert list(zip(tokens, tags))[2:4] == [("$", "B-refund_amount"), ("120", "I-refund_amount")]


def test_word_currency_gets_space_and_merges() -> None:
    values = dict(VALUES, currency_symbol="EGP")
    text, spans = fill_template("refund {{Currency Symbol}}{{Refund Amount}}", lambda m: values[m.pool])
    assert text == "refund EGP 120"
    assert spans == [Span(7, 14, "refund_amount")]


def test_synthetic_markers_and_unknown_marker() -> None:
    text, spans = fill_template("my {device_model} serial {serial_number}", fixed,
                                known_slots=["device_model", "serial_number"])
    assert text == "my NovaBook Pro 14 serial SN-AB12CD34EF"
    assert [s.slot for s in spans] == ["device_model", "serial_number"]
    _, spans2 = fill_template("{mystery}", lambda m: "x", known_slots=["device_model"])
    assert spans2[0].slot == OTHER_SLOT


def test_tokenizer_keeps_identifiers_whole() -> None:
    assert slot_tokens("mail sara.ali+news@gmail.com about ORD-100234") == [
        "mail", "sara.ali+news@gmail.com", "about", "ORD-100234"]
    assert slot_tokens("INV-2026-00123, SN-AB12CD34EF!") == ["INV-2026-00123", ",", "SN-AB12CD34EF", "!"]
    assert slot_tokens("call +44 7700 900123") == ["call", "+44", "7700", "900123"]
    assert slot_tokens("I don't know") == ["I", "don't", "know"]


def test_tokenize_with_spans_offsets() -> None:
    text = "hi, ORD-100234!"
    for tok, start, end in tokenize_with_spans(text):
        assert text[start:end] == tok


def test_bio_multiword_value() -> None:
    ex = make_bio_example("send the bill from {{Person Name}} now", fixed)
    assert ex["tokens"] == ["send", "the", "bill", "from", "Nour", "Adel", "now"]
    assert ex["tags"] == ["O", "O", "O", "O", "B-customer_name", "I-customer_name", "O"]


def test_bio_phone_with_spaces() -> None:
    ex = make_bio_example("call me on {phone}", fixed, known_slots=["phone"])
    assert ex["tags"][-3:] == ["B-phone", "I-phone", "I-phone"]


def test_adjacent_different_spans_stay_separate() -> None:
    text = "Cairo Egypt"
    spans = merge_adjacent_spans(text, [Span(0, 5, "city"), Span(6, 11, "country")])
    assert spans_to_bio(text, spans)[1] == ["B-city", "B-country"]


def test_two_values_of_same_slot_get_two_b_tags() -> None:
    text = "ORD-100001 and ORD-100002"
    _, tags = spans_to_bio(text, [Span(0, 10, "order_number"), Span(15, 25, "order_number")])
    assert tags == ["B-order_number", "O", "B-order_number"]


def test_bio_spans_decoding() -> None:
    tags = ["O", "B-city", "I-city", "O", "B-order_number", "I-email"]
    assert bio_spans(["a"] * 6, tags) == [("city", 1, 3), ("order_number", 4, 5), ("email", 5, 6)]


def test_canonical_template_merges_synonym_placeholders() -> None:
    a = canonical_template("Switch to {{Account Type}}  account")
    b = canonical_template("switch to {{Account Category}} account")
    assert a == b == "switch to {account_type} account"


def test_augment_value_tokenizer_matches_bio_tokenizer() -> None:
    value = "Apt 4, 12 Tahrir Street, Cairo"
    assert default_value_tokenizer(value) == slot_tokens(value)
