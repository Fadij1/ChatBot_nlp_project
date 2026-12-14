"""Tests for chatbot.dialogue.validators (spec §7.11 validators.py).

Course topic: Regular Expressions and character-based similarity (fuzzy
product names) used as slot validators / normalizers.
"""

from __future__ import annotations

import pytest

from chatbot.dialogue.validators import ERRORS, validate

VALID = [
    ("email", "Sara.Ali@Gmail.com", "sara.ali@gmail.com"),
    ("email", " omar@yahoo.co.uk. ", "omar@yahoo.co.uk"),
    ("phone", "010 1234 5678", "+201012345678"),
    ("phone", "+20 10 1234 5678", "+201012345678"),
    ("phone", "00201012345678", "+201012345678"),
    ("phone", "+44 7700 900123", "+447700900123"),
    ("phone", "1234567", "1234567"),
    ("order_number", "ORD-100234", "ORD-100234"),
    ("order_number", "ord100234", "ORD-100234"),
    ("order_number", "#100234", "ORD-100234"),
    ("order_number", "100234", "ORD-100234"),
    ("order_number", "order 100234", "ORD-100234"),
    ("invoice_number", "inv-2026-00123", "INV-2026-00123"),
    ("invoice_number", "INV202600123", "INV-2026-00123"),
    ("serial_number", "sn-ab12cd34ef", "SN-AB12CD34EF"),
    ("serial_number", "SNAB12CD34", "SN-AB12CD34"),
    ("device_model", "novabok pro 14", "NovaBook Pro 14"),
    ("device_model", "NovaPhone X2 Pro", "NovaPhone X2 Pro"),
    ("device_model", "novawatch3", "NovaWatch 3"),
    ("customer_name", "sara ali", "Sara Ali"),
    ("customer_name", "SARA ALI", "Sara Ali"),
    ("customer_name", "Mary-Jane O'Neil", "Mary-Jane O'Neil"),
    ("customer_name", "Abdel Rahman", "Abdel Rahman"),
    ("refund_amount", "$1,250.50", "USD 1250.50"),
    ("refund_amount", "300", "EGP 300.00"),
    ("refund_amount", "300 pounds", "EGP 300.00"),
    ("refund_amount", "€45", "EUR 45.00"),
    ("payment_method", "my visa card", "credit card"),
    ("payment_method", "Cash on delivery", "cash on delivery"),
    ("payment_method", "pay pal", "paypal"),
    ("account_type", "Premium", "premium"),
    ("account_type", "a business account", "business"),
    ("account_field", "my phone number", "phone"),
    ("account_field", "e-mail", "email"),
    ("account_field", "the shipping address", "address"),
    ("city", "cairo", "Cairo"),
    ("city", "Port Said", "Port Said"),
    ("city", "springfield", "Springfield"),
    ("country", "egypt", "Egypt"),
    ("country", "UAE", "UAE"),
    ("country", "Egpyt", "Egypt"),
    ("country", "germany.", "Germany"),
    ("new_address", "12 Tahrir Street, Giza", "12 Tahrir Street, Giza"),
    ("new_address", "Flat 4, 9 Nile   Corniche, Cairo", "Flat 4, 9 Nile Corniche, Cairo"),
    ("new_address", "Main Street Alexandria Egypt", "Main Street Alexandria Egypt"),
    ("issue_description", "the screen keeps flickering", "the screen keeps flickering"),
    ("refund_reason", "item arrived broken", "item arrived broken"),
    ("change_details", "change the size to large", "change the size to large"),
    ("review_text", "great service, fast delivery", "great service, fast delivery"),
]

INVALID = [
    ("email", "sara@gmail"), ("email", "sara at gmail.com"), ("email", "sara ali@gmail.com"), ("email", "@gmail.com"),
    ("phone", "12345"), ("phone", "1234567890123456"), ("phone", "call me"),
    ("order_number", "12345"), ("order_number", "ORD-1234567"), ("order_number", "my order"),
    ("invoice_number", "INV-26-00123"), ("invoice_number", "2026-00123"),
    ("serial_number", "SN-123"), ("serial_number", "AB12CD34EF"),
    ("device_model", "my laptop"), ("device_model", "iPhone 15"), ("device_model", "nova"),
    ("customer_name", "a"), ("customer_name", "Sara123"), ("customer_name", "x" * 41), ("customer_name", "sara@gmail.com"),
    ("refund_amount", "a lot"), ("refund_amount", "0"), ("refund_amount", "-5"),
    ("payment_method", "with money"), ("account_type", "gold"), ("account_field", "my cat"),
    ("city", "123"), ("country", "x1"), ("country", "Fingerprint Sensor"), ("country", "Atlantis"),
    ("new_address", "Cairo"), ("new_address", "my home"), ("new_address", "the new place"),
    ("issue_description", "yes"), ("issue_description", "it is"), ("refund_reason", "no"), ("review_text", "ok"),
    ("email", ""), ("phone", None),
]


@pytest.mark.parametrize("slot,value,expected", VALID)
def test_valid_values_are_normalized(slot: str, value: str, expected: str) -> None:
    ok, norm, err = validate(slot, value)
    assert ok and err is None, (slot, value, err)
    assert norm == expected


@pytest.mark.parametrize("slot,value", INVALID)
def test_invalid_values_get_an_error_message(slot: str, value: str | None) -> None:
    ok, norm, err = validate(slot, value)
    assert not ok and norm == ""
    assert err and len(err) > 10


def test_error_messages_cover_structured_slots() -> None:
    for slot in ("email", "phone", "order_number", "invoice_number", "serial_number", "device_model",
                 "customer_name", "new_address", "refund_amount", "payment_method", "account_type", "account_field"):
        assert slot in ERRORS


def test_unknown_slot_passes_through() -> None:
    assert validate("date", "  14/12/2026 ") == (True, "14/12/2026", None)
