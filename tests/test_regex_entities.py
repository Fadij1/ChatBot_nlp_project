"""Tests for chatbot.nlu.regex_entities (spec: 30+ cases per pattern, 100% pass).

Course topic: Regular Expressions — every rule is checked on positive cases
(value + canonical form) and negative cases (must not fire).
"""

from __future__ import annotations

import pytest

from chatbot.nlu.regex_entities import extract_regex_entities


def found(text: str, slot: str, expected_slot: str | None = None) -> list[str]:
    """Normalized values of ``slot`` found in ``text``."""
    return [e.normalized for e in extract_regex_entities(text, expected_slot) if e.slot == slot]


# --- email -------------------------------------------------------------------------------

EMAILS = [
    ("my email is sara.ali@gmail.com", "sara.ali@gmail.com"),
    ("Sara.Ali@Gmail.COM", "sara.ali@gmail.com"),
    ("contact: omar_k@yahoo.co.uk.", "omar_k@yahoo.co.uk"),
    ("mail me at a.brown@novatech-mail.com please", "a.brown@novatech-mail.com"),
    ("<mona+orders@outlook.com>", "mona+orders@outlook.com"),
    ("email=john.smith99@hotmail.com", "john.smith99@hotmail.com"),
    ("its x@y.io", "x@y.io"),
    ("reach me on first.last@company.org, thanks", "first.last@company.org"),
    ("(hana.wahba@gmail.com)", "hana.wahba@gmail.com"),
    ("my new mail - ahmed-ali@mail.eg", "ahmed-ali@mail.eg"),
    ("A.CAMPBELL@YAHOO.COM", "a.campbell@yahoo.com"),
    ("support@novatech.com is not mine, mine is me@me.com", "support@novatech.com"),
    ("email:karim.youssef@icloud.com", "karim.youssef@icloud.com"),
    ("send to nour_2001@gmail.com!", "nour_2001@gmail.com"),
    ("abdallah.amr@outlook.com", "abdallah.amr@outlook.com"),
    ("my address is z@abc.travel", "z@abc.travel"),
    ("change it to lina.saeed@proton.me", "lina.saeed@proton.me"),
    ("user.name@sub.domain.co", "user.name@sub.domain.co"),
    ("i used test_user@test-mail.net", "test_user@test-mail.net"),
    ("New: Mariam.Fathy@Gmail.com", "mariam.fathy@gmail.com"),
    ("e-mail; youssef99@live.com", "youssef99@live.com"),
    ("p.s. my mail is r.k@yandex.ru", "r.k@yandex.ru"),
    ("\"farida@gmail.com\"", "farida@gmail.com"),
    ("its tarek.m@student.cu.edu.eg", "tarek.m@student.cu.edu.eg"),
    ("my email-address: o.k@ok.com", "o.k@ok.com"),
]
NOT_EMAILS = ["sara@gmail", "@gmail.com", "sara at gmail dot com", "sara@.com", "no email here",
              "contact us on twitter @novatech", "price is 5@10"]


@pytest.mark.parametrize("text,expected", EMAILS)
def test_email(text: str, expected: str) -> None:
    assert expected in found(text, "email")


@pytest.mark.parametrize("text", NOT_EMAILS)
def test_not_email(text: str) -> None:
    assert found(text, "email") == []


def test_email_inside_url_is_skipped() -> None:
    assert found("see https://example.com/u/sara@gmail.com for info", "email") == []


# --- phone ---------------------------------------------------------------------------------

PHONES = [
    ("call me on 01012345678", "+201012345678"),
    ("my number is 010 1234 5678", "+201012345678"),
    ("+20 10 1234 5678", "+201012345678"),
    ("+201112345678", "+201112345678"),
    ("0020 122 345 6789", "+201223456789"),
    ("0155-123-4567", "+201551234567"),
    ("phone: 01234567890", "+201234567890"),
    ("+44 7700 900123", "+447700900123"),
    ("(555) 034-6156", "5550346156"),
    ("my phone 555-123-4567", "5551234567"),
    ("+1 415 555 2671", "+14155552671"),
    ("whatsapp +971 50 123 4567", "+971501234567"),
    ("tel 02 2345 6789", "0223456789"),
    ("+966 55 123 4567 is my saudi number", "+966551234567"),
    ("reach me at 1234567", "1234567"),
    ("my mobile: 011-2345-6789", "+201123456789"),
    ("+49 30 1234567", "+49301234567"),
    ("call 0100 000 0000 now", "+201000000000"),
    ("phone number 010-9876-5432.", "+201098765432"),
    ("+20 115 555 1234", "+201155551234"),
    ("my landline is 03 4567890", "034567890"),
    ("+33 6 12 34 56 78", "+33612345678"),
    ("number: (020) 1234 5678", "02012345678"),
    ("+20-10-1234-5678", "+201012345678"),
    ("i'm on 01287654321", "+201287654321"),
]
NOT_PHONES = ["order 100234", "it costs 1500", "INV-2026-00123", "SN-AB12CD34EF", "born 1999", "on 14/12/2026",
              "123", "the year 2026 was good", "ORD-100234", "EGP 1,250,000"]


@pytest.mark.parametrize("text,expected", PHONES)
def test_phone(text: str, expected: str) -> None:
    assert found(text, "phone") == [expected]


@pytest.mark.parametrize("text", NOT_PHONES)
def test_not_phone(text: str) -> None:
    assert found(text, "phone") == []


# --- order number ------------------------------------------------------------------------------

ORDERS = [
    ("cancel order ORD-100234", "ORD-100234"),
    ("ORD100234", "ORD-100234"),
    ("ord-100969 please", "ORD-100969"),
    ("my order #100234", "ORD-100234"),
    ("#100030 hasn't arrived", "ORD-100030"),
    ("where is order 100234?", "ORD-100234"),
    ("purchase 100938 is late", "ORD-100938"),
    ("order no. 123456", "ORD-123456"),
    ("order number: 654321", "ORD-654321"),
    ("Order ORD-999999 is wrong", "ORD-999999"),
    ("i ordered something, the order is 100727", "ORD-100727"),
    ("track ORD-100550 for me", "ORD-100550"),
    ("about orders 100001", "ORD-100001"),
    ("# 100234", "ORD-100234"),
    ("status of ORD-100023?", "ORD-100023"),
    ("cancel purchase 100844 now", "ORD-100844"),
    ("i need to change ord100530", "ORD-100530"),
    ("refund for ORD-101010.", "ORD-101010"),
    ("(ORD-100777)", "ORD-100777"),
    ("my purchases: 100555", "ORD-100555"),
    ("order: #222333", "ORD-222333"),
    ("ORD-100234, ORD-100235", "ORD-100234"),
    ("the order id is 314159", "ORD-314159"),
    ("re: order 100100", "ORD-100100"),
    ("Order#100200", "ORD-100200"),
]
NOT_ORDERS = ["call me 100234", "my code is 100234", "INV-2026-00123", "order 12345", "order 1234567",
              "SN-AB12CD34EF", "EGP 100234", "100234 dollars"]


@pytest.mark.parametrize("text,expected", ORDERS)
def test_order(text: str, expected: str) -> None:
    assert expected in found(text, "order_number")


@pytest.mark.parametrize("text", NOT_ORDERS)
def test_not_order(text: str) -> None:
    assert found(text, "order_number") == []


@pytest.mark.parametrize("text", ["100234", "it's 100234", "100234 i think", "number 100234"])
def test_bare_order_accepted_when_expected(text: str) -> None:
    assert found(text, "order_number") == []
    assert found(text, "order_number", expected_slot="order_number") == ["ORD-100234"]


# --- invoice number -------------------------------------------------------------------------------

INVOICES = [(t, "INV-2026-00123") for t in [
    "invoice INV-2026-00123", "INV-2026-00123", "inv-2026-00123", "INV202600123", "INV-202600123",
    "my bill is INV-2026-00123.", "(INV-2026-00123)", "Invoice: INV-2026-00123, please", "see inv2026-00123",
    "INV-2026-00123 is wrong", "re INV-2026-00123", "check INV-2026-00123 again", "about invoice inv-202600123",
    "\"INV-2026-00123\"", "invoice #INV-2026-00123",
]] + [(f"invoice INV-{y}-{n}", f"INV-{y}-{n}") for y, n in [
    ("2024", "00504"), ("2024", "02322"), ("2025", "99999"), ("2023", "00001"), ("2026", "12345"),
    ("2024", "17774"), ("2025", "54321"), ("2022", "11111"), ("2026", "00000"), ("2021", "31415"),
    ("2024", "24668"), ("2025", "10101"), ("2026", "77777"), ("2020", "40404"), ("2019", "80808"),
]]
NOT_INVOICES = ["INV-26-00123", "INV-2026-123", "invoice 2026", "INVOICE", "ORD-100234", "INV-2026-001234"]


@pytest.mark.parametrize("text,expected", INVOICES)
def test_invoice(text: str, expected: str) -> None:
    assert found(text, "invoice_number") == [expected]


@pytest.mark.parametrize("text", NOT_INVOICES)
def test_not_invoice(text: str) -> None:
    assert found(text, "invoice_number") == []


# --- serial number --------------------------------------------------------------------------------

SERIALS = [(t, v) for t, v in [
    ("serial SN-AB12CD34EF", "SN-AB12CD34EF"), ("sn-ab12cd34ef", "SN-AB12CD34EF"), ("SNAB12CD34EF", "SN-AB12CD34EF"),
    ("SN-0AU3FIG79H", "SN-0AU3FIG79H"), ("my serial is SN-12345678", "SN-12345678"), ("SN-ABCDEFGH", "SN-ABCDEFGH"),
    ("SN-ABCDEFGHIJKL", "SN-ABCDEFGHIJKL"), ("serial number: Sn-1z9d0b94jz", "SN-1Z9D0B94JZ"),
    ("(SN-2H4LE3NM2N)", "SN-2H4LE3NM2N"), ("SN-121F1QWORX.", "SN-121F1QWORX"), ("it says sN-0F5VJCIP65", "SN-0F5VJCIP65"),
    ("SN12345678", "SN-12345678"), ("device SN-1MISMX89UN broke", "SN-1MISMX89UN"), ("s/n: SN-2PZA1DER88", "SN-2PZA1DER88"),
    ("SN-2QKZ0YS93F, NovaBook", "SN-2QKZ0YS93F"), ("\"SN-2RUQNBMZSY\"", "SN-2RUQNBMZSY"), ("SN-1G5519JN7Q", "SN-1G5519JN7Q"),
    ("on the box: SN-0IIWB9F54Y", "SN-0IIWB9F54Y"), ("SN-0MRD15G41Y", "SN-0MRD15G41Y"), ("SN-0SRPH0Q5AH ok", "SN-0SRPH0Q5AH"),
    ("sn-0e403ouo2q", "SN-0E403OUO2Q"), ("SN-1SCGDTIQYJ", "SN-1SCGDTIQYJ"), ("serial sn-aaaa1111", "SN-AAAA1111"),
    ("SN-ZZZZZZZZ9", "SN-ZZZZZZZZ9"), ("SN-1Z9D0B94JZ", "SN-1Z9D0B94JZ"), ("its SNXY12345678", "SN-XY12345678"),
    ("serial: SN-QWERTY1234", "SN-QWERTY1234"), ("Sn-qwerty12", "SN-QWERTY12"), ("SN-00000000", "SN-00000000"),
    ("SN-9999999999", "SN-9999999999"),
]]
NOT_SERIALS = ["snowboarding is fun", "SN-123", "SN-ABCDEFGHIJKLMN", "snapshot12345", "send it", "SNAP"]


@pytest.mark.parametrize("text,expected", SERIALS)
def test_serial(text: str, expected: str) -> None:
    assert found(text, "serial_number") == [expected]


@pytest.mark.parametrize("text", NOT_SERIALS)
def test_not_serial(text: str) -> None:
    assert found(text, "serial_number") == []


# --- payment method ---------------------------------------------------------------------------------

PAYMENTS = [
    ("i paid with my visa", "credit card"), ("Visa card", "credit card"), ("mastercard", "credit card"),
    ("master card please", "credit card"), ("by credit card", "credit card"), ("my debit card", "debit card"),
    ("debit", "debit card"), ("paypal", "paypal"), ("pay pal account", "paypal"), ("PayPal", "paypal"),
    ("apple pay", "apple pay"), ("Apple Pay", "apple pay"), ("fawry", "fawry"), ("Fawry", "fawry"),
    ("bank transfer", "bank transfer"), ("wire transfer", "bank transfer"), ("cash on delivery", "cash on delivery"),
    ("COD", "cash on delivery"), ("cash", "cash on delivery"), ("i'll pay cash", "cash on delivery"),
    ("google pay", "google pay"), ("instapay", "instapay"), ("vodafone cash", "vodafone cash"),
    ("a gift card", "gift card"), ("amex", "credit card"), ("change payment to paypal", "paypal"),
    ("paid by visa card yesterday", "credit card"), ("switch to my debit card", "debit card"),
    ("can i use fawry?", "fawry"), ("prefer cash on delivery", "cash on delivery"),
]
NOT_PAYMENTS = ["cashback offers", "i want to pay", "card games", "credit score", "the payment failed"]


@pytest.mark.parametrize("text,expected", PAYMENTS)
def test_payment(text: str, expected: str) -> None:
    assert found(text, "payment_method") == [expected]


@pytest.mark.parametrize("text", NOT_PAYMENTS)
def test_not_payment(text: str) -> None:
    assert found(text, "payment_method") == []


# --- device model (fuzzy) ----------------------------------------------------------------------------

DEVICES = [
    ("my NovaBook Pro 14 is broken", "NovaBook Pro 14"), ("novabook pro 14", "NovaBook Pro 14"),
    ("novabok pro 14", "NovaBook Pro 14"), ("NovaBook Pro 16", "NovaBook Pro 16"), ("nova book pro 16", "NovaBook Pro 16"),
    ("NovaBook Air 13", "NovaBook Air 13"), ("novabook air13", "NovaBook Air 13"), ("NovaPhone X2", "NovaPhone X2"),
    ("novaphone x2 pro", "NovaPhone X2 Pro"), ("NovaPhone X2 Pro won't charge", "NovaPhone X2 Pro"),
    ("novaphon lite", "NovaPhone Lite"), ("NovaPhone Lite", "NovaPhone Lite"), ("NovaTab S", "NovaTab S"),
    ("novatab pro 11", "NovaTab Pro 11"), ("NovaTab Pro 11", "NovaTab Pro 11"), ("my novabuds 2", "NovaBuds 2"),
    ("NovaBuds Pro", "NovaBuds Pro"), ("novabud pro", "NovaBuds Pro"), ("NovaWatch Lite", "NovaWatch Lite"),
    ("novawatch 3", "NovaWatch 3"), ("NovaWatch 3 screen", "NovaWatch 3"), ("NovaCharger 65W", "NovaCharger 65W"),
    ("novacharger 65w", "NovaCharger 65W"), ("NovaDock USB-C Hub", "NovaDock USB-C Hub"),
    ("novadock usb-c hub", "NovaDock USB-C Hub"), ("NovaKeys K1 Keyboard", "NovaKeys K1 Keyboard"),
    ("novakeys k1 keybaord", "NovaKeys K1 Keyboard"), ("NovaMouse M1", "NovaMouse M1"), ("nova mouse m1", "NovaMouse M1"),
    ("the NovaBook Pro 14 and nothing else", "NovaBook Pro 14"),
]
NOT_DEVICES = ["my laptop", "nova", "a new phone", "the keyboard", "novel", "now"]


@pytest.mark.parametrize("text,expected", DEVICES)
def test_device(text: str, expected: str) -> None:
    assert found(text, "device_model") == [expected]


@pytest.mark.parametrize("text", NOT_DEVICES)
def test_not_device(text: str) -> None:
    assert found(text, "device_model") == []


# --- money ----------------------------------------------------------------------------------------------

MONEY = [
    ("refund EGP 1500", "EGP 1500.00"), ("EGP1500", "EGP 1500.00"), ("$120", "USD 120.00"), ("$ 120.50", "USD 120.50"),
    ("$1,250.50", "USD 1250.50"), ("£30", "GBP 30.00"), ("€45.5", "EUR 45.50"), ("USD 99", "USD 99.00"),
    ("300 pounds", "EGP 300.00"), ("300 egyptian pounds", "EGP 300.00"), ("50 dollars", "USD 50.00"),
    ("20 euros", "EUR 20.00"), ("1500 EGP", "EGP 1500.00"), ("1,500 EGP", "EGP 1500.00"), ("LE 250", "EGP 250.00"),
    ("i paid $25,038 for it", "USD 25038.00"), ("refund of EGP 54,999", "EGP 54999.00"), ("£1,000.99", "GBP 1000.99"),
    ("cost me 899 egp", "EGP 899.00"), ("USD1,000", "USD 1000.00"), ("about $5", "USD 5.00"),
    ("€1,234,567", "EUR 1234567.00"), ("GBP 75.25", "GBP 75.25"), ("EUR 10", "EUR 10.00"), ("70 usd", "USD 70.00"),
    ("$0.99", "USD 0.99"), ("they charged 1999 EGP twice", "EGP 1999.00"), ("1 dollar", "USD 1.00"),
    ("$42.", "USD 42.00"), ("refund EGP 2,999.50 please", "EGP 2999.50"),
]
NOT_MONEY = ["it costs a lot", "1500", "order 100234", "300 people", "$", "EGP"]


@pytest.mark.parametrize("text,expected", MONEY)
def test_money(text: str, expected: str) -> None:
    assert found(text, "refund_amount") == [expected]


@pytest.mark.parametrize("text", NOT_MONEY)
def test_not_money(text: str) -> None:
    assert found(text, "refund_amount") == []


# --- dates ------------------------------------------------------------------------------------------------

DATES = ["14/12/2026", "14-12-2026", "2026-12-14", "1/2/26", "yesterday", "today", "tomorrow", "last week",
         "last month", "next monday", "on Friday", "12 March", "12th of march", "March 12", "march 12th, 2026",
         "3 days ago", "2 weeks ago", "this week", "Dec 14", "14 dec 2026", "last night", "on sunday",
         "1st January", "June 5", "this month", "next week", "2 months ago", "Sept 30", "this year", "31.12.2025"]


@pytest.mark.parametrize("text", DATES)
def test_date(text: str) -> None:
    assert found(f"it happened {text} ok", "date"), text


@pytest.mark.parametrize("text", ["I may need help", "march forward", "a date with sara", "in 2026"])
def test_not_date(text: str) -> None:
    assert found(text, "date") == []


# --- interplay -----------------------------------------------------------------------------------------------

def test_mixed_message_spans_do_not_overlap() -> None:
    text = ("I'm Sara, sara.ali@gmail.com, 01012345678: cancel ORD-100234 (invoice INV-2026-00123) "
            "for my NovaBook Pro 14, serial SN-AB12CD34EF, paid $1,250 by visa on 14/12/2026")
    ents = extract_regex_entities(text)
    got = {e.slot: e.normalized for e in ents}
    assert got == {"email": "sara.ali@gmail.com", "phone": "+201012345678", "order_number": "ORD-100234",
                   "invoice_number": "INV-2026-00123", "device_model": "NovaBook Pro 14",
                   "serial_number": "SN-AB12CD34EF", "refund_amount": "USD 1250.00", "payment_method": "credit card",
                   "date": "14/12/2026"}
    for a in ents:
        assert text[a.start:a.end] == a.value
        for b in ents:
            assert a is b or not a.overlaps(b)
    assert all(e.confidence >= 0.9 and e.source == "regex" for e in ents)
