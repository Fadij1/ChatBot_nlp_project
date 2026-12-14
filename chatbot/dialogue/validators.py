"""Slot validators and normalizers.

Course topic: Regular Expressions (pattern validation and canonical forms) and
character-based string similarity (``nltk.edit_distance`` for fuzzy product
names). Spec §7.11 ``validators.py`` and §7.6.

:func:`validate` ``(slot, value) -> (ok, normalized, error_msg)`` is the single
gate every extracted value goes through before it reaches the dialogue state.
The ``normalize_*`` helpers give each structured slot one canonical form
(``ORD-100234``, ``+201012345678``, ``INV-2026-00123``, ``SN-AB12CD34EF``,
``USD 120.00`` ...); :mod:`chatbot.nlu.regex_entities` uses the same helpers,
so a value is spelled the same way whichever extractor found it.

Dictionaries (products, cities, countries, payment-method synonyms) come from
``config/company_info.json`` and ``data/synthetic/slot_values.json``; they are
loaded once and cached.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

ValidationResult = tuple[bool, str, "str | None"]

FREE_TEXT_SLOTS: frozenset[str] = frozenset({"issue_description", "change_details", "review_text", "refund_reason"})
MIN_FREE_TEXT_CONTENT_TOKENS = 2
MIN_ADDRESS_TOKENS = 3
NAME_MIN_LEN, NAME_MAX_LEN = 2, 40
PHONE_MIN_DIGITS, PHONE_MAX_DIGITS = 7, 15
FUZZY_MAX_DISTANCE = 2

EMAIL_FULL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")
EG_MOBILE_RE = re.compile(r"^(?:\+?20|0)?1[0125]\d{8}$")
ORDER_VALUE_RE = re.compile(r"^(?:ord(?:er)?)?[\s#:-]*(\d{6})$", re.IGNORECASE)
INVOICE_VALUE_RE = re.compile(r"^INV-?(\d{4})-?(\d{5})$", re.IGNORECASE)
SERIAL_VALUE_RE = re.compile(r"^SN-?([A-Z0-9]{8,12})$", re.IGNORECASE)
NAME_RE = re.compile(r"^[^\W\d_]+(?:[ '\-][^\W\d_]+)*$")
MONEY_VALUE_RE = re.compile(
    r"^(?P<pre>EGP|USD|GBP|EUR|LE|\$|£|€)?\s?(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?:[.](?P<dec>\d{1,2}))?\s?"
    r"(?P<post>EGP|USD|GBP|EUR|LE|pounds?|dollars?|euros?|egyptian pounds?)?$", re.IGNORECASE)
CURRENCY_CODES = {"$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD", "£": "GBP", "gbp": "GBP",
                  "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR", "egp": "EGP", "le": "EGP",
                  "pound": "EGP", "pounds": "EGP", "egyptian pound": "EGP", "egyptian pounds": "EGP"}

ACCOUNT_TYPES: dict[str, str] = {"free": "free", "basic": "free", "standard": "free", "premium": "premium",
                                 "pro": "premium", "plus": "premium", "business": "business",
                                 "corporate": "business", "company": "business", "student": "student"}
ACCOUNT_FIELDS: dict[str, str] = {"name": "name", "full name": "name", "username": "name", "email": "email",
                                  "e-mail": "email", "email address": "email", "mail": "email", "phone": "phone",
                                  "phone number": "phone", "mobile": "phone", "mobile number": "phone",
                                  "number": "phone", "address": "address", "shipping address": "address",
                                  "delivery address": "address", "password": "password", "pass word": "password",
                                  "payment method": "payment_method", "payment": "payment_method",
                                  "card": "payment_method", "credit card": "payment_method"}
DEFAULT_PAYMENT_CANONICAL: dict[str, str] = {
    "credit card": "credit card", "visa": "credit card", "visa card": "credit card", "mastercard": "credit card",
    "master card": "credit card", "amex": "credit card", "debit card": "debit card", "debit": "debit card",
    "paypal": "paypal", "pay pal": "paypal", "apple pay": "apple pay", "google pay": "google pay",
    "fawry": "fawry", "bank transfer": "bank transfer", "wire transfer": "bank transfer",
    "cash on delivery": "cash on delivery", "cod": "cash on delivery", "cash": "cash on delivery",
    "instapay": "instapay", "vodafone cash": "vodafone cash", "gift card": "gift card",
}


# --- dictionaries -----------------------------------------------------------------------

@lru_cache(maxsize=1)
def _slot_values() -> dict[str, Any]:
    try:
        from chatbot.config import get_path
        from chatbot.utils.io import read_json

        return dict(read_json(get_path("synthetic") / "slot_values.json"))
    except Exception as exc:  # noqa: BLE001 - dictionaries are optional (tests, fresh checkout)
        logger.warning("slot_values.json unavailable (%s); built-in dictionaries only", exc)
        return {}


@lru_cache(maxsize=1)
def products() -> tuple[str, ...]:
    """Product names from ``company_info.json`` (longest first)."""
    try:
        from chatbot.config import load_company_info

        names = [str(p["name"]) for p in load_company_info().get("products", [])]
    except Exception as exc:  # noqa: BLE001
        logger.warning("company_info.json unavailable (%s); no product dictionary", exc)
        names = []
    return tuple(sorted(names, key=lambda n: (-len(n), n)))


@lru_cache(maxsize=1)
def payment_synonyms() -> dict[str, str]:
    """lower-case synonym -> canonical payment method (built-in table + ``slot_values.json``)."""
    table = dict(DEFAULT_PAYMENT_CANONICAL)
    for k, v in _slot_values().get("payment_method_canonical", {}).items():
        table[str(k).lower().strip()] = str(v).lower().strip()
    for v in set(table.values()):
        table.setdefault(v, v)
    return table


@lru_cache(maxsize=1)
def known_cities() -> dict[str, str]:
    """lower-case city -> canonical spelling."""
    return {str(c).lower(): str(c) for c in _slot_values().get("city", [])}


@lru_cache(maxsize=1)
def known_countries() -> dict[str, str]:
    """lower-case country -> canonical spelling."""
    return {str(c).lower(): str(c) for c in _slot_values().get("country", [])}


# --- normalizers ------------------------------------------------------------------------------

def digits_of(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def normalize_email(value: str) -> str | None:
    v = value.strip().strip(".,;:<>()[]\"'").lower()
    return v if EMAIL_FULL_RE.match(v) and " " not in v else None


def normalize_phone(value: str) -> str | None:
    """Egyptian mobiles -> ``+20`` + 10 digits; other numbers keep a leading ``+`` and their digits."""
    raw = value.strip()
    digits = digits_of(raw)
    if not PHONE_MIN_DIGITS <= len(digits) <= PHONE_MAX_DIGITS:
        return None
    compact = ("+" if raw.startswith("+") else "") + digits
    if raw.startswith("00") and not raw.startswith("+"):
        compact = "+" + digits[2:]
        digits = digits[2:]
    if EG_MOBILE_RE.match(compact):
        return "+20" + digits[-10:]
    return compact


def normalize_order(value: str) -> str | None:
    """``ORD-`` + 6 digits from ``ORD-100234`` / ``ord100234`` / ``#100234`` / ``order 100234`` / ``100234``."""
    m = ORDER_VALUE_RE.match(value.strip())
    return f"ORD-{m.group(1)}" if m else None


def normalize_invoice(value: str) -> str | None:
    m = INVOICE_VALUE_RE.match(value.strip())
    return f"INV-{m.group(1)}-{m.group(2)}" if m else None


def normalize_serial(value: str) -> str | None:
    m = SERIAL_VALUE_RE.match(value.strip())
    return f"SN-{m.group(1).upper()}" if m else None


def normalize_money(value: str, default_currency: str = "EGP") -> str | None:
    """``"<CODE> <amount with 2 decimals>"``, e.g. ``$1,250.5`` -> ``USD 1250.50``."""
    m = MONEY_VALUE_RE.match(value.strip())
    if not m:
        return None
    cur = (m.group("pre") or m.group("post") or "").lower()
    code = CURRENCY_CODES.get(cur, cur.upper() if cur else default_currency)
    amount = float(m.group("num").replace(",", "") + "." + (m.group("dec") or "0"))
    if amount <= 0:
        return None
    return f"{code} {amount:.2f}"


def fuzzy_product(text: str, max_distance: int = FUZZY_MAX_DISTANCE) -> tuple[str, int] | None:
    """Closest product name to ``text`` (case-insensitive, spaces ignored) within ``max_distance`` edits.

    Short strings must be closer (at most a quarter of their length), so
    "nova" alone never becomes a product.
    """
    from nltk.metrics.distance import edit_distance

    t = " ".join(text.lower().split())
    if not t:
        return None
    best: tuple[str, int] | None = None
    for name in products():
        n = name.lower()
        d = min(edit_distance(t, n, transpositions=True),
                edit_distance(t.replace(" ", ""), n.replace(" ", ""), transpositions=True))
        if d <= min(max_distance, len(n) // 4) and (best is None or d < best[1]):
            best = (name, d)
    return best


def normalize_payment(value: str) -> str | None:
    v = " ".join(value.lower().replace("my ", " ").split())
    if v in payment_synonyms():
        return payment_synonyms()[v]
    for syn, canon in sorted(payment_synonyms().items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(syn)}\b", v):
            return canon
    return None


def normalize_name(value: str) -> str | None:
    v = " ".join(value.strip().split())
    if not NAME_MIN_LEN <= len(v) <= NAME_MAX_LEN or not NAME_RE.match(v):
        return None
    # "sara ali" / "SARA ALI" -> "Sara Ali"; mixed case such as "McDonald" is kept
    return " ".join(w.title() if (w.islower() or w.isupper()) else w for w in v.split())


def content_tokens(text: str) -> list[str]:
    """Alphabetic tokens that are not stop words (free-text slot check)."""
    from chatbot.preprocessing.normalizer import STOPWORDS

    return [t for t in re.findall(r"[^\W\d_]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


def _enum(value: str, table: dict[str, str]) -> str | None:
    v = " ".join(value.lower().strip().split())
    if v in table:
        return table[v]
    for key in sorted(table, key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}\b", v):
            return table[key]
    return None


def normalize_country(value: str) -> str | None:
    """Countries are a closed list: exact (case-insensitive) or within 1–2 edits of a known country."""
    from nltk.metrics.distance import edit_distance

    v = " ".join(value.strip().strip(".").split()).lower()
    table = known_countries()
    if v in table:
        return table[v]
    if not table and re.fullmatch(r"[^\W\d_]+(?: [^\W\d_]+)*", v):   # no dictionary (fresh checkout)
        return v.title()
    best = min(((edit_distance(v, k, transpositions=True), k) for k in table if len(k) > 3), default=(99, ""))
    return table[best[1]] if best[0] <= min(FUZZY_MAX_DISTANCE, len(best[1]) // 4) else None


def _place(value: str, table: dict[str, str]) -> str | None:
    v = " ".join(value.strip().split())
    if v.lower() in table:
        return table[v.lower()]
    if 2 <= len(v) <= 40 and re.fullmatch(r"[^\W\d_]+(?:[ '.\-][^\W\d_]+)*", v):
        return v.title() if v.islower() else v
    return None


# --- validate ---------------------------------------------------------------------------------

ERRORS: dict[str, str] = {
    "email": "That email address doesn't look valid. Could you check it (e.g. name@example.com)?",
    "phone": "That phone number doesn't look right. Please send 7 to 15 digits, e.g. +20 10 1234 5678.",
    "order_number": "Order numbers look like ORD-123456 (6 digits). Could you check it?",
    "invoice_number": "Invoice numbers look like INV-2026-00123. Could you check it?",
    "serial_number": "Serial numbers look like SN-AB12CD34EF (8 to 12 letters or digits after SN-).",
    "device_model": "I couldn't match that to one of our products. Which NovaTech device is it (e.g. NovaBook Pro 14)?",
    "customer_name": "Could you tell me your name using letters only (2 to 40 characters)?",
    "new_address": "Please send the full address: street and number plus the city.",
    "refund_amount": "Please give the amount as a number, e.g. EGP 1,250 or $120.",
    "payment_method": "Which payment method is it (credit card, debit card, PayPal, Fawry, cash on delivery...)?",
    "account_type": "Which account type: free, premium, business or student?",
    "account_field": "Which detail do you want to change: name, email, phone, address, password or payment method?",
    "city": "Which city is that?",
    "country": "Which country is that?",
    "free_text": "Could you describe that in a few more words?",
}


def validate(slot: str, value: Any) -> ValidationResult:
    """``(ok, normalized, error_msg)`` for one slot value; unknown slots pass through trimmed."""
    text = "" if value is None else str(value).strip()
    if not text:
        return False, "", ERRORS.get(slot, ERRORS["free_text"])
    normalized: str | None
    if slot == "email":
        normalized = normalize_email(text)
    elif slot == "phone":
        normalized = normalize_phone(text)
    elif slot == "order_number":
        normalized = normalize_order(text)
    elif slot == "invoice_number":
        normalized = normalize_invoice(text)
    elif slot == "serial_number":
        normalized = normalize_serial(text)
    elif slot == "device_model":
        hit = fuzzy_product(text)
        normalized = hit[0] if hit else None
    elif slot == "customer_name":
        normalized = normalize_name(text)
    elif slot == "refund_amount":
        normalized = normalize_money(text)
    elif slot == "payment_method":
        normalized = normalize_payment(text)
    elif slot == "account_type":
        normalized = _enum(text, ACCOUNT_TYPES)
    elif slot == "account_field":
        normalized = _enum(text, ACCOUNT_FIELDS)
    elif slot == "city":
        normalized = _place(text, known_cities())
    elif slot == "country":
        normalized = normalize_country(text)
    elif slot == "new_address":
        tokens = re.findall(r"\w+", text)
        has_city = any(c in text.lower() for c in known_cities())
        ok = len(tokens) >= MIN_ADDRESS_TOKENS and (any(ch.isdigit() for ch in text) or has_city)
        normalized = " ".join(text.split()) if ok else None
    elif slot in FREE_TEXT_SLOTS:
        normalized = " ".join(text.split()) if len(content_tokens(text)) >= MIN_FREE_TEXT_CONTENT_TOKENS else None
        return (True, normalized, None) if normalized else (False, "", ERRORS["free_text"])
    else:
        return True, " ".join(text.split()), None
    if normalized is None:
        return False, "", ERRORS.get(slot, ERRORS["free_text"])
    return True, normalized, None
