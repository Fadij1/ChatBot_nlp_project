"""Value pools for filling slot placeholders (``data/synthetic/slot_values.json``).

Course topic: NLP with Deep Learning — data augmentation for slot filling
(spec §6.3). Corpus resource: NLTK ``names`` (male.txt + female.txt).

Every pool is a list of surface strings sampled with a seeded RNG. Surface
variety is on purpose (``ORD-100234``, ``ord100234``, ``#100234``, ``100234``;
Egyptian and international phones; lower-case product names) so the taggers
learn slot contexts, not one format. Normalizing a surface form to its
canonical value is the job of ``dialogue/validators.py`` (P5).

Extra keys that are not slot names:
  ``currency_symbol`` / ``amount_number``  the two parts of Bitext's
      ``{{Currency Symbol}}{{Refund Amount}}``;
  ``payment_method_canonical``  surface form -> canonical payment method (a
      dict, so ``augment.load_slot_values`` ignores it).
"""

from __future__ import annotations

import logging
import random
import string
from typing import Any

logger = logging.getLogger(__name__)

# ~80 surnames: common English/European plus Egyptian/Arabic names in Latin script.
SURNAMES: list[str] = [
    "Hassan", "Adel", "Ali", "Mohamed", "Ibrahim", "Mahmoud", "Mostafa", "Khaled", "Samir", "Fathy",
    "Abdelrahman", "El-Sayed", "Farouk", "Gamal", "Hamdy", "Nabil", "Ragab", "Saleh", "Shawky", "Tawfik",
    "Youssef", "Zaki", "Fawzy", "Soliman", "Hegazy", "Mansour", "Naguib", "Osman", "Ramadan", "Sherif",
    "Abdallah", "Kamal", "Lotfy", "Magdy", "Nasser", "Rashad", "Sabry", "Wahba", "Haddad", "Khoury",
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", "Wilson", "Taylor", "Clark",
    "Lewis", "Walker", "Hall", "Young", "King", "Wright", "Scott", "Green", "Baker", "Adams",
    "Nelson", "Carter", "Mitchell", "Roberts", "Turner", "Phillips", "Campbell", "Parker", "Evans", "Edwards",
    "Becker", "Schmidt", "Muller", "Rossi", "Garcia", "Martinez", "Dubois", "Novak", "Kowalski", "Silva",
]

# Arabic first names that the NLTK names corpus mostly lacks.
ARABIC_FIRST_NAMES: list[str] = [
    "Mohamed", "Ahmed", "Mahmoud", "Mostafa", "Omar", "Youssef", "Karim", "Khaled", "Tarek", "Amr",
    "Hossam", "Hesham", "Sherif", "Ali", "Hassan", "Ibrahim", "Ziad", "Seif", "Adham", "Marwan",
    "Sara", "Nour", "Mariam", "Fatma", "Aya", "Hana", "Salma", "Yasmin", "Rana", "Dina",
    "Mona", "Heba", "Laila", "Nada", "Reem", "Farida", "Habiba", "Malak", "Jana", "Rawan",
]

EMAIL_DOMAINS: list[str] = ["gmail.com", "outlook.com", "yahoo.com", "novatech-mail.com", "hotmail.com", "icloud.com"]

CITIES: list[str] = [
    "Cairo", "Alexandria", "Giza", "Mansoura", "Tanta", "Port Said", "Suez", "Ismailia", "Luxor", "Aswan",
    "Hurghada", "Sharm El Sheikh", "Zagazig", "Damietta", "Fayoum", "Minya", "Assiut", "Sohag", "Banha", "6th of October",
    "London", "Manchester", "Dubai", "Abu Dhabi", "Riyadh", "Jeddah", "Doha", "Kuwait City", "Amman", "Beirut",
    "Berlin", "Munich", "Paris", "Madrid", "Rome", "Amsterdam", "New York", "Toronto", "Istanbul", "Athens",
]

COUNTRIES: list[str] = [
    "Egypt", "Saudi Arabia", "United Arab Emirates", "UAE", "Kuwait", "Qatar", "Bahrain", "Oman", "Jordan", "Lebanon",
    "Morocco", "Tunisia", "Algeria", "Libya", "Sudan", "United Kingdom", "UK", "Ireland", "Germany", "France",
    "Spain", "Italy", "Netherlands", "Belgium", "Switzerland", "Austria", "Sweden", "Norway", "Denmark", "Poland",
    "Greece", "Turkey", "United States", "USA", "Canada", "Australia", "India", "Pakistan", "Malaysia", "Nigeria",
]

STREETS: list[str] = [
    "Tahrir", "Abbas El Akkad", "Makram Ebeid", "Gameat El Dowal", "Corniche El Nil", "El Haram", "Talaat Harb",
    "Qasr El Nil", "Mohamed Farid", "Ramses", "El Merghany", "Mostafa El Nahas", "Shehab", "El Batal Ahmed Abdel Aziz",
    "Port Said", "Fouad", "Salah Salem", "El Nasr", "Baghdad", "Syria", "Lebanon", "Gamal Abdel Nasser",
    "King Faisal", "El Thawra", "Baker", "Oxford", "High", "Station", "Church", "Park",
]
STREET_TYPES: list[str] = ["Street", "St.", "Road", "Avenue"]

PAYMENT_CANONICAL: dict[str, str] = {
    "credit card": "credit card", "my credit card": "credit card", "visa": "credit card",
    "visa card": "credit card", "Visa": "credit card", "Mastercard": "credit card", "master card": "credit card",
    "debit card": "debit card", "my debit card": "debit card", "debit": "debit card",
    "PayPal": "PayPal", "paypal": "PayPal", "pay pal": "PayPal",
    "Fawry": "Fawry", "fawry": "Fawry",
    "cash on delivery": "cash on delivery", "COD": "cash on delivery", "cash": "cash on delivery",
    "bank transfer": "bank transfer", "wire transfer": "bank transfer",
    "Apple Pay": "Apple Pay", "apple pay": "Apple Pay",
}

ACCOUNT_TYPES: list[str] = ["free", "premium", "business", "student"]

CURRENCY_SYMBOLS: list[str] = ["$", "€", "£", "EGP", "USD", "EGP"]

_SERIAL_ALPHABET = string.ascii_uppercase + string.digits


def _nltk_first_names() -> list[str]:
    try:
        from nltk.corpus import names

        return sorted(set(names.words("male.txt")) | set(names.words("female.txt")))
    except LookupError:
        logger.warning("NLTK 'names' corpus missing (run scripts/download_resources.py); using built-in names only")
        return []


def order_number_forms(rng: random.Random, n: int) -> list[str]:
    """Surface forms of ORD-100001..ORD-100999 (spec §6.3)."""
    forms = [
        (0.40, "ORD-{n}"), (0.10, "ORD{n}"), (0.10, "ord-{n}"), (0.10, "ord{n}"), (0.10, "#{n}"), (0.20, "{n}"),
    ]
    weights = [w for w, _ in forms]
    out = []
    for _ in range(n):
        number = rng.randint(100001, 100999)
        fmt = rng.choices([f for _, f in forms], weights)[0]
        out.append(fmt.format(n=number))
    return out


def egyptian_phone(rng: random.Random) -> str:
    prefix = rng.choice(["10", "11", "12", "15"])
    rest = "".join(rng.choice(string.digits) for _ in range(8))
    style = rng.random()
    if style < 0.40:
        return f"0{prefix}{rest}"
    if style < 0.65:
        return f"+20{prefix}{rest}"
    if style < 0.80:
        return f"+20 {prefix} {rest[:4]} {rest[4:]}"
    return f"0{prefix} {rest[:3]} {rest[3:]}"


def international_phone(rng: random.Random) -> str:
    d = lambda k: "".join(rng.choice(string.digits) for _ in range(k))  # noqa: E731
    return rng.choice([
        lambda: f"+44 7700 900{d(3)}",
        lambda: f"(555) {d(3)}-{d(4)}",
        lambda: f"+1 555 {d(3)} {d(4)}",
        lambda: f"+971 50 {d(3)} {d(4)}",
        lambda: f"+966 5{d(1)} {d(3)} {d(4)}",
        lambda: f"+49 151 {d(8)}",
        lambda: f"+33 6 {d(2)} {d(2)} {d(2)} {d(2)}",
    ])()


def serial_number(rng: random.Random) -> str:
    body = "".join(rng.choice(_SERIAL_ALPHABET) for _ in range(10))
    return f"SN{body}" if rng.random() < 0.15 else f"SN-{body}"


def invoice_number(rng: random.Random) -> str:
    year = rng.choice([2024, 2025, 2026, 2026])
    num = rng.randint(1, 99999)
    return f"INV{year}{num:05d}" if rng.random() < 0.10 else f"INV-{year}-{num:05d}"


def email_for(first: str, last: str, rng: random.Random) -> str:
    first_l = first.lower().replace(" ", "").replace("'", "")
    last_l = last.lower().replace(" ", "").replace("-", "").replace("'", "")
    local = rng.choice([
        f"{first_l}.{last_l}", f"{first_l}{last_l}", f"{first_l[0]}.{last_l}", f"{first_l}_{last_l}",
        f"{first_l}{rng.randint(1, 99)}", f"{first_l}.{last_l}{rng.randint(1, 999)}", f"{last_l}.{first_l}",
        f"{first_l}+shop", f"{first_l}.{last_l}+nova",
    ])
    return f"{local}@{rng.choice(EMAIL_DOMAINS)}"


def address(rng: random.Random) -> str:
    street = f"{rng.randint(1, 250)} {rng.choice(STREETS)} {rng.choice(STREET_TYPES)}"
    city = rng.choice(CITIES)
    style = rng.random()
    if style < 0.55:
        return f"{street}, {city}"
    if style < 0.75:
        return f"Apt {rng.randint(1, 40)}, {street}, {city}"
    if style < 0.90:
        return f"Building {rng.randint(1, 90)}, {street}, {city}"
    return f"{street}, {city}, {rng.choice(['Egypt', 'UAE', 'UK', 'Germany'])}"


def money(rng: random.Random) -> str:
    amount = rng.choice([
        str(rng.randint(5, 999)), f"{rng.randint(1, 70)},{rng.randint(0, 999):03d}",
        f"{rng.randint(5, 999)}.{rng.randint(0, 99):02d}",
    ])
    return rng.choice([f"${amount}", f"€{amount}", f"£{amount}", f"EGP {amount}", f"USD {amount}", f"{amount} EGP"])


def build_slot_values(products: list[dict[str, Any]], seed: int = 42) -> dict[str, Any]:
    """Build every value pool deterministically from ``seed``."""
    rng = random.Random(seed)
    first_names = sorted(set(_nltk_first_names()) | set(ARABIC_FIRST_NAMES))
    names: set[str] = set()
    pairs: list[tuple[str, str]] = []
    while len(names) < 1500:
        first = rng.choice(ARABIC_FIRST_NAMES) if rng.random() < 0.4 else rng.choice(first_names)
        last = rng.choice(SURNAMES)
        full = f"{first} {last}"
        if full not in names:
            names.add(full)
            pairs.append((first, last))
    customer_names = sorted(names) + sorted(rng.sample(first_names, 300))
    emails = sorted({email_for(f, l, rng) for f, l in rng.sample(pairs, 900)})
    phones = sorted({egyptian_phone(rng) for _ in range(400)} | {international_phone(rng) for _ in range(200)})
    product_names = [p["name"] for p in products]
    device_models = product_names + [n.lower() for n in product_names] + [n.replace("Nova", "Nova ") for n in product_names[:6]]
    return {
        "_doc": "Value pools for slot filling (generated by scripts/prepare_data.py, seed 42). "
                "Lists are sampled uniformly; dict entries are lookup tables.",
        "order_number": sorted(set(order_number_forms(rng, 500))),
        "invoice_number": sorted({invoice_number(rng) for _ in range(300)}),
        "customer_name": customer_names,
        "email": emails,
        "phone": phones,
        "device_model": device_models,
        "serial_number": sorted({serial_number(rng) for _ in range(300)}),
        "city": list(CITIES),
        "country": list(COUNTRIES),
        "new_address": sorted({address(rng) for _ in range(400)}),
        "payment_method": sorted(PAYMENT_CANONICAL),
        "payment_method_canonical": dict(PAYMENT_CANONICAL),
        "account_type": ACCOUNT_TYPES + [a.capitalize() for a in ACCOUNT_TYPES],
        "refund_amount": sorted({money(rng) for _ in range(300)}),
        "currency_symbol": list(CURRENCY_SYMBOLS),
        "amount_number": sorted({str(rng.randint(5, 2500)) for _ in range(200)}
                                | {f"{rng.randint(5, 999)}.{rng.randint(0, 99):02d}" for _ in range(60)}),
    }
