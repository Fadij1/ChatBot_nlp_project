"""Seeded fixtures for the mock backend: orders, refunds and accounts (spec §6.8).

Course topic: Practical tools — test fixtures for the task-oriented dialogue
system (supporting code, no NLP technique).

A few records are PINNED because the golden dialogues (spec §10, D1–D7) and
``data/eval/dialogues_eval.json`` refer to them (e.g. ORD-100023 is Sara Ali's
NovaBuds 2 order, shipped, arriving 18 Dec 2026). The rest is generated from
``seed``; dates are relative to ``data_prep.mock_backend.reference_date``.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

ORDER_STATUSES = ["placed", "processing", "shipped", "delivered", "cancelled"]
REFUND_STATUSES = ["requested", "approved", "processing", "paid", "rejected"]
ACCOUNT_TYPES = ["free", "premium", "business", "student"]
CANONICAL_PAYMENTS = ["credit card", "debit card", "PayPal", "Fawry", "cash on delivery", "bank transfer", "Apple Pay"]

PINNED_ACCOUNTS: list[dict[str, Any]] = [
    {"email": "sara.ali@gmail.com", "name": "Sara Ali", "phone": "+201012345678", "account_type": "premium", "newsletter": False},
    {"email": "omar.khaled@outlook.com", "name": "Omar Khaled", "phone": "+201123456789", "account_type": "free", "newsletter": True},
    {"email": "mariam.hassan@yahoo.com", "name": "Mariam Hassan", "phone": "+201234567890", "account_type": "student", "newsletter": False},
    {"email": "john.smith@gmail.com", "name": "John Smith", "phone": "+447700900123", "account_type": "business", "newsletter": False},
    {"email": "nour.adel@novatech-mail.com", "name": "Nour Adel", "phone": "+201098765432", "account_type": "free", "newsletter": True},
    {"email": "youssef.mostafa@gmail.com", "name": "Youssef Mostafa", "phone": "+201555123456", "account_type": "premium", "newsletter": False},
    {"email": "laura.becker@outlook.com", "name": "Laura Becker", "phone": "+4915123456789", "account_type": "free", "newsletter": False},
    {"email": "ahmed.samir@gmail.com", "name": "Ahmed Samir", "phone": "+201001112223", "account_type": "business", "newsletter": True},
]

# order number -> pinned fields (owner e-mail, items as (product, qty), status, ...).
PINNED_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-100005": {"email": "nour.adel@novatech-mail.com", "items": [("NovaWatch Lite", 1)], "status": "delivered",
                   "order_date": "2026-12-03", "expected_delivery": "2026-12-07", "payment_method": "credit card",
                   "address": "Apt 5, 48 Makram Ebeid Street, Cairo"},
    "ORD-100008": {"email": "john.smith@gmail.com", "items": [("NovaBuds Pro", 1)], "status": "delivered",
                   "order_date": "2026-11-25", "expected_delivery": "2026-12-07", "payment_method": "PayPal",
                   "address": "21 Baker Street, London, UK"},
    "ORD-100012": {"email": "omar.khaled@outlook.com", "items": [("NovaBook Pro 14", 1)], "status": "delivered",
                   "order_date": "2026-11-20", "expected_delivery": "2026-11-25", "payment_method": "debit card",
                   "address": "14 Abbas El Akkad Street, Cairo"},
    "ORD-100014": {"email": "omar.khaled@outlook.com", "items": [("NovaWatch 3", 1)], "status": "placed",
                   "order_date": "2026-12-13", "expected_delivery": "2026-12-17", "payment_method": "PayPal",
                   "address": "14 Abbas El Akkad Street, Cairo"},
    "ORD-100019": {"email": "ahmed.samir@gmail.com", "items": [("NovaWatch Lite", 1)], "status": "delivered",
                   "order_date": "2026-10-28", "expected_delivery": "2026-11-02", "payment_method": "Fawry",
                   "address": "7 Talaat Harb Street, Cairo"},
    "ORD-100023": {"email": "sara.ali@gmail.com", "items": [("NovaBuds 2", 1)], "status": "shipped",
                   "order_date": "2026-12-12", "expected_delivery": "2026-12-18", "payment_method": "credit card",
                   "address": "12 Tahrir Street, Cairo"},
    "ORD-100027": {"email": "mariam.hassan@yahoo.com", "items": [("NovaTab S", 1)], "status": "shipped",
                   "order_date": "2026-12-10", "expected_delivery": "2026-12-15", "payment_method": "cash on delivery",
                   "address": "33 Fouad Street, Alexandria"},
    "ORD-100031": {"email": "sara.ali@gmail.com", "items": [("NovaPhone X2", 1)], "status": "processing",
                   "order_date": "2026-12-13", "expected_delivery": "2026-12-17", "payment_method": "credit card",
                   "address": "12 Tahrir Street, Cairo"},
    "ORD-100036": {"email": "mariam.hassan@yahoo.com", "items": [("NovaMouse M1", 1), ("NovaKeys K1 Keyboard", 1)],
                   "status": "delivered", "order_date": "2026-11-28", "expected_delivery": "2026-12-03",
                   "payment_method": "debit card", "address": "33 Fouad Street, Alexandria"},
    "ORD-100040": {"email": "john.smith@gmail.com", "items": [("NovaPhone X2 Pro", 1)], "status": "delivered",
                   "order_date": "2026-11-15", "expected_delivery": "2026-11-27", "payment_method": "credit card",
                   "address": "21 Baker Street, London, UK"},
    "ORD-100045": {"email": "sara.ali@gmail.com", "items": [("NovaBook Air 13", 1)], "status": "processing",
                   "order_date": "2026-12-11", "expected_delivery": "2026-12-16", "payment_method": "credit card",
                   "address": "12 Tahrir Street, Cairo"},
    "ORD-100052": {"email": "nour.adel@novatech-mail.com", "items": [("NovaBook Pro 16", 1)], "status": "processing",
                   "order_date": "2026-12-13", "expected_delivery": "2026-12-18", "payment_method": "bank transfer",
                   "address": "Apt 5, 48 Makram Ebeid Street, Cairo"},
    "ORD-100055": {"email": "youssef.mostafa@gmail.com", "items": [("NovaCharger 65W", 2)], "status": "delivered",
                   "order_date": "2026-11-18", "expected_delivery": "2026-11-21", "payment_method": "Apple Pay",
                   "address": "9 El Haram Street, Giza"},
    "ORD-100058": {"email": "laura.becker@outlook.com", "items": [("NovaTab Pro 11", 1)], "status": "shipped",
                   "order_date": "2026-12-05", "expected_delivery": "2026-12-19", "payment_method": "PayPal",
                   "address": "15 Station Road, Berlin, Germany"},
    "ORD-100060": {"email": "ahmed.samir@gmail.com", "items": [("NovaBuds Pro", 1)], "status": "placed",
                   "order_date": "2026-12-14", "expected_delivery": "2026-12-18", "payment_method": "cash on delivery",
                   "address": "7 Talaat Harb Street, Cairo"},
}

PINNED_REFUNDS: dict[str, dict[str, Any]] = {
    "ORD-100036": {"status": "processing", "updated_at": "2026-12-10"},
    "ORD-100040": {"status": "approved", "updated_at": "2026-12-08"},
    "ORD-100055": {"status": "paid", "updated_at": "2026-12-01"},
    "ORD-100019": {"status": "rejected", "updated_at": "2026-11-20"},
}


def _iso(d: date) -> str:
    return d.isoformat()


def build_accounts(names: list[str], n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Pinned accounts first, then generated ones with unique e-mails."""
    from chatbot.data_prep.slot_values import egyptian_phone, email_for

    accounts = [dict(a) for a in PINNED_ACCOUNTS]
    emails = {a["email"] for a in accounts}
    while len(accounts) < n:
        full = rng.choice(names)
        if " " not in full:
            continue
        first, last = full.split(" ", 1)
        email = email_for(first, last, rng).split("+")[0].split("@")[0] + "@" + rng.choice(["gmail.com", "outlook.com", "yahoo.com"])
        if email in emails:
            continue
        emails.add(email)
        phone = egyptian_phone(rng).replace(" ", "")
        phone = "+20" + phone[1:] if phone.startswith("0") else phone
        accounts.append({"email": email, "name": full, "phone": phone,
                         "account_type": rng.choice(ACCOUNT_TYPES), "newsletter": rng.random() < 0.4})
    return accounts


def _order_dates(status: str, ref: date, rng: random.Random) -> tuple[date, date]:
    if status in ("placed", "processing"):
        order_date = ref - timedelta(days=rng.randint(0, 2))
    elif status == "shipped":
        order_date = ref - timedelta(days=rng.randint(2, 6))
    else:
        order_date = ref - timedelta(days=rng.randint(8, 60))
    return order_date, order_date + timedelta(days=rng.randint(2, 5))


def _invoice_number(order_number: str, order_date: str) -> str:
    return f"INV-{order_date[:4]}-{int(order_number[-5:]):05d}"


def build_orders(
    accounts: list[dict[str, Any]], products: list[dict[str, Any]], addresses: list[str],
    n: int, ref: date, rng: random.Random,
) -> list[dict[str, Any]]:
    price = {p["name"]: p["price"] for p in products}
    orders: list[dict[str, Any]] = []
    for i in range(1, n + 1):
        number = f"ORD-{100000 + i}"
        pin = PINNED_ORDERS.get(number)
        if pin:
            items = [{"device_model": m, "qty": q, "price": price[m]} for m, q in pin["items"]]
            order = {
                "order_number": number, "customer_email": pin["email"], "items": items, "status": pin["status"],
                "order_date": pin["order_date"], "expected_delivery": pin["expected_delivery"],
                "shipping_address": pin["address"], "payment_method": pin["payment_method"],
            }
        else:
            status = rng.choices(ORDER_STATUSES, [0.15, 0.2, 0.25, 0.3, 0.1])[0]
            od, ed = _order_dates(status, ref, rng)
            chosen = rng.sample(products, rng.choice([1, 1, 1, 2]))
            items = [{"device_model": p["name"], "qty": rng.choice([1, 1, 1, 2]), "price": p["price"]} for p in chosen]
            order = {
                "order_number": number, "customer_email": rng.choice(accounts)["email"], "items": items,
                "status": status, "order_date": _iso(od), "expected_delivery": _iso(ed),
                "shipping_address": rng.choice(addresses), "payment_method": rng.choice(CANONICAL_PAYMENTS),
            }
        order["total"] = sum(it["qty"] * it["price"] for it in order["items"])
        order["cancellable"] = order["status"] in ("placed", "processing")
        order["invoice_number"] = _invoice_number(number, order["order_date"])
        orders.append(order)
    return orders


def build_refunds(orders: list[dict[str, Any]], n: int, ref: date, rng: random.Random) -> list[dict[str, Any]]:
    by_number = {o["order_number"]: o for o in orders}
    refunds = [
        {"order_number": num, "status": p["status"], "amount": by_number[num]["total"], "updated_at": p["updated_at"]}
        for num, p in PINNED_REFUNDS.items()
    ]
    taken = set(PINNED_REFUNDS)
    candidates = [o for o in orders if o["status"] in ("delivered", "cancelled")
                  and o["order_number"] not in taken and o["order_number"] not in PINNED_ORDERS]
    rng.shuffle(candidates)
    for o in candidates[: max(0, n - len(refunds))]:
        refunds.append({
            "order_number": o["order_number"], "status": rng.choice(REFUND_STATUSES),
            "amount": o["total"] if rng.random() < 0.7 else o["items"][0]["price"],
            "updated_at": _iso(ref - timedelta(days=rng.randint(0, 20))),
        })
    if len(refunds) < n:
        raise ValueError(f"Only {len(refunds)} refundable orders for {n} refunds; raise n_orders")
    return sorted(refunds, key=lambda r: r["order_number"])


def build_mock_backend(
    cfg: dict[str, Any], products: list[dict[str, Any]], names: list[str], addresses: list[str], seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """``{"accounts", "orders", "refunds"}`` fixtures."""
    mb = cfg["data_prep"]["mock_backend"]
    rng = random.Random(seed)
    ref = date.fromisoformat(mb["reference_date"])
    accounts = build_accounts(names, mb["n_accounts"], rng)
    orders = build_orders(accounts, products, addresses, mb["n_orders"], ref, rng)
    refunds = build_refunds(orders, mb["n_refunds"], ref, rng)
    return {"accounts": accounts, "orders": orders, "refunds": refunds}
