"""Tests for the mock order / account backend (P7, spec §7.14).

Course topic: Chatbots — task-oriented bots act through a backend API.
Every test works on a temporary copy of the fixtures, so the real
``data/mock_backend/*.json`` files are never changed.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from chatbot.backend.mock_api import ACTION_RESULTS, MockBackend
from chatbot.config import get_path
from chatbot.utils.io import read_json


@pytest.fixture()
def backend(tmp_path: Path) -> MockBackend:
    for name in ("orders", "accounts", "refunds"):
        shutil.copy(get_path("mock_backend") / f"{name}.json", tmp_path / f"{name}.json")
    return MockBackend(data_dir=tmp_path)


def _order(backend: MockBackend, status: str) -> dict:
    return next(o for o in backend.tables["orders"] if o["status"] == status)


def test_order_status_and_ownership(backend: MockBackend) -> None:
    o = _order(backend, "shipped")
    got = backend.get_order_status(o["order_number"], o["customer_email"].upper())
    assert got["ok"] and got["result"] == "success" and got["status"] == "shipped"
    assert got["expected_delivery"] == o["expected_delivery"]
    other = backend.get_order_status(o["order_number"], "someone.else@example.com")
    assert other == {"ok": False, "result": "not_found", "order_number": o["order_number"]}   # no data leak
    assert backend.ownership_failures == 1
    assert backend.get_order_status("ORD-999999")["result"] == "not_found"


def test_order_number_is_normalized(backend: MockBackend) -> None:
    o = _order(backend, "placed")
    digits = o["order_number"].split("-")[1]
    assert backend.get_order_status(digits, o["customer_email"])["ok"]
    assert backend.get_order_status(f"#{digits}", o["customer_email"])["ok"]


def test_cancel_rules_and_runtime_persistence(backend: MockBackend, tmp_path: Path) -> None:
    placed, shipped = _order(backend, "placed"), _order(backend, "shipped")
    assert backend.cancel_order(shipped["order_number"], shipped["customer_email"])["result"] == "not_allowed"
    res = backend.cancel_order(placed["order_number"], placed["customer_email"])
    assert res["ok"] and res["status"] == "cancelled"
    assert backend.cancel_order(placed["order_number"], placed["customer_email"])["result"] == "not_allowed"
    runtime = read_json(tmp_path / "orders.runtime.json")
    assert next(o for o in runtime if o["order_number"] == placed["order_number"])["status"] == "cancelled"
    original = read_json(tmp_path / "orders.json")
    assert next(o for o in original if o["order_number"] == placed["order_number"])["status"] == "placed"
    again = MockBackend(data_dir=tmp_path)                     # a new process continues from the runtime file
    assert again.get_order_status(placed["order_number"])["status"] == "cancelled"
    again.reset()
    assert not (tmp_path / "orders.runtime.json").exists()
    assert again.get_order_status(placed["order_number"])["status"] == "placed"


def test_update_address(backend: MockBackend) -> None:
    proc, delivered = _order(backend, "processing"), _order(backend, "delivered")
    ok = backend.update_address(proc["order_number"], "12 Nile St, Giza", proc["customer_email"])
    assert ok["ok"] and backend.get_order_status(proc["order_number"])["shipping_address"] == "12 Nile St, Giza"
    assert backend.update_address(delivered["order_number"], "x", delivered["customer_email"])["result"] == "not_allowed"


def test_account_actions(backend: MockBackend) -> None:
    acc = backend.tables["accounts"][0]
    assert backend.send_password_reset(acc["email"])["result"] == "success"
    assert backend.send_password_reset("nobody@example.com")["result"] == "unknown_email"
    res = backend.toggle_newsletter(acc["email"], subscribe=True)
    assert res["ok"] and res["subscribed"] is True and backend._account(acc["email"])["newsletter"] is True
    assert backend.save_default_address(acc["email"], "5 Tahrir Sq, Cairo")["ok"]
    assert backend.save_default_address("nobody@example.com", "x")["result"] == "not_found"


def test_invoice_and_refund(backend: MockBackend) -> None:
    o = _order(backend, "delivered")
    info = backend.get_invoice_info(o["order_number"], o["customer_email"])
    assert info["invoice_number"] == o["invoice_number"] and info["total"] == o["total"]
    sent = backend.send_invoice(o["order_number"], o["customer_email"])
    assert sent["ok"] and sent["email"] == o["customer_email"]
    refund = backend.tables["refunds"][0]
    got = backend.get_refund_status(refund["order_number"])
    assert got["refund_status"] == refund["status"] and got["amount"] == refund["amount"]
    assert backend.get_refund_status("ORD-999999")["result"] == "not_found"


def test_call_dispatch_and_results_are_declared(backend: MockBackend) -> None:
    o = _order(backend, "shipped")
    assert backend.call("get_order_status", order_number=o["order_number"], email=o["customer_email"])["ok"]
    assert backend.calls[-1]["action"] == "get_order_status" and "email" not in backend.calls[-1]["args"]
    assert backend.call("get_order_status", wrong_arg=1)["result"] == "error"      # never raises
    with pytest.raises(ValueError):
        backend.call("drop_database")
    schema = read_json(get_path("config_dir") / "intents_schema.json")
    actions = {v["backend_action"] for v in schema["intents"].values() if v.get("backend_action")}
    assert actions <= set(ACTION_RESULTS)
