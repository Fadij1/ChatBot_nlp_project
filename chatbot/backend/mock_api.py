"""Mock order / account backend used by the ACTION intents.

Course topic: Chatbots — task-oriented dialogue systems act on the world
through a backend API (here a seeded, file-based mock). Spec §7.14.

Fixtures: ``data/mock_backend/{orders,accounts,refunds}.json`` (generated in
P1, never modified). All writes go to an in-memory copy that is saved to
``data/mock_backend/<name>.runtime.json`` (git-ignored); a new
:class:`MockBackend` starts from the runtime files when they exist
(``reset()`` deletes them).

Every function returns a dict with ``ok`` (bool) and ``result``, one of
:data:`ACTION_RESULTS` for its action, plus the facts the reply needs.
Ownership check: when an ``email`` is given and the order belongs to another
customer, the answer is ``not_found`` (other customers' data never leaks) and
``ownership_failures`` is incremented, so the dialogue manager can count
attempts.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Callable

from chatbot.utils.io import read_json, write_json

logger = logging.getLogger(__name__)

TABLES = ("orders", "accounts", "refunds")
ACTION_RESULTS: dict[str, tuple[str, ...]] = {
    "get_order_status": ("success", "not_found"),
    "cancel_order": ("success", "not_found", "not_allowed"),
    "update_address": ("success", "not_found", "not_allowed"),
    "save_default_address": ("success", "not_found"),
    "get_invoice_info": ("success", "not_found"),
    "send_invoice": ("success", "not_found"),
    "get_refund_status": ("success", "not_found"),
    "send_password_reset": ("success", "unknown_email"),
    "toggle_newsletter": ("success", "unknown_email"),
}
NOT_CANCELLABLE = frozenset({"shipped", "delivered", "cancelled"})
ADDRESS_LOCKED = frozenset({"delivered", "cancelled"})


def _norm_email(email: str | None) -> str | None:
    return email.strip().lower() if email else None


def _norm_order(order_number: str | None) -> str:
    from chatbot.dialogue.validators import validate

    if not order_number:
        return ""
    ok, norm, _ = validate("order_number", str(order_number))
    return norm if ok else str(order_number).strip().upper()


def _result(result: str, **facts: Any) -> dict[str, Any]:
    return {"ok": result == "success", "result": result, **facts}


class MockBackend:
    """In-memory copy of the mock fixtures with runtime persistence."""

    def __init__(self, cfg: dict[str, Any] | None = None, data_dir: str | Path | None = None,
                 persist: bool = True) -> None:
        if data_dir is None:
            from chatbot.config import get_path

            data_dir = get_path("mock_backend", cfg)
        self.dir = Path(data_dir)
        self.persist = persist
        self.ownership_failures = 0
        self.calls: list[dict[str, Any]] = []
        self.tables: dict[str, list[dict[str, Any]]] = {}
        for name in TABLES:
            runtime = self.dir / f"{name}.runtime.json"
            source = runtime if persist and runtime.exists() else self.dir / f"{name}.json"
            self.tables[name] = copy.deepcopy(read_json(source))

    # --- storage -----------------------------------------------------------------------------
    def _save(self, name: str) -> None:
        if self.persist:
            write_json(self.dir / f"{name}.runtime.json", self.tables[name])

    def reset(self) -> None:
        """Back to the original fixtures (runtime files deleted)."""
        for name in TABLES:
            (self.dir / f"{name}.runtime.json").unlink(missing_ok=True)
            self.tables[name] = copy.deepcopy(read_json(self.dir / f"{name}.json"))
        self.ownership_failures = 0

    def _order(self, order_number: str, email: str | None) -> dict[str, Any] | None:
        """The order if it exists and (when ``email`` is given) belongs to that customer."""
        num = _norm_order(order_number)
        order = next((o for o in self.tables["orders"] if o["order_number"] == num), None)
        if order is None:
            return None
        email = _norm_email(email)
        if email is not None and _norm_email(order["customer_email"]) != email:
            self.ownership_failures += 1
            logger.info("Ownership check failed for %s", num)
            return None
        return order

    def _account(self, email: str | None) -> dict[str, Any] | None:
        email = _norm_email(email)
        return next((a for a in self.tables["accounts"] if _norm_email(a["email"]) == email), None) if email else None

    def find_account(self, email: str | None) -> dict[str, Any] | None:
        """A copy of the account registered with ``email`` (onboarding verification), or None."""
        acc = self._account(email)
        return dict(acc) if acc is not None else None

    # --- API (spec §7.14) -------------------------------------------------------------------------
    def get_order_status(self, order_number: str, email: str | None = None) -> dict[str, Any]:
        o = self._order(order_number, email)
        if o is None:
            return _result("not_found", order_number=_norm_order(order_number))
        return _result("success", order_number=o["order_number"], status=o["status"],
                       expected_delivery=o["expected_delivery"], order_date=o["order_date"],
                       items=[i["device_model"] for i in o["items"]], shipping_address=o["shipping_address"])

    def cancel_order(self, order_number: str, email: str | None = None) -> dict[str, Any]:
        o = self._order(order_number, email)
        if o is None:
            return _result("not_found", order_number=_norm_order(order_number))
        if o["status"] in NOT_CANCELLABLE or not o.get("cancellable", True):
            return _result("not_allowed", order_number=o["order_number"], status=o["status"])
        o["status"], o["cancellable"] = "cancelled", False
        self._save("orders")
        return _result("success", order_number=o["order_number"], status="cancelled")

    def update_address(self, order_number: str, new_address: str, email: str | None = None) -> dict[str, Any]:
        o = self._order(order_number, email)
        if o is None:
            return _result("not_found", order_number=_norm_order(order_number))
        if o["status"] in ADDRESS_LOCKED:
            return _result("not_allowed", order_number=o["order_number"], status=o["status"])
        o["shipping_address"] = new_address
        self._save("orders")
        return _result("success", order_number=o["order_number"], new_address=new_address)

    def save_default_address(self, email: str, new_address: str) -> dict[str, Any]:
        acc = self._account(email)
        if acc is None:
            return _result("not_found", email=email)
        acc["default_address"] = new_address
        self._save("accounts")
        return _result("success", email=acc["email"], new_address=new_address)

    def get_invoice_info(self, order_number: str, email: str | None = None) -> dict[str, Any]:
        o = self._order(order_number, email)
        if o is None or not o.get("invoice_number"):
            return _result("not_found", order_number=_norm_order(order_number))
        return _result("success", order_number=o["order_number"], invoice_number=o["invoice_number"],
                       total=o["total"], order_date=o["order_date"])

    def send_invoice(self, order_number: str, email: str) -> dict[str, Any]:
        info = self.get_invoice_info(order_number, email)
        if not info["ok"]:
            return info
        return _result("success", **{k: v for k, v in info.items() if k not in ("ok", "result")}, email=email)

    def get_refund_status(self, order_number: str, email: str | None = None) -> dict[str, Any]:
        num = _norm_order(order_number)
        if email is not None and self._order(num, email) is None:
            return _result("not_found", order_number=num)
        r = next((x for x in self.tables["refunds"] if x["order_number"] == num), None)
        if r is None:
            return _result("not_found", order_number=num)
        return _result("success", order_number=num, refund_status=r["status"], amount=r["amount"],
                       updated_at=r.get("updated_at"))

    def send_password_reset(self, email: str) -> dict[str, Any]:
        return _result("success" if self._account(email) else "unknown_email", email=email)

    def toggle_newsletter(self, email: str, subscribe: bool = True) -> dict[str, Any]:
        acc = self._account(email)
        if acc is None:
            return _result("unknown_email", email=email)
        acc["newsletter"] = bool(subscribe)
        self._save("accounts")
        return _result("success", email=acc["email"], subscribed=bool(subscribe))

    # --- dispatch --------------------------------------------------------------------------------
    def call(self, action: str, **kwargs: Any) -> dict[str, Any]:
        """Run ``action`` (an ``intents_schema`` ``backend_action``) and log the call (never raises)."""
        fn: Callable[..., dict[str, Any]] | None = getattr(self, action, None) if action in ACTION_RESULTS else None
        if fn is None:
            raise ValueError(f"unknown backend action {action!r}")
        try:
            out = fn(**kwargs)
        except Exception as exc:  # noqa: BLE001 - a backend failure must not break the turn (R6)
            logger.exception("Backend action %s failed", action)
            out = {"ok": False, "result": "error", "error": str(exc)}
        self.calls.append({"action": action, "args": {k: v for k, v in kwargs.items() if k != "email"},
                           "result": out["result"]})
        return out
