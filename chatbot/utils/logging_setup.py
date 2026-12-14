"""Logging configuration and PII masking.

Course topic: Regular Expressions — ``mask_pii`` uses regex patterns to find
e-mail addresses and phone numbers (also: Practical tools — Python logging).

Logs go to ``logs/chatbot.log`` through a ``RotatingFileHandler`` (INFO by
default, DEBUG with ``--debug``). Every record passes through
``PIIMaskingFilter`` so full e-mails / phone numbers never reach the log file
(spec §11): ``sara.ali@gmail.com`` -> ``s***@gmail.com``,
``+201012345678`` -> ``+2010*****678``.
"""

from __future__ import annotations

import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

_HANDLER_MARK = "_nova_handler"
_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b")
# Candidate phone: optional "+" or "(", then digits with spaces / dashes /
# parentheses between them. Not preceded by a word char or "-" so the digits
# inside ORD-100234, INV-2026-00123 or T-20261214-0042 are never matched.
PHONE_CANDIDATE_RE = re.compile(r"(?<![\w-])(?:\+|\()?\d[\d\s()-]{5,}\d(?![\w-])")
ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
PHONE_MIN_DIGITS = 7
PHONE_MAX_DIGITS = 15


def _mask_email(match: re.Match[str]) -> str:
    return f"{match.group(1)}***@{match.group(2)}"


def _mask_phone(match: re.Match[str]) -> str:
    raw = match.group(0)
    if ISO_DATE_RE.fullmatch(raw.strip()):
        return raw
    digits = re.sub(r"\D", "", raw)
    if not PHONE_MIN_DIGITS <= len(digits) <= PHONE_MAX_DIGITS:
        return raw
    keep_head, keep_tail = (4, 3) if len(digits) >= 9 else (2, 2)
    masked = digits[:keep_head] + "*" * (len(digits) - keep_head - keep_tail) + digits[-keep_tail:]
    return ("+" if raw.startswith("+") else "") + masked


def mask_pii(text: str) -> str:
    """Mask e-mail addresses and phone numbers in ``text``."""
    if not text:
        return text
    text = EMAIL_RE.sub(_mask_email, text)
    return PHONE_CANDIDATE_RE.sub(_mask_phone, text)


class PIIMaskingFilter(logging.Filter):
    """Logging filter that rewrites each record's message with :func:`mask_pii`."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # malformed %-args: leave the record untouched
            return True
        record.msg = mask_pii(message)
        record.args = None
        return True


def _remove_own_handlers(root: logging.Logger) -> None:
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)
            handler.close()


def setup_logging(
    debug: bool = False,
    level: str | int | None = None,
    log_dir: str | Path | None = None,
    console_level: str | int = logging.WARNING,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """Configure the root logger (idempotent) and return the log-file path.

    Args:
        debug: log DEBUG to the file and the console (``--debug`` in the CLIs).
        level: file log level; defaults to ``config["logging"]["level"]``.
        log_dir: directory for the log file; defaults to ``get_path("logs")``.
        console_level: level of the stderr handler (CLIs keep it at WARNING).
        cfg: config dict; loaded with :func:`chatbot.config.load_config` if None.
    """
    from chatbot.config import get_path, load_config

    cfg = cfg if cfg is not None else load_config()
    log_cfg = cfg.get("logging", {})
    file_level = logging.DEBUG if debug else (level or log_cfg.get("level", "INFO"))
    directory = Path(log_dir) if log_dir is not None else get_path("logs")
    directory.mkdir(parents=True, exist_ok=True)
    log_file = directory / log_cfg.get("file", "chatbot.log")

    root = logging.getLogger()
    _remove_own_handlers(root)
    formatter = logging.Formatter(_LOG_FORMAT)
    mask = log_cfg.get("mask_pii", True)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=int(log_cfg.get("max_bytes", 2_000_000)),
        backupCount=int(log_cfg.get("backup_count", 3)),
        encoding="utf-8",
    )
    file_handler.setLevel(file_level)
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.DEBUG if debug else console_level)

    for handler in (file_handler, console_handler):
        handler.setFormatter(formatter)
        if mask:
            handler.addFilter(PIIMaskingFilter())
        setattr(handler, _HANDLER_MARK, True)
        root.addHandler(handler)

    root.setLevel(min(file_handler.level, console_handler.level))
    # Third-party libraries are chatty at DEBUG.
    for noisy in ("urllib3", "filelock", "fsspec", "huggingface_hub", "datasets", "gensim", "smart_open"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_file
