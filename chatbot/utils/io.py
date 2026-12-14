"""JSON / JSONL helpers with atomic writes.

Course topic: Practical tools — Python infrastructure (supporting code, no NLP
technique). Atomic writes (temp file + ``os.replace``) keep session state and
fixtures from being corrupted by a crash or a concurrent reader; JSONL readers
skip a partially written last line so the live handoff channel never breaks.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

logger = logging.getLogger(__name__)

PathLike = str | os.PathLike[str]

_REPLACE_RETRIES = 5
_REPLACE_DELAY_SEC = 0.05


def ensure_dir(path: PathLike) -> Path:
    """Create ``path`` (and parents) if needed and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _replace_with_retry(src: str, dst: Path) -> None:
    """``os.replace`` with a few retries.

    On Windows the replace fails with PermissionError while another process
    has the target open (e.g. the agent console reading a session file).
    """
    for attempt in range(_REPLACE_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_RETRIES - 1:
                raise
            time.sleep(_REPLACE_DELAY_SEC * (attempt + 1))


def atomic_write_text(path: PathLike, text: str, encoding: str = "utf-8") -> Path:
    """Write ``text`` to ``path`` atomically (temp file in the same dir + replace)."""
    target = Path(path)
    ensure_dir(target.parent)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retry(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target


def read_json(path: PathLike) -> Any:
    """Read a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: PathLike, obj: Any, indent: int | None = 2) -> Path:
    """Serialize ``obj`` to JSON and write it atomically."""
    text = json.dumps(obj, ensure_ascii=False, indent=indent)
    return atomic_write_text(path, text + "\n")


def iter_jsonl(path: PathLike) -> Iterator[dict[str, Any]]:
    """Yield one object per line; skip blank and malformed lines.

    A malformed line is most often the last one, still being written by
    another process. It is skipped with a DEBUG log rather than raising.
    """
    p = Path(path)
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                logger.debug("Skipping malformed JSONL line %d in %s", lineno, p.name)


def read_jsonl(path: PathLike) -> list[dict[str, Any]]:
    """Read every valid line of a JSONL file (missing file -> empty list)."""
    return list(iter_jsonl(path))


def write_jsonl(path: PathLike, rows: Iterable[Any]) -> Path:
    """Write ``rows`` as JSONL atomically (replaces the file)."""
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return atomic_write_text(path, text)


def append_jsonl(path: PathLike, row: Any) -> Path:
    """Append one JSON object as a single line (append-only event logs).

    The line is written with one ``write`` call so concurrent readers see
    either nothing or the whole line (plus, at worst, a partial last line
    that :func:`iter_jsonl` skips).
    """
    target = Path(path)
    ensure_dir(target.parent)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with target.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()
    return target
