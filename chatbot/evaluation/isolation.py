"""Evaluation-data isolation: the evaluation sets never train, tune or select a model.

Course topic: Evaluation methodology — held-out test data. A score means
something only if the data it is computed on played no part in building the
system: no training, no hyper-parameter or threshold tuning, no model
selection (spec §6.7, §9).

Two kinds of checks:

* **Code** (:func:`code_references`): with :mod:`ast`, every module under
  ``chatbot/`` outside ``chatbot/evaluation`` (the evaluators) and
  ``chatbot/data_prep`` (which writes and validates the files) is scanned for
  string literals naming an evaluation file and for uses of the evaluation
  loaders. Docstrings and comments do not count (metric functions may be
  imported; ``assert_no_eval_questions`` reads the KB evaluation questions
  only to refuse them). Any hit is a violation.
* **Data** (:func:`check_eval_isolation`):

  - intent TEST rows share no text and no template group with TRAIN / VAL,
    and VAL shares none with TRAIN (hard);
  - KB evaluation questions never appear among the KB training questions
    (hard; the CPU similarity-weight fit on the 50 ``fit`` questions is the
    documented exception of spec §7.7, and E4 / E5 report the 30 ``heldout``
    ones);
  - exact-text coincidences between the noisy test set or the E8 dialogue
    turns (4+ words) and TRAIN / VAL are reported with their texts. A few
    are expected: typo noise can turn a test sentence into a training one,
    and a synthetic template can produce an E8 sentence. They are a fail
    only above :data:`MAX_COINCIDENCE_RATE` (noisy test) or
    :data:`MAX_TURN_COINCIDENCE_RATE` (E8 turns).

:func:`assert_eval_isolation` raises on any failed check;
``scripts/evaluate_all.py`` runs it first and puts the result in
``reports/SUMMARY.md``.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Iterable

EVAL_FILES = ("dialogues_eval", "handoff_summaries_ref", "kb_qa_eval", "noisy_test")
EVAL_LOADERS = ("load_kb_eval", "load_dialogues", "load_references", "split_questions")
EXEMPT_PACKAGES = ("evaluation", "data_prep")
MAX_COINCIDENCE_RATE = 0.01            # noisy TEST (2,661 rows)
MAX_TURN_COINCIDENCE_RATE = 0.05       # E8 turns (57 long turns: one coincidence is 1.75%)
MIN_TURN_WORDS = 4


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
    return ids


def scan_source(source: str, filename: str = "<string>") -> list[str]:
    """Evaluation-file literals and evaluation-loader references in one module (docstrings excluded)."""
    tree = ast.parse(source, filename=filename)
    docs = _docstring_nodes(tree)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            hits += [f"{filename}:{node.lineno}: literal {name!r}" for name in EVAL_FILES if name in node.value]
        elif isinstance(node, ast.Name) and node.id in EVAL_LOADERS:
            hits.append(f"{filename}:{node.lineno}: uses {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in EVAL_LOADERS:
            hits.append(f"{filename}:{node.lineno}: uses {node.attr}")
    return hits


def code_references(package_dir: str | Path | None = None) -> list[str]:
    """Violations in every non-exempt module of the ``chatbot`` package."""
    root = Path(package_dir) if package_dir else Path(__file__).resolve().parent.parent
    hits: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if rel.parts and rel.parts[0] in EXEMPT_PACKAGES:
            continue
        hits += scan_source(path.read_text(encoding="utf-8"), str(Path(root.name) / rel))
    return hits


def overlap(texts: Iterable[Any], reference: set[str]) -> list[str]:
    return [str(t) for t in texts if normalize_text(t) in reference]


def check_eval_isolation(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every check of the module docstring; ``ok`` is False if any hard check fails."""
    import pandas as pd

    from chatbot.config import get_path, load_config
    from chatbot.utils.io import read_json

    cfg = cfg if cfg is not None else load_config()
    processed, ev, kb = get_path("processed", cfg), get_path("eval", cfg), get_path("kb", cfg)
    checks: dict[str, dict[str, Any]] = {}

    hits = code_references()
    checks["code"] = {"ok": not hits, "hard": True, "violations": hits,
                      "what": "no module outside chatbot/evaluation and chatbot/data_prep reads an evaluation file"}

    splits = {s: pd.read_csv(processed / f"intent_{s}.csv") for s in ("train", "val", "test")}
    train = {normalize_text(t) for t in splits["train"].text}
    train_val = train | {normalize_text(t) for t in splits["val"].text}
    groups = set(splits["train"].group) | set(splits["val"].group)
    test_text = overlap(splits["test"].text, train_val)
    val_text = overlap(splits["val"].text, train)
    test_groups = sorted(set(splits["test"].group) & groups)
    val_groups = sorted(set(splits["val"].group) & set(splits["train"].group))
    checks["intent_splits"] = {"ok": not (test_text or val_text or test_groups or val_groups), "hard": True,
                               "test_text_in_train_val": test_text[:10], "val_text_in_train": val_text[:10],
                               "test_groups_in_train_val": test_groups[:10], "val_groups_in_train": val_groups[:10],
                               "what": "intent TEST / VAL share no text or template group with the training data"}

    kb_eval = {normalize_text(q["question"]) for q in read_json(ev / "kb_qa_eval.json")["questions"]}
    kb_train = read_json(kb / "kb_train_questions.json")["questions"]
    leaked = [q["question"] for q in kb_train if normalize_text(q["question"]) in kb_eval]
    checks["kb_questions"] = {"ok": not leaked, "hard": True, "leaked": leaked[:10],
                              "what": "no KB evaluation question among the KB training questions"}

    noisy = pd.read_csv(ev / "noisy_test.csv")
    noisy_hits = overlap(noisy.text, train_val)
    rate = len(noisy_hits) / max(1, len(noisy))
    checks["noisy_test"] = {"ok": rate <= MAX_COINCIDENCE_RATE, "hard": False, "n": len(noisy),
                            "max_rate": MAX_COINCIDENCE_RATE,
                            "coincidences": noisy_hits, "rate": round(rate, 5),
                            "what": "noisy TEST sentences equal to a TRAIN / VAL sentence (typo noise can do this)"}

    turns = [t for d in read_json(ev / "dialogues_eval.json")["dialogues"] for t in d["turns"]
             if len(str(t).split()) >= MIN_TURN_WORDS]
    turn_hits = overlap(turns, train_val | {normalize_text(q["question"]) for q in kb_train})
    rate = len(turn_hits) / max(1, len(turns))
    checks["e8_turns"] = {"ok": rate <= MAX_TURN_COINCIDENCE_RATE, "hard": False, "n": len(turns),
                          "max_rate": MAX_TURN_COINCIDENCE_RATE,
                          "coincidences": turn_hits, "rate": round(rate, 5),
                          "what": f"E8 dialogue turns ({MIN_TURN_WORDS}+ words) equal to a training sentence "
                                  "(a synthetic template can produce one)"}

    ok = all(c["ok"] for c in checks.values())
    return {"ok": ok, "max_coincidence_rate": MAX_COINCIDENCE_RATE, "checks": checks}


def assert_eval_isolation(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """:func:`check_eval_isolation`, raising ``AssertionError`` listing the failed checks."""
    report = check_eval_isolation(cfg)
    failed = [name for name, c in report["checks"].items() if not c["ok"]]
    if failed:
        raise AssertionError(f"evaluation data isolation failed: {failed}")
    return report
