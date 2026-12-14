"""Build every dataset of the project (spec §6, phase P1).

Course topic: Practical tools — dataset construction; Regular Expressions
(placeholder inventory); NLP with ML (stratified splits); RNN slot filling
(BIO data). See ``chatbot/data_prep/`` for the techniques.

Steps:
   1. Load Bitext (Hub, cached to data/raw/bitext.csv; offline -> CSV).
   2. Print and assert the 27 intents and their counts.
   3. Placeholder inventory -> data/processed/placeholders_report.json.
   4. Slot value pools -> data/synthetic/slot_values.json.
   5. Synthetic META / TECH utterances from the template files.
   6. Intent table (35 labels), group-stratified 80/10/10 split
      -> data/processed/intent_{train,val,test}.csv.
   7. BIO slot data (2 fillings per source utterance + answer-only examples)
      -> data/processed/slots_{train,val,test}.jsonl.
   8. No-leakage assertions between the splits.
   9. Noisy test set -> data/eval/noisy_test.csv.
  10. Mock backend fixtures -> data/mock_backend/{orders,refunds,accounts}.json.
  11. Checks of the hand-written KB, KB questions and eval files.
  12. Summary -> data/processed/prepare_report.json.

Usage:
    python scripts/prepare_data.py            # uses the cached CSV when present
    python scripts/prepare_data.py --refresh  # re-download Bitext first
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from chatbot.config import get_path, load_company_info, load_config, load_intents_schema, set_global_seed  # noqa: E402
from chatbot.data_prep import bitext as bt  # noqa: E402
from chatbot.data_prep import checks, splits, synthetic  # noqa: E402
from chatbot.data_prep.mock_backend import build_mock_backend  # noqa: E402
from chatbot.data_prep.slot_values import build_slot_values  # noqa: E402
from chatbot.qa.kb_docs import load_kb  # noqa: E402
from chatbot.utils.io import ensure_dir, read_json, write_json, write_jsonl  # noqa: E402
from chatbot.utils.logging_setup import setup_logging  # noqa: E402

logger = logging.getLogger("prepare_data")

# Separate random streams (seed + offset) so changing one step does not shift the others.
STREAM_SYNTHETIC = 1
STREAM_INTENT_FILL = 2
STREAM_BIO_FILL = 3
STREAM_ANSWERS = 4
STREAM_MOCK = 5


def step(n: int, title: str) -> None:
    print(f"\n[{n:2d}] {title}")


def build_intent_data(cfg: dict[str, Any], bitext_df: pd.DataFrame, pools: dict[str, Any], schema: dict[str, Any],
                      seed: int) -> tuple[pd.DataFrame, list[synthetic.SyntheticUtterance]]:
    syn_dir = get_path("synthetic")
    rng = random.Random(seed + STREAM_SYNTHETIC)
    seen = {synthetic.normalize_key(t) for t in bitext_df["instruction"]}
    meta = synthetic.generate_meta(read_json(syn_dir / "templates_meta.json"), cfg, rng, seen)
    tech = synthetic.generate_tech(read_json(syn_dir / "templates_tech.json"), cfg, rng, seen)
    sample = splits.make_sampler(pools, random.Random(seed + STREAM_INTENT_FILL))
    table = pd.concat([
        splits.bitext_intent_rows(bitext_df, sample),
        splits.synthetic_intent_rows(meta + tech, sample, schema["slots"]),
    ], ignore_index=True)
    return splits.dedupe_texts(table), meta + tech


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-download Bitext from the Hub")
    args = ap.parse_args(argv)

    setup_logging()
    cfg = load_config()
    seed = int(cfg["seed"])
    set_global_seed(seed)
    schema = load_intents_schema()
    company = load_company_info()
    processed, eval_dir = ensure_dir(get_path("processed")), ensure_dir(get_path("eval"))
    t0 = time.perf_counter()
    report: dict[str, Any] = {"seed": seed}

    step(1, "Load Bitext")
    df, source = bt.load_bitext(cfg, refresh=args.refresh)
    print(f"  {len(df)} rows from {source}")
    report["bitext"] = {"rows": len(df), "source": source}

    step(2, "Bitext intents")
    counts = bt.intent_counts(df)
    print(bt.format_counts(counts))
    intents = bt.check_intents(df, schema, int(cfg["dataset"]["expected_n_intents"]))
    print(f"  OK: {len(intents)} intents, all present in intents_schema.json")
    report["bitext"]["intent_counts"] = counts

    step(3, "Placeholder inventory")
    inventory = bt.placeholder_inventory(df)
    write_json(processed / "placeholders_report.json", inventory)
    ins, res = inventory["instruction"], inventory["response"]
    print(f"  instructions: {ins['distinct']} placeholders in {ins['rows_with_placeholders']} rows")
    print(bt.format_counts(ins["counts"]))
    print(f"  responses: {res['distinct']} placeholders in {res['rows_with_placeholders']} rows; top 15:")
    print(bt.format_counts(dict(list(res["counts"].items())[:15]), width=34))
    if ins["unmapped_instruction"]:
        print(f"  unmapped instruction placeholders -> 'other': {ins['unmapped_instruction']}")
    print(f"  saved {processed / 'placeholders_report.json'}")

    step(4, "Slot value pools")
    pools = build_slot_values(company["products"], seed)
    write_json(get_path("synthetic") / "slot_values.json", pools)
    print("  " + ", ".join(f"{k}={len(v)}" for k, v in pools.items() if isinstance(v, list)))

    step(5, "Synthetic utterances + intent table")
    table, synth = build_intent_data(cfg, df, pools, schema, seed)
    by_intent = Counter(u.intent for u in synth)
    print("  synthetic: " + ", ".join(f"{k}={v}" for k, v in sorted(by_intent.items())))
    labels = sorted(table["intent"].unique())
    assert set(labels) == set(schema["intents"]), f"Intent labels differ from schema: {set(labels) ^ set(schema['intents'])}"
    print(f"  intent table: {len(table)} rows, {len(labels)} labels")

    step(6, "Group-stratified split 80/10/10")
    assignment = splits.group_split(table, cfg["dataset"]["split"], seed)
    intent_splits = splits.split_frame(table, assignment)
    for name, part in intent_splits.items():
        missing = set(labels) - set(part["intent"])
        assert not missing, f"Split {name} lacks intents {missing}"
        part.to_csv(processed / f"intent_{name}.csv", index=False)
        print(f"  intent_{name}.csv: {len(part)} rows ({len(part) / len(table):.1%})")

    step(7, "BIO slot data")
    bio_sample = splits.make_sampler(pools, random.Random(seed + STREAM_BIO_FILL))
    n_fill = int(cfg["data_prep"]["bio_fillings_per_utterance"])
    slot_splits = {s: splits.build_bio_split(part, n_fill, bio_sample, schema["slots"]) for s, part in intent_splits.items()}
    ans_rng = random.Random(seed + STREAM_ANSWERS)
    n_answers = int(cfg["data_prep"]["n_answer_only"])
    # Draw extra (template, group) pairs: short templates such as "{city}" repeat and are de-duplicated.
    pairs = synthetic.answer_only_templates(read_json(get_path("synthetic") / "templates_answers.json"),
                                            2 * n_answers, ans_rng)
    answers = splits.build_answer_only(pairs, splits.make_sampler(pools, ans_rng), schema["slots"], limit=n_answers)
    ans_df = pd.DataFrame({"group": [a["src"] for a in answers], "intent": [a["src"].split("::")[1] for a in answers]})
    ans_assign = splits.group_split(ans_df, cfg["dataset"]["split"], seed)
    for a in answers:
        slot_splits[ans_assign[a["src"]]].append(a)
    dropped = splits.drop_cross_split_duplicates(slot_splits)
    print(f"  answer-only examples: {len(answers)}; dropped {dropped} val/test duplicates of earlier-split texts")
    for name, rows in slot_splits.items():
        write_jsonl(processed / f"slots_{name}.jsonl", rows)
        tags = Counter(t[2:] for r in rows for t in r["tags"] if t.startswith("B-"))
        print(f"  slots_{name}.jsonl: {len(rows)} examples; entities: " + ", ".join(f"{k}={v}" for k, v in tags.most_common()))

    step(8, "Leakage checks")
    splits.assert_no_leakage(intent_splits, slot_splits)
    print("  OK: no text, group or source utterance shared between train / val / test")

    step(9, "Noisy test set")
    noisy = splits.build_noisy_test(intent_splits["test"], cfg, seed)
    noisy.to_csv(eval_dir / "noisy_test.csv", index=False)
    changed = (noisy["text"] != noisy["clean_text"]).mean()
    print(f"  noisy_test.csv: {len(noisy)} rows, {changed:.1%} changed")

    step(10, "Mock backend")
    backend = build_mock_backend(cfg, company["products"], pools["customer_name"], pools["new_address"], seed + STREAM_MOCK)
    for name, rows in backend.items():
        write_json(get_path("mock_backend") / f"{name}.json", rows)
        print(f"  {name}.json: {len(rows)} records")

    step(11, "Knowledge base and evaluation files")
    docs = load_kb()
    words = checks.check_kb_docs(docs, cfg)
    print(f"  {len(docs)} KB docs, {sum(len(d.paragraphs) for d in docs.values())} paragraphs, "
          f"{min(words.values())}-{max(words.values())} words each")
    kb_eval = read_json(eval_dir / "kb_qa_eval.json")["questions"]
    kb_train = read_json(get_path("kb") / "kb_train_questions.json")["questions"]
    checks.check_kb_eval(kb_eval, docs, cfg)
    checks.check_kb_train_questions(kb_train, kb_eval, docs)
    print(f"  kb_qa_eval: {len(kb_eval)} questions OK; kb_train_questions: {len(kb_train)}, no overlap with eval")
    dialogue_counts = checks.check_dialogues(read_json(eval_dir / "dialogues_eval.json"),
                                             read_json(eval_dir / "handoff_summaries_ref.json"), backend, schema, cfg)
    print(f"  dialogues_eval: {dialogue_counts}; reference summaries OK")

    step(12, "Report")
    report.update({
        "intent_splits": {s: len(p) for s, p in intent_splits.items()},
        "intent_labels": len(labels),
        "synthetic_per_intent": dict(sorted(by_intent.items())),
        "slot_splits": {s: len(r) for s, r in slot_splits.items()},
        "answer_only": len(answers),
        "noisy_test": len(noisy),
        "mock_backend": {k: len(v) for k, v in backend.items()},
        "kb": {"docs": len(docs), "words": words, "train_questions": len(kb_train), "eval_questions": len(kb_eval)},
        "dialogues_eval": dialogue_counts,
        "seconds": round(time.perf_counter() - t0, 1),
    })
    write_json(processed / "prepare_report.json", report)
    print(f"  saved {processed / 'prepare_report.json'} ({report['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
