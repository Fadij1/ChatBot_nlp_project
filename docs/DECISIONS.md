# Design decisions & deviations

Every deviation from [the spec](../chatbot_project_spec.txt), every dependency exception, and every version pin is recorded here (rules R1 and P10).

## D-001 — Repository root is the project root (P0)
Spec §4 shows the layout under `nova_chatbot/`. The git repository itself is that root, so `config/`, `chatbot/`, `data/`, … sit at the top level. `chatbot.config.PROJECT_ROOT` resolves relative paths against it, so scripts work from any working directory.

## D-002 — torch is not in requirements.txt (P0, spec §2.2/§18.1)
The CUDA build of PyTorch is installed first from the PyTorch index. Plain `pip install torch` on Windows gives a CPU-only wheel. `sentence-transformers` depends on torch, so installing requirements before CUDA torch would pull the CPU wheel. The README setup order prevents this.

## D-003 — sentencepiece and protobuf (P0, spec §2.2)
These are tokenizer back-ends required by the DeBERTa-v3 and T5 tokenizers in `transformers`. They are not NLP libraries in their own right and provide no technique beyond tokenizer loading.

## D-004 — Replacements for course tools that are not used (spec §2.3)
- **Sent2Vec** → averaged / TF-IDF-weighted word2vec sentence vectors and SBERT. Sent2Vec models are 2–23 GB and need a C++ build.
- **StanfordNERTagger** → spaCy NER plus NLTK `ne_chunk`, because Stanford needs Java.
- **CAMeL Tools** → not used. The dataset is English; Arabic support is optional extension X3.
- **CRF libraries** → not used (not in the course). Slots use an HMM and a BiLSTM.

## D-005 — `intents_schema.json` has top-level `slots` and `intents` keys (P0)
Spec §6.2 makes `intents_schema.json` the single source of truth for canonical slot names, while §7.11 describes it as "one entry per intent". To hold both, the file is `{"version", "slots": {<slot>: {"kind": ...}}, "intents": {<intent>: {...}}}`. Each intent entry has the fields of §7.11 (`type`, `required_slots`, `optional_slots`, `confirm`, `kb_docs`, `backend_action`). Two extra flags are added: `uses_customer_email` for `recover_password` and `newsletter_subscription`, and `kb_tips_first` for `technical_issue`. `kb_docs` is also filled for intents whose §7.11 row lists only a backend action, using the same mapping as `company_info.json["intent_to_kb_docs"]`.

## D-006 — Extra keys in `config.json` (P0)
- `paths` has keys for every data sub-folder plus `config_dir`, `docs` and `logs`, so that `get_path("kb")` and similar calls work. The spec lists only `data`, `models` and `reports`.
- A `logging` block (level, file, rotation, `mask_pii`) is added, because R5 says no hard-coded settings.

## D-007 — PII masking applies at every log level (P0, spec §11)
The spec requires masking at INFO. The `PIIMaskingFilter` masks DEBUG records too, so `--debug` runs also keep raw e-mails and phones out of `logs/chatbot.log`. It can be turned off with `logging.mask_pii = false`.

## D-008 — Support-hours timezone (P0)
`company_info.json` stores `timezone: "Africa/Cairo"` and a fixed `utc_offset_hours: 2`. On Windows, `zoneinfo` needs the `tzdata` package, which is not an allowed dependency. Off-hours logic should use `zoneinfo` when it is available and fall back to the fixed offset. Egypt's summer DST (+3) can therefore be off by one hour on Windows without `tzdata`. This is acceptable for a mock support desk.

## D-009 — Fictional contact details (P0)
Support e-mail and website use the reserved `.example` TLD (`support@novatech.example`), so no real domain appears in bot replies.

## D-010 — Python version (P0)
Developed on Python 3.13 (spec: ≥ 3.10). Version pins needed for that interpreter are recorded below as they come up.

## D-011 — TF32 is set through the new `fp32_precision` API (P-G0, spec §18.2)
The spec sets `torch.backends.cuda.matmul.allow_tf32` / `cudnn.allow_tf32`. From torch 2.9 these legacy flags are superseded by `torch.backends.*.fp32_precision` ("tf32" / "ieee"), and torch raises an error when the two APIs are mixed in one process. transformers 5 uses the new API, so `hw.setup_backends` uses it too (and the legacy flags on older torch). The behaviour is the same: TF32 on when `hardware.allow_tf32` is true.

## D-012 — `activation_checkpointing` in TrainingArguments (P-G0, spec §18.3)
transformers 5 renamed `TrainingArguments.gradient_checkpointing` to `activation_checkpointing` (the old name is a deprecated alias). `hf_utils.checkpointing_key()` picks the name the installed version uses, alongside the `eval_strategy` / `evaluation_strategy` check the spec asks for. `group_by_length` became `train_sampling_strategy="group_by_length"` and is handled the same way.

## D-013 — Entity-level metrics written in P-G0 (spec §7.x E3, P5)
`hf_utils.compute_metrics_tokens` needs entity-level F1 from `evaluation/metrics.py` (no seqeval). The BIO span decoder and entity P/R/F1 were therefore written in P-G0. P5 adds the remaining metrics (MRR, P@k, QWK, MAE, Pearson) to the same module.

## D-014 — OOM recovery details in `training/loop.py` (P-G0, spec §18.3)
- "Reload the last checkpoint" is a CPU-RAM snapshot (model, optimizer, scheduler, scaler) taken at the start of every epoch. The epoch that ran out of memory is repeated from it with the smaller batch. This avoids writing optimizer state to disk every epoch. The best weights are still saved to `models/<name>/best/model.pt`.
- The scheduler keeps its step count after a halving: batch ÷ 2 and accumulation × 2 keep the number of optimizer steps per epoch.
- The CPU fallback uses `cpu_overrides` (the CPU-profile batch size / accumulation), passed by the caller, because the loop does not know which CPU-profile block belongs to which model.
- The trainer-level OOM retry (`hf_utils.train_with_oom_retry`) calls a `build_trainer(args)` factory again, so each retry starts from a freshly built model.

## D-015 — Every augmented training sample gets at least one typo (P-G0, spec §18.3)
With `p_word = 0.1`, short utterances often came through `typo_noise` unchanged, so far fewer than the intended ~30% of samples were actually augmented. `augment_text` now forces one typo when none was drawn, which matches the noisy test set (1–2 edits per utterance). Casing noise is still applied separately. Placeholders, mask tokens (`[ORDER]`, `__EMAIL__`) and words with digits are never changed.

## D-016 — Data preparation lives in `chatbot/data_prep/` (P1)
`scripts/prepare_data.py` only runs the steps; the logic is in `chatbot/data_prep/` (`bitext`, `slot_values`, `synthetic`, `splits`, `mock_backend`, `checks`) so it can be unit-tested. `chatbot/nlu/slot_data.py` holds `PLACEHOLDER_TO_SLOT` and the BIO builder (spec §6.2), and `chatbot/qa/kb_docs.py` holds KB loading and paragraph ids for P6. Neither package is in the §4 layout.

## D-017 — Intent CSVs: placeholders filled, extra columns (P1, spec §6.6)
Bitext instructions contain `{{Order Number}}`, `{{Person Name}}` and similar placeholders, but real users type values. Every placeholder in the `text` column is therefore filled with one sampled value, for Bitext and synthetic rows alike. The masker of P2 then turns e-mails and order numbers into `__EMAIL__`, `__ORDER__`, … exactly as it does at inference. The CSVs keep the spec columns `[text, intent, category, source]` and add `template` (the original with placeholders, used by dynamic re-filling and the response retriever) and `group` (the leakage unit, see D-018).

## D-018 — Splits are made by source utterance, stratified by intent (P1, spec §6.4/§6.6)
- Bitext has 2,237 duplicate instructions. Instructions are de-duplicated by a *canonical template* (placeholders replaced by their slot, lower-case, single spaces). `{{Account Type}}` and `{{Account Category}}` both map to `account_type`, so templates that differ only there count as one. 26,872 rows become 24,039 distinct templates, and 23,999 Bitext rows after the filled texts are de-duplicated against each other and the synthetic data.
- The split unit is the group: a canonical Bitext template, a META seed phrase or a TECH template. `train_test_split` runs twice over groups, stratified by intent (`random_state=42`), as in §6.6. So a seed phrase and all its prefix, suffix and typo variants are in the same split, and a TECH template's test variants are unseen wordings.
- The slot split follows the intent split (both BIO fillings of an utterance stay with it), so the joint intent+slot model never trains on a test utterance. Answer-only examples are split by template. Classes with fewer than 10 groups share one "rare" stratum.
- Different sources can still produce the same text (e.g. answer-only "shipping to {country}" and a Bitext instruction with the same words). `drop_cross_split_duplicates` removes such val/test copies; 1 example in the current run.
- `prepare_data.py` asserts that texts, groups and slot sources are disjoint across train / val / test.

## D-019 — BIO tokenizer (P1, spec §6.4/§7.2)
The BIO data needs character offsets, and NLTK `word_tokenize` rewrites quotes and splits e-mail addresses. Slot data therefore uses NLTK's `RegexpTokenizer.span_tokenize` (course: regexp tokenization) with the pattern `\+\d+|\w+(?:[-.@'/+]\w+)*|[^\w\s]`. This keeps `sara.ali@gmail.com`, `ORD-100234`, `INV-2026-00123`, `SN-…` and "don't" as single tokens. `augment.default_value_tokenizer` uses the same function, so dynamic re-filling produces the same tokens. P2's `tokenizer.regexp_tokens` should reuse `slot_data.SLOT_TOKEN_PATTERN` for slot work.

## D-020 — Slot mapping and value pools (P1, spec §6.2/§6.3)
- `PLACEHOLDER_TO_SLOT`: Order Number → order_number, Invoice Number → invoice_number, Person Name / Client * Name → customer_name, Account Type / Account Category → account_type, Delivery City → city, Delivery Country → country, Refund Amount / Money Amount → refund_amount. All 9 instruction placeholders are mapped (none falls into `other`).
- Bitext writes amounts as `{{Currency Symbol}}{{Refund Amount}}`. Both map to refund_amount and are filled from the extra pools `currency_symbol` / `amount_number`, and adjacent spans of the same slot are merged, so "$120" is one B/I span.
- A space is inserted when a placeholder is glued to a word ("bill{{Invoice Number}}").
- `slot_values.json` is generated by `prepare_data.py` (seed 42) from NLTK names plus hand-written surnames, Arabic first names, cities, countries and streets. It also has a `payment_method_canonical` table (e.g. "visa card" → "credit card") for the P5 validators.
- Answer-only templates live in an extra file `data/synthetic/templates_answers.json`. These examples get the intent label `inform` (the label the P7 inform-override rule uses). Slot JSONL rows add `id`, `src`, `text` and `spans` to the spec fields.

## D-021 — Config additions (P1)
`dataset.expected_n_intents` (27), a `resources` block (NLTK packages, spaCy model, the CPU SBERT id, and the HF models to pre-download as dotted config keys, so every model id is written once), and a `data_prep` block (synthetic counts, typo / affix rates, BIO fillings, answer-only count, noisy-test edits, KB limits, eval sizes, mock-backend sizes and reference date 2026-12-14).

## D-022 — How models are downloaded (P1, spec §2.4)
`download_resources.py` uses `huggingface_hub.snapshot_download`, the download layer of `transformers` / `datasets` (installed with them, not a new library). It resolves Hub redirects and the configured aliases, and fetches one weight format only (safetensors, else `pytorch_model.bin`; no ONNX / OpenVINO / TF / Flax). Requested and resolved ids, revision and status go to `models/MANIFEST.json` under `"resources"`. `train_all.py` will add its artefacts to the same file. NLTK names unknown to the installed NLTK are logged and ignored.

## D-023 — Bitext-derived files are not committed (P1)
`data/raw/` was already ignored. `data/processed/` splits and BIO data (~10 MB) and `data/eval/noisy_test.csv` are derived from it and regenerated deterministically by `prepare_data.py`, so they are git-ignored as well. This also keeps redistributed Bitext text out of the repository. The small reports (`placeholders_report.json`, `prepare_report.json`), hand-written files, synthetic templates, `slot_values.json`, KB and mock-backend fixtures are committed. Tests on generated files skip when they are missing.

## D-024 — KB documents and KB evaluation files (P1, spec §6.7/§18.7)
- 12 documents of 335–413 words; paragraphs are numbered from 1 after the title line (`refund_policy#2`). The golden answers of D3, D5 and D7 are KB sentences.
- `kb_qa_eval.json` has a `split` field: the first 50 questions are `fit` (only for fitting the similarity weights, §7.7) and the last 30 are `heldout` (E4 reporting, "30 held-out KB questions"). `relevance_score` is a 1–5 judgement of how well the paragraph / sentence answers the question. 9 questions are deliberately only partly or not answered by the KB (scores 1–3), so Pearson / QWK have variance. E5 retrieval metrics should use questions with relevance ≥ 3.
- `answer_sentence` is copied from `sent_tokenize` of its paragraph, and `prepare_data.py` checks that it matches exactly.
- `kb_train_questions.json` (251 questions, 3–4 per paragraph) is hash-checked against the eval file: no overlap.

## D-025 — Scripted dialogues and reference summaries (P1, spec §9 E7/E8)
40 dialogues: 12 resolved_by_bot, 8 ticket_created, 20 handed_off. Each starts with onboarding (name, e-mail, phone or "skip"). The expected block lists acceptable alternative intents and escalation reasons (several rules can fire, e.g. always_escalate_intent vs frustration in D4); `"*"` means any non-empty free-text slot. The fake clock is Monday 2026-12-14 11:00 Cairo time (inside support hours). The 20 reference summaries cover the 20 handed_off dialogues. The orders and accounts the dialogues use are pinned in `data_prep/mock_backend.py` (e.g. ORD-100023 = Sara Ali's NovaBuds 2, shipped, arriving 18 Dec 2026), and a check asserts that each order belongs to the dialogue's customer. `delete_account` is ESCALATE-type but not in `always_escalate_intents`, so its escalation reason is not settled yet; it is left out of the eval dialogues until P8 decides it.

## D-026 — Known bias of the synthetic TECH data (P1, for P4)
TECH_SUPPORT utterances often contain product names (`NovaBook Pro 14`), while Bitext utterances never do, so a classifier may learn "product name → technical_issue / warranty_claim". About 28% of the TECH templates (41 of 145) use generic nouns ("my laptop"), and the TECH variants are de-duplicated on the template before filling. P4 error analysis should check product-name utterances of other intents (e.g. "I want to return my NovaBook").

### Version pins
None needed. On Python 3.13, pip resolved everything without the `numpy<2` / `scipy<1.14` fallback (2026-12-14). Resolved versions: torch 2.11.0+cu128, numpy 2.5.5, scipy 1.18.1, gensim 4.4.0, spacy 3.8.21, nltk 3.10.4, scikit-learn 1.10.0, transformers 5.27.1, sentence-transformers 6.3.0, datasets 5.2.0, evaluate 0.4.6, accelerate 1.16.0.

Note on D-008: `tzdata` arrives as a transitive dependency of pandas, so `zoneinfo` works in this environment. The fixed-offset fallback stays for safety.
