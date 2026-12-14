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

### Version pins
None needed. On Python 3.13, pip resolved everything without the `numpy<2` / `scipy<1.14` fallback (2026-12-14). Resolved versions: torch 2.11.0+cu128, numpy 2.5.5, scipy 1.18.1, gensim 4.4.0, spacy 3.8.21, nltk 3.10.4, scikit-learn 1.10.0, transformers 5.27.1, sentence-transformers 6.3.0, datasets 5.2.0, evaluate 0.4.6, accelerate 1.16.0.

Note on D-008: `tzdata` arrives as a transitive dependency of pandas, so `zoneinfo` works in this environment. The fixed-offset fallback stays for safety.
