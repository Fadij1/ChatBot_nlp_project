# Nova — Customer-Support Chatbot with Human Handoff

NLP course project 1 (Chatbot). **Nova** is a task-oriented support bot for the fictional tech retailer **NovaTech**. It greets the customer and collects their details. It then classifies the request (35 intents), extracts slots (order number, email, device, …), and asks for anything still missing. Policy questions are answered from a knowledge base and simple actions run against a mock backend. When a human is needed, Nova hands the conversation to a customer-care executive along with a ticket and an automatic summary.

The full specification is in [chatbot_project_spec.txt](chatbot_project_spec.txt) and the progress tracker is [CHECKLIST.md](CHECKLIST.md). Every design decision or deviation goes in [docs/DECISIONS.md](docs/DECISIONS.md).

> **Status:** complete (P0–P10 and the GPU phases P-G0–P-G5). 16 of the 22 evaluation targets are met; the misses are listed under [Results](#results) and [Limitations](#limitations). Full tables: [reports/SUMMARY.md](reports/SUMMARY.md). Course topics → code: [docs/COURSE_MAPPING.md](docs/COURSE_MAPPING.md).

**Quick start** (after [Setup](#setup), [Data](#data) and [Training](#training)): `python scripts/chat.py` in one terminal (or the desktop window `python scripts/gui.py`), `python scripts/agent.py --name Omar` in another. The [demo script](#demo-script-d1-d3-d4) walks through three conversations.

---

## Setup

Requires Python ≥ 3.10 (developed on 3.13) and, for the GPU profile, an NVIDIA GPU (target: RTX 4060 Laptop, 8 GB).

```powershell
python -m venv .venv
.venv\Scripts\activate
# 1) CUDA build of PyTorch FIRST (get the exact command from pytorch.org; cu128 shown)
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2) everything else (torch is intentionally NOT in requirements.txt)
pip install -r requirements.txt
python -m spacy download en_core_web_sm
# 3) check CUDA + bf16 (must end with "CUDA OK")
python scripts/check_gpu.py
pytest                 # add -m "not gpu" on a machine without CUDA
```

`check_gpu.py` on the development laptop (2026-12-14; re-run on 2026-12-20 for P10 with the same output):

```text
torch version        : 2.11.0+cu128
torch.version.cuda   : 12.8
cuda available       : True
device               : NVIDIA GeForce RTX 4060 Laptop GPU
compute capability   : 8.9
total VRAM           : 8.00 GB
bf16 supported       : True
cuDNN version        : 91900
4096x4096 bfloat16 matmul : 5.66 ms  (24.3 TFLOP/s)
peak VRAM (test)     : 0.18 GB
CUDA OK
```

If it prints `CUDA NOT AVAILABLE`, a CPU-only torch was installed: re-run step 1 inside the venv. Without CUDA everything still runs on the CPU profile (with a WARNING).

Then build everything, in this order (details in the sections below):

```powershell
python scripts/download_resources.py   # NLTK data, spaCy model, Bitext dataset, HF models
python scripts/prepare_data.py         # splits, synthetic data, KB, eval files, mock backend
python scripts/train_all.py --profile gpu   # all training steps (about 2.5 h on the RTX 4060; --profile cpu for the light set)
python scripts/evaluate_all.py --rerun all  # E1–E10 → reports/SUMMARY.md
```

`pytest -m "not slow"` runs the fast tests in about 2 minutes without any trained model; `pytest` also runs the slow ones (real models, golden dialogues on both profiles, the two-process handoff).

### Laptop GPU tips
- Keep the charger plugged in and use Windows power mode "Best performance".
- On Optimus laptops, set `python.exe` to "High performance NVIDIA processor".
- Close GPU-accelerated apps while training, and watch `nvidia-smi -l 2` in another terminal.
- Set `HF_HOME` to a drive with ≥ 20 GB free.

## Repository layout

```
config/        config.json (all hyper-parameters), company_info.json, intents_schema.json
data/          raw/ synthetic/ processed/ kb/ eval/ mock_backend/ sessions/ handoff/
models/        trained artefacts (git-ignored)
reports/       evaluation outputs
docs/          DECISIONS.md, COURSE_MAPPING.md
chatbot/       the Python package (one sub-package per pipeline stage)
scripts/       CLIs: data prep, training, evaluation, chat, agent console, chat window (gui.py)
tests/         pytest suite
```

## Architecture

One customer turn, from the keyboard to the reply (GPU-profile models in brackets; the CPU profile uses the classical / RNN models and falls back to them whenever CUDA or a GPU model is missing):

```
 terminal 1: scripts/chat.py (chatbot/cli/customer.py)
        │  text
        ▼
 ┌─────────────────────────── DialogueManager.handle()  (dialogue/manager.py) ────────────────────────────┐
 │  NLU.parse()  (nlu/pipeline.py)                                                                        │
 │   ├─ Preprocessor: regex clean + entity masking → tokenize → spell-correct → stopwords → lemma / POS   │
 │   ├─ Intent: soft-voting ensemble  bigru + sbert_lr (+ tfidf_svm)   [RoBERTa + tfidf_svm + bigru_gpu]  │
 │   │          + out-of-scope rule (low confidence AND low similarity to every training utterance)       │
 │   ├─ Entities: regex > expected slot > tagger (BiLSTM [BERT]) > spaCy/NLTK NER > dictionary → validate │
 │   └─ Sentiment: SST-2 DistilBERT [Twitter-RoBERTa] + lexicon + CAPS + "!" → frustration score          │
 │                                                                                                        │
 │  policy steps, in order:                                                                               │
 │  0 record the turn   1 global commands (/agent /restart /quit)                                         │
 │  2 live handoff? → relay the message to the agent, the bot stays silent                                │
 │  3 EscalationPolicy (handoff/escalation.py): explicit request, always-escalate intent, repeated        │
 │    fallback, frustration, failed slot, low-confidence sensitive intent, backend refusal                │
 │  4 onboarding (name, e-mail, phone)   5 confirmation (yes / no)                                        │
 │  6 slot collection (any order, invalid → re-ask, intent switch → stack), then execute by type:         │
 │      INFO     → KB QA (qa/: question analysis → retrieval [hybrid MPNet + re-ranker] → answer          │
 │                 [SQuAD2 reader]) else retrieved Bitext reply [FLAN-T5 + 5 guardrails]                  │
 │      ACTION   → mock backend (backend/mock_api.py) → template reply                                    │
 │      TICKET   → non-urgent ticket (technical issues: KB tips first)                                    │
 │      ESCALATE → collect details, then live handoff                                                     │
 │  7 idle: small talk, new intent, or ELIZA clarification (dialogue/eliza.py) when it cannot place it    │
 │  8 resume a stacked intent ("Now, back to ...")   9 personalise, save data/sessions/<id>.json          │
 │  the whole turn: try/except → "internal_error" handoff                                                 │
 └───────────────────────────────────────────────┬────────────────────────────────────────────────────────┘
                                                 │ handoff
                                                 ▼
      handoff/tickets.py: data/handoff/tickets.jsonl + one message file per ticket
      handoff/summarizer.py: extractive summary [+ DistilBART abstractive]
                                                 │ polled every handoff.poll_interval_sec (1 s) by both processes
                                                 ▼
 terminal 2: scripts/agent.py --name Omar (chatbot/cli/agent.py): list / open / reply / close
```

Offline, the scripts build everything the chat loads:

```
download_resources.py ─► prepare_data.py ─► train_all.py ─► models/ + MANIFEST.json ─► evaluate_all.py ─► reports/SUMMARY.md
 (NLTK, spaCy, Bitext,   (splits, synthetic    (24 steps:      (git-ignored)              (isolation check,
  HF models)              data, KB, eval,       POS … generator)                          E1–E10)
                          mock backend)
```

## Configuration

Every hyper-parameter and threshold is read from `config/config.json`. Nothing is hard-coded (rule R5). JSON allows no comments, so the keys are documented here.

| Key | Meaning |
|---|---|
| `seed` | Global seed (42) for `random`, numpy, torch, sklearn and gensim. |
| `hardware.profile` | `"gpu"` or `"cpu"`. `gpu` falls back to `cpu` with a WARNING when CUDA is missing. |
| `hardware.device` | `"auto"`, `"cuda"` or `"cpu"`. |
| `hardware.precision` | `"bf16"`, `"fp16"` or `"fp32"`. RTX 40xx supports bf16; fp16 needs a GradScaler. |
| `hardware.allow_tf32` | Enable TF32 matmuls/cuDNN on Ampere+ GPUs. |
| `hardware.vram_gb` | VRAM budget used when sizing batches. |
| `hardware.dataloader_num_workers` | 0 on Windows; 2–4 on Linux. |
| `hardware.inference_half_precision` | Run inference in half precision on GPU. |
| `paths.*` | Folder of each artefact type, relative to the project root (`data`, `models`, `reports`, `raw`, `synthetic`, `processed`, `kb`, `eval`, `mock_backend`, `sessions`, `handoff`, `config_dir`, `docs`, `logs`, `nltk_data`). Read with `chatbot.config.get_path(key)`. `nltk_data` (`models/nltk_data`) is where `download_resources.py` puts the NLTK packages; importing `chatbot` puts it first on NLTK's search path (DECISIONS D-068). |
| `logging.*` | Log level, file name, rotation size/backups and `mask_pii` (mask e-mails/phones in logs). |
| `dataset.hf_name` | Hugging Face id of the Bitext customer-support dataset. |
| `dataset.local_csv_fallback` | Offline cached copy of the dataset. |
| `dataset.split` | Stratified train/val/test ratios (80/10/10 by intent). |
| `dataset.expected_n_intents` | Number of Bitext intents `prepare_data.py` asserts (27). |
| `resources.nltk_packages` / `spacy_model` | What `download_resources.py` installs. |
| `resources.sbert_model` | CPU-profile SBERT encoder (all-MiniLM-L6-v2). |
| `resources.hf_models_cpu` / `hf_models_gpu` | Hugging Face models to pre-download, given as dotted config keys (e.g. `gpu.reader.model`) so each id is written in one place only. |
| `resources.hf_model_aliases` | Older ids to try when a model id is not found on the Hub. |
| `data_prep.*` | `prepare_data.py` settings: synthetic utterances per META / tech intent, typo rate and prefix/suffix probability, BIO fillings per utterance, answer-only examples, noisy-test edits, KB doc length limits, eval-file sizes and the mock-backend sizes and reference date. |
| `preprocessing.lowercase` | Lower-case text for the classical models. |
| `preprocessing.remove_stopwords_for_classical` | Drop stopwords for TF-IDF/NB models. Transformers always keep them. |
| `preprocessing.keep_words` | Stopwords that are never removed (negations, wh-words, pronouns). |
| `preprocessing.normalizer` | `"lemma"`, `"porter"`, `"snowball"`, `"lancaster"` or `"none"`. |
| `preprocessing.spell_*` | Spelling correction on/off, max edit distance, minimum word length. |
| `preprocessing.strip_emoji` | Remove emoji in `clean()` (the raw text is kept for sentiment). |
| `pos.tagger` | `"auto"` picks the best POS tagger by held-out accuracy in `reports/pos.json`; or `"hmm"`, `"backoff"`, `"nltk"`. |
| `pos.train_corpus` / `tagset` / `test_ratio` | Tagger training corpus, universal tagset, test split. |
| `pos.hmm_smoothing_k` / `hmm_min_count` / `hmm_unk_classes` | HMM add-k smoothing; words seen fewer times become `<UNK>`; suffix-shaped `<UNK>` classes. |
| `pos.lowercase_augment` | Also train every tagger on lowercased copies of the sentences (chat text is mostly lowercase). |
| `pos.brill_max_rules` | Rules learned by the Brill tagger. |
| `word2vec.*` | Word2vec settings (`sg=1` skip-gram, negative sampling, epochs, …). `backend`: `"torch"` trains SGNS on the GPU (`word2vec.torch.*`: batch size, learning rates for SG / CBOW, sub-sampling, noise exponent, duplicate averaging); without CUDA, or with `"gensim"`, gensim trains on the CPU (`workers`). `corpus` turns the Bitext-response / KB / Brown sources on or off; `probe_words`, `doesnt_match`, `report_topn` and `acceptance_neighbours` drive the intrinsic report `reports/w2v.json`. |
| `representation.cooccurrence` | Co-occurrence baseline: window, vocabulary size, SVD dimensions, PPMI re-weighting. |
| `representation.sbert_batch_size` | Batch size of the SBERT sentence encoder. |
| `intent.production_model` | CPU-profile intent model: `tfidf_svm`, `tfidf_lr`, `nb`, `w2v_lr`, `bigru`, `sbert_lr`, `distilbert` or `ensemble`. |
| `intent.ensemble_members` | Members of the CPU soft-voting ensemble. |
| `intent.tfidf` | Word/char n-gram ranges, `min_df`, sublinear TF. |
| `intent.train_models` | Intent models the `intent` training step builds (`distilbert` is added when enabled). |
| `intent.classical` | TF-IDF / NB models: `C_grid` (LR and SVM), `alpha_grid` (NB), `max_iter`, SVM calibration folds, `class_weight` (`balanced`), `nb_fit_prior` (false = uniform priors), `n_jobs` of the grid search. Also used by `w2v_lr`. |
| `intent.rnn` | BiGRU hyper-parameters (CPU profile): sizes, dropout, lr, batch, epochs, patience, clipping, `max_len`, `init_from_word2vec`, `min_freq` (vocabulary), `pooling` (`last_max` = final states + max-pool; `last`), `weight_decay` (0 = Adam), `amp` (bf16 autocast on CUDA), `class_weights` (`sqrt_inv`, `balanced` or `none`), `predict_batch_size`. |
| `intent.simple_rnn` | Overrides of `intent.rnn` for the plain-RNN comparison model (unidirectional `nn.RNN`, last state). |
| `intent.w2v` | `vectors`: which saved word2vec model `w2v_lr` averages (`sg`, `cbow`). |
| `intent.sbert_lr` | `C_grid` of the LR on SBERT embeddings (unit-length vectors need larger C). |
| `intent.ensemble` | Ensemble tuning: `tune_weights` + `weight_step` (simplex grid on val), `similarity` (`sbert`, TF-IDF fallback) for the OOS test, `confidence_grid` / `similarity_grid` (`[start, stop, step]`), `max_gap_to_best_member` (0.005 = the spec's 0.5 F1 points). |
| `intent.distilbert` | Optional DistilBERT fine-tune (CPU profile only, off by default): `model`, epochs, lr, batch, `max_len`, `train_subset`, `predict_batch_size`. When enabled, it is skipped without CUDA unless `train_all.py --force-distilbert` is given. The flag also trains it when disabled. |
| `intent.gpu_production_model` / `gpu_ensemble_members` | GPU-profile production model (`ensemble_gpu`, or a single GPU model) and the ensemble's members with their start weights (`roberta` stands for the better of RoBERTa / DeBERTa). Used when the profile is gpu and CUDA is present; otherwise the CPU model is loaded. |
| `intent.oos_confidence_threshold` / `oos_similarity_threshold` | Defaults of the out-of-scope rule (below both -> OOS); the tuned values are in `reports/thresholds.json` and `models/intent/ensemble/`. |
| `intent.switch_intent_confidence` | While the bot waits for a slot, a short message with a valid value becomes the `inform` pseudo-intent, unless the classifier is at least this sure of a different, non-meta intent than the active one. |
| `slots.production_tagger` | CPU-profile tagger of the entity extractor: `bilstm` or `hmm`. |
| `slots.gpu_production_tagger` | GPU-profile tagger: `auto` (the trained `bert` tagger or joint slot head with the better val entity-F1), `bert` (alias `transformer`) or `joint`. Without CUDA or a trained GPU tagger the extractor falls back to `production_tagger`. |
| `slots.train_models` / `gpu_train_models` | Taggers the `slots` step trains (`hmm`, `bilstm`; `bilstm_gpu` only on the GPU profile). |
| `slots.hmm` | HMM slot tagger: add-k `smoothing_k`, `min_count` (rarer tokens become `<UNK>` shape classes). |
| `slots.rnn` | BiLSTM slot tagger: `embedding_dim` (skip-gram init when `init_from_word2vec`, `w2v_vectors`), `shape_dim` (orthographic-shape embedding), `hidden_dim`, `num_layers`, dropout, lr, batch, epochs, patience (early stopping on val entity-F1), clipping, `weight_decay`, `min_freq`, `predict_batch_size`. |
| `slots.extractor.max_confidence` | Confidence ceilings of the learned sources (tagger 0.90, NER 0.85, name heuristics 0.90), so the regex (0.99) and the expected-slot extractor (0.95) always rank first. |
| `slots.max_attempts_per_slot` | Invalid answers allowed before escalating. |
| `similarity.weights` | Start weights of the 7 similarity measures (char, term, tfidf, lsa, wordnet, w2v, sbert). With `learn_weights` the `similarity` step replaces them by logistic-regression weights fitted on the 50 `fit` KB questions (`models/similarity_weights.json`). |
| `similarity.lsa_components` | SVD dimensions for LSA. |
| `kb_qa.*` | `top_k_passages` / `top_k_sentences` / `max_answer_sentences`, `min_answer_score` (below it: no answer), `candidate_docs` (TF-IDF document pre-selection), `intent_boost` (+0.10 for the intent's KB docs), `keyword_boost` (0.05 × fraction of focus keywords in the passage), `answer_type_bonus` (+0.10 when a sentence matches the expected answer type), `passage_weight` (share of the passage score in sentence ranking), `sentence_margin` (extra sentences must be this close to the best). |
| `sentiment.hf_model` / `use_transformer` | CPU sentiment model; the lexicon fallback is used when it is disabled or missing. |
| `sentiment.frustration_weights` | Mix of negative probability, lexicon, CAPS and `!` in the frustration score. |
| `escalation.always_escalate_intents` | Intents handed to a human once their details are collected. |
| `escalation.max_consecutive_fallbacks` | Misunderstood turns in a row before handoff. |
| `escalation.frustration_single_turn` / `frustration_two_turns` | Frustration thresholds (one turn / two turns in a row). |
| `escalation.low_confidence_sensitive` / `sensitive_intents` | Below this confidence, sensitive intents get a clarifying question first. |
| `escalation.clarify_max_denials` | "No" answers to that clarifying question before a (low-priority) handoff. |
| `dialogue.agent_wait_notice_sec` | Seconds in live handoff without an agent before the one-time "An agent will be with you shortly". |
| `dialogue.eliza_echo_max_words` | Longest echo of the customer's words in the ELIZA clarification. |
| `dialogue.kb_fallback_min_words` | Shortest out-of-scope question tried on the KB before the clarification. |
| `dialogue.free_text_min_request_words` | Content words (beyond entities and request words) needed to take a free-text slot from the request itself. |
| `dialogue.persist_sessions` | Save the dialogue state to `data/sessions/<id>.json` after every turn. |
| `response.max_sentences` | Trim retrieved responses to this many sentences (list lines count as one and a started list is finished). |
| `response.randomize_templates` | Pick template variants with the seeded RNG. |
| `handoff.summary_sentences` | Sentences in the extractive ticket summary. |
| `handoff.poll_interval_sec` | How often the CLIs poll the message channel. |
| `handoff.ignore_support_hours` | Live handoff at any time (demos; `chat.py --ignore-hours`). Default `false`: outside the support hours of `company_info.json` a handoff creates a queued ticket. |
| `handoff.transcript_lines` | Conversation lines the agent console prints when a ticket is opened (20). |
| `gpu.seeds` | Seeds for multi-seed GPU runs (mean ± std reported). |
| `gpu.word2vec_vector_size` | 300-d word2vec for the GPU RNNs. |
| `gpu.bigru` / `gpu.bilstm_slots` | Larger RNN settings for the GPU profile. |
| `gpu.bigru` | GPU BiGRU (`bigru_gpu`): overrides of `intent.rnn` (300-d, 2 × 256, batch 128, 25 epochs), `w2v_vectors` (`sg_gpu` = the 300-d skip-gram), `calibrate` (temperature on val). |
| `gpu.intent_roberta` / `gpu.intent_deberta` | Transformer intent classifiers: `lr_grid` (LR search on the first seed), epochs, patience, warmup, weight decay, label smoothing, `augment_prob` / `augment_p_word` (typo + casing noise on train rows), `max_len_percentile` (max_len = p99 of train token lengths, multiple of 8, ≤ 128), `predict_batch_size`; DeBERTa: `enabled`, `precision` (bf16 only). |
| `gpu.slots_bert` / `gpu.joint` | BERT slot tagger (`model`, `max_len`, `lr_grid`, epochs, patience, `dynamic_refill` of slot values, `augment_p_word` typo rate on `O` tokens) and the joint intent+slot model (`encoder`, `max_len`, lr, epochs, patience, `slot_loss_weight`, dropout, `class_weights` of the intent loss, `dynamic_refill`, `augment_prob` of the intent rows). |
| `gpu.biencoder` | MPNet bi-encoder fine-tune (`model`, `max_seq_length`, batch, epochs, lr, warmup, `n_paraphrase_pairs`, `n_instr_response_pairs`, `use_hard_negatives`), `kb_repeat` (repeat the KB pairs per epoch), `kb_negatives` (`same_doc` or `mined` with the current model) / `kb_n_negatives`, `holdout_frac` (KB training questions kept for every choice), `eval_steps`, `hybrid_weight_dense` (default dense weight of the hybrid search). |
| `gpu.reranker` | Cross-encoder re-ranker (`model`, `finetune`, epochs, lr, batch, `n_hard_negatives`, `max_length`), `rerank_top_n` / `keep_top_k`, `fusion_alpha` (1 = plain re-ranking, < 1 mixes in the first-stage score; the tuned value is in `models/kb_retrieval_tuned.json`). |
| `intent.gpu_oos_similarity` / `similarity.gpu_embedding` / `response.gpu_use_biencoder` | GPU profile uses of the fine-tuned bi-encoder (spec §18.5 / §18.7): the GPU ensemble's out-of-scope similarity, the embedding measure of the similarity scorer (the CPU baseline steps keep MiniLM), and the response retriever (instead of TF-IDF). Without CUDA or the trained model they fall back to MiniLM / TF-IDF. |
| `gpu.reader` | SQuAD 2.0 span reader (`model`, `max_seq_len`, `doc_stride`, `max_answer_len`, `min_span_score`, `top_k_passages`). |
| `gpu.biencoder` / `gpu.reranker` / `gpu.reader` | Fine-tuned retrieval stack for KB QA. |
| `gpu.generator` | FLAN-T5 response generator plus its guardrail thresholds. |
| `gpu.sentiment` / `gpu.summarizer` | GPU sentiment model and DistilBART abstractive summarizer. |

`config/company_info.json` holds the company facts used in responses and the KB: support contacts and hours, policies, products, `intent_to_kb_docs`, Bitext `placeholder_values` and `generic_placeholder_fallbacks`. `config/intents_schema.json` is the single source of truth for canonical slot names and for each intent's type, slots, confirmation, KB docs and backend action.

## Privacy

`data/sessions/` and `data/handoff/` contain customer PII (names, e-mails, phones, transcripts) and are git-ignored. Log files mask e-mails and phone numbers (`s***@gmail.com`, `+2010*****678`).

## Data

```
python scripts/download_resources.py           # NLTK packages, spaCy model, Bitext, HF models (--profile cpu for the light set)
python scripts/prepare_data.py                 # builds everything below (deterministic, seed 42)
```

| File | Content |
|---|---|
| `data/raw/bitext.csv` | Cached Bitext dataset (26,872 rows, 27 intents). Git-ignored. |
| `data/processed/intent_{train,val,test}.csv` | 35 intents (27 Bitext + 6 META + 2 TECH_SUPPORT), split 80/10/10 by source utterance and stratified by intent. Columns `text, intent, category, source, template, group`. Placeholders in `text` are filled with sampled values; `template` keeps the original. Git-ignored (regenerated). |
| `data/processed/slots_{train,val,test}.jsonl` | BIO slot data: 2 fillings per Bitext/TECH utterance + 3,000 answer-only replies. Fields `tokens, tags, intent, source, id, src, text, spans`. Git-ignored. |
| `data/processed/placeholders_report.json` | Placeholder frequencies in instructions vs responses, with the slot mapping. |
| `data/processed/prepare_report.json` | Counts of every generated file. |
| `data/synthetic/` | `templates_meta.json`, `templates_tech.json`, `templates_answers.json`, `slot_values.json` (value pools), `frustration_lexicon.json`. |
| `data/kb/*.txt` | 12 NovaTech policy documents (first line = title, blank-line paragraphs → ids `doc#1`, `doc#2`, …) and `kb_train_questions.json` (251 retriever training questions). |
| `data/eval/` | `kb_qa_eval.json` (80 questions: 50 for weight fitting, 30 held-out), `dialogues_eval.json` (40 scripted dialogues), `handoff_summaries_ref.json` (20 reference summaries), `noisy_test.csv` (typo version of the intent test split, git-ignored). |
| `data/mock_backend/` | `orders.json` (60), `refunds.json` (20), `accounts.json` (40). The orders used by the golden dialogues are pinned. |

`prepare_data.py` asserts that the 27 Bitext intents match the schema and that no text, source utterance or slot example is shared between train, val and test. It also asserts that no KB training question appears in the evaluation set and that the KB, eval and mock-backend files agree with each other. Evaluation files are never used for training.

## Training

```
python scripts/train_all.py                    # all steps implemented so far
python scripts/train_all.py --only pos spell   # or --skip preprocess
python scripts/train_all.py --only intent ensemble --force-distilbert   # also fine-tune DistilBERT
python scripts/train_all.py --only kb_index similarity       # KB QA: TF-IDF/LSA + SBERT cache, weights, E4/E5
python scripts/train_all.py --profile gpu --only intent_bigru_gpu intent_roberta joint ensemble_gpu
python scripts/train_all.py --profile gpu --only slots_bert  # BERT slot tagger (LR search + 3 seeds)
python scripts/train_all.py --profile gpu --only biencoder reranker kb_tune kb_qa_gpu   # GPU KB retrieval (P-G3)
python scripts/train_all.py --profile gpu --only generator response_eval summary_eval   # FLAN-T5 generator, E6, E7 (P-G4)
python scripts/train_all.py --profile gpu --only intent_roberta --seeds 1   # quick: seed 42 only (still the LR search)
python scripts/train_all.py --profile gpu --max-quality                  # also DeBERTa-v3-base
python scripts/train_all.py --profile gpu --resume       # continue an interrupted run (skips steps done with this config)
python scripts/train_all.py --list                       # the 24 steps, in order
```

Every step records its files, date, config hash and main validation metric in `models/MANIFEST.json`, and the GPU memory is released between steps. `--resume` skips a step only when the manifest shows it done with the **same config hash** and its files still exist, so any config change re-runs it.

| Step | Output |
|---|---|
| `pos` | Default, Regexp, Unigram, Bigram, Trigram (backoff chain), Brill and the from-scratch HMM, trained on treebank + Brown news (universal tagset, 90/10 split) → `reports/pos.json`, `models/pos_backoff.pkl`, `models/pos_hmm.pkl` |
| `spell` | Spelling-corrector vocabulary → `models/spell_vocab.json` |
| `preprocess` | `Preprocessor` output for the intent splits and the noisy test set → `data/processed/pre_{train,val,test,noisy}.pkl` |
| `w2v` | Word2vec skip-gram and CBOW trained on the GPU with PyTorch (100-d; plus 300-d skip-gram on the GPU profile; gensim on the CPU without CUDA) on train utterances + their Bitext responses + KB + Brown, a co-occurrence → PPMI → SVD baseline, the NLTK pretrained sample and a sentence-vector demo → `models/w2v_{sg,cbow}.model`, `reports/w2v.json` |
| `intent` | Intent models `nb`, `tfidf_lr`, `tfidf_svm` (TF-IDF word 1–2 + char 2–5 grams), `w2v_lr`, `simple_rnn`, `bigru` (PyTorch on the GPU) and `sbert_lr` (SBERT on the GPU), C / alpha tuned on val → `models/intent/<name>/`, `reports/intent_models.csv` (clean + noisy test) |
| `ensemble` | Soft-voting ensemble (`tfidf_svm` + `bigru` + `sbert_lr`): weights and out-of-scope thresholds tuned on val → `models/intent/ensemble/`, `reports/thresholds.json`, `reports/intent_eval.json` (per-intent report, 20 most confused pairs, E2 targets), `reports/intent_confusion.csv` |
| `slots` | BIO slot taggers: the from-scratch HMM (Viterbi, forward-backward confidences) and the BiLSTM (word + shape embeddings), plus `bilstm_gpu` on the GPU profile → `models/slots/<name>/`; E3 entity P/R/F1 per slot type on val and `slots_test` for every trained tagger (BERT and the joint slot head too) → `reports/slot_models.csv`, `reports/slot_comparison.csv`, `reports/slots_eval.json` |
| `kb_index` | TF-IDF + LSA (k = 150) fitted on the KB passages, the KB training questions and the TRAIN utterances; SBERT embeddings of the 74 KB passages → `models/similarity_resources.pkl`, `models/kb_sbert.npy` |
| `similarity` | Similarity weights learned on the 50 `fit` KB questions → `models/similarity_weights.json`; E4 (Pearson / MAE / QWK + ablation) and E5 (P@1, R@3, MRR, sentence accuracy, ROUGE-L) on the 30 held-out questions → `reports/similarity_eval.json`, `reports/similarity_ablation.csv`, `reports/kb_qa_eval.json` |
| `response` | Response retriever: TF-IDF over the 19,198 TRAIN Bitext (instruction, response) pairs of 27 intents → `models/response_retriever.pkl` |
| `intent_bigru_gpu` | GPU profile: BiGRU with `gpu.bigru` (300-d skip-gram init, 2 × 256), 3 seeds, temperature → `models/intent/bigru_gpu/` |
| `intent_roberta` | GPU profile: RoBERTa-base fine-tune (mask special tokens, typo/casing augmentation, weighted loss + label smoothing): LR search on seed 42, then seeds 1337 and 2026, temperature on val → `models/intent/roberta/` |
| `intent_deberta` | Same recipe for DeBERTa-v3-base (bf16 only); only with `--max-quality` or `gpu.intent_deberta.enabled` → `models/intent/deberta/` |
| `slots_bert` | GPU profile: BERT-base-cased token-classification slot tagger (first-sub-word label alignment, slot values re-drawn every epoch): LR search on seed 42, then seeds 1337 and 2026 → `models/slots/bert/`; refreshes the E3 comparison |
| `joint` | GPU profile: joint intent + BIO slot model (BERT-base-cased, shared encoder, two heads), 3 seeds → `models/intent/joint/`; refreshes the E3 comparison |
| `biencoder` | GPU profile: fine-tune all-mpnet-base-v2 (MNRL, paraphrase + instruction→response + KB question→paragraph triplets, KB pairs ×10 with mined hard negatives); best checkpoint on a hold-out of the KB training questions; hybrid weight → `models/biencoder/` |
| `reranker` | GPU profile: fine-tune the MiniLM cross-encoder on the KB training questions (kept only if it beats the zero-shot model) → `models/reranker/` |
| `kb_tune` | GPU profile: hybrid weight, re-ranker fusion alpha and reader threshold chosen on the hold-out of the KB training questions (evaluation questions are refused) → `models/kb_retrieval_tuned.json` |
| `kb_qa_gpu` | GPU profile: E5 ablation (TF-IDF, zero-shot / fine-tuned MPNet, hybrid, + re-ranker, fused) and reader answers on the 30 test questions (and all 80) → `reports/kb_qa_eval_gpu.json`, `reports/retrieval_ablation.csv` |
| `ensemble_gpu` | Calibrated soft voting (RoBERTa or DeBERTa + `tfidf_svm` + `bigru_gpu`, start 0.6/0.2/0.2), weights and OOS thresholds re-tuned on val → `models/intent/ensemble_gpu/`, `reports/thresholds_gpu.json`, `reports/intent_eval_gpu.json`, `reports/intent_confusion_gpu.csv`, `reports/intent_errors.csv` |
| `generator` | GPU profile: fine-tune FLAN-T5-base on the TRAIN (instruction → response) pairs (`{{Placeholders}}` kept, `{{` `}}` and newline added as tokens), bf16 + gradient checkpointing, epoch chosen on val ROUGE-L of 500 generated replies → `models/generator/` |
| `response_eval` | GPU profile: E6 on 1,000 TEST instructions: retrieval vs generator vs guarded generator, predicted and oracle intent, BLEU / ROUGE-1/2/L, guardrail rejections, guardrails on VAL gold replies → `reports/response_eval.json` |
| `summary_eval` | E7: extractive vs DistilBART abstractive handoff summaries, ROUGE-1/2/L against the 20 reference summaries → `reports/summary_eval.json` |

Every GPU run (LR search and seeds) is a row of `reports/gpu_training.csv` (E10: epochs, best epoch, time, peak VRAM, val metric, test metrics). Test scores are reported as mean ± std over the seeds; the kept checkpoint is the best-**val** seed.

POS tagging accuracy (E1, 854 test sentences, 19,608 tokens):

| Tagger | Accuracy | Lowercased test |
|---|---|---|
| Default (NOUN) | 0.3020 | 0.3020 |
| Regexp | 0.4637 | 0.4637 |
| Unigram | 0.9378 | 0.9369 |
| Bigram | 0.9432 | 0.9429 |
| Trigram | 0.9421 | 0.9419 |
| Brill (100 rules) | 0.9445 | 0.9447 |
| **HMM (Viterbi)** | **0.9474** | **0.9462** |

Word embeddings (P3, `reports/w2v.json`; 3.35M-token corpus, 15 epochs, 29,307-word vocabulary):

| Model | Trainer | Time | `most_similar("refund")` (top 5) | `doesnt_match(refund, cancel, return, keyboard)` |
|---|---|---|---|---|
| Skip-gram 100-d | PyTorch SGNS, RTX 4060 | 16.7 s (gensim CPU: 33.1 s) | reimbursement, rebate, reimbursements, restitution, compensation | keyboard |
| CBOW 100-d | PyTorch SGNS, RTX 4060 | 11.1 s (gensim CPU: 11.2 s) | reimbursement, request, eligible, eligibility, entitled | keyboard |
| Skip-gram 300-d (GPU profile) | PyTorch SGNS, RTX 4060 | 47.7 s (gensim CPU: 60.2 s) | — | return |
| Co-occurrence → PPMI → SVD 100-d | `torch.svd_lowrank`, RTX 4060 | 3.1 s | reimbursement, timeline, rebate, eligibility, refunds | keyboard |
| Google-News sample 300-d (NLTK) | pretrained | — | refunded, Refunds, Refund, reimburse, payment | keyboard |

Sentence vectors (cosine): "man bites dog" vs "dog bites man" = 1.0 for averaged word2vec (word order is lost) but 0.91 for SBERT. "i want my money back" vs "how do i get a refund" = 0.73 (mean w2v) / 0.61 (SBERT), vs the unrelated "my laptop screen is broken" = 0.57 / 0.21.

Intent classification (E2, P4 CPU baseline, `reports/intent_models.csv`; test = 2,661 utterances, 35 intents; noisy = the same test set with typos):

| Model | Val macro-F1 | Test macro-F1 | Noisy macro-F1 | OOS recall | Train | ms/utt | Device |
|---|---|---|---|---|---|---|---|
| `nb` (counts + MultinomialNB) | 0.9464 | 0.9485 | 0.9230 | 0.45 | 7.3 s | 0.007 | CPU |
| `tfidf_lr` | 0.9583 | 0.9579 | 0.9496 | 0.75 | 19.9 s | 0.035 | CPU |
| `tfidf_svm` (calibrated) | 0.9596 | 0.9503 | 0.9433 | 0.45 | 18.0 s | 0.041 | CPU |
| `w2v_lr` (TF-IDF-weighted skip-gram) | 0.9546 | 0.9478 | 0.9084 | 0.50 | 8.0 s | 0.021 | CPU |
| `simple_rnn` (unidirectional, last state) | 0.9665 | 0.9392 | 0.9149 | 0.55 | 18.5 s | 0.046 | RTX 4060 |
| `bigru` | 0.9578 | 0.9562 | 0.9362 | 0.55 | 43.0 s | 0.023 | RTX 4060 |
| `sbert_lr` | 0.9692 | 0.9731 | 0.9391 | 0.80 | 6.4 s | 0.230 | RTX 4060 |
| `distilbert` (8,000-row subset, 2 epochs; off by default) | 0.9686 | 0.9732 | 0.9487 | 0.80 | 82.1 s | 0.131 | RTX 4060 |
| **`ensemble`** (production) | **0.9778** | **0.9866** | **0.9670** | **0.90** | +9.7 s tuning | ~0.3 | CPU + GPU |

The RNNs use class-weighted cross-entropy (1/√freq), because the meta intents have ~200 training rows against ~790 for the others. Validation weight tuning gives the ensemble bigru 0.5 / sbert_lr 0.5 / tfidf_svm 0.0: the SVM adds nothing on val, so it is still loaded but gets zero weight. A message is out of scope when the top probability is < 0.40 and its SBERT similarity to every in-scope training utterance is < 0.40, or when the predicted label is `out_of_scope`. All CPU-profile E2 targets are met: macro-F1 0.9866 ≥ 0.95 (clean), 0.9670 ≥ 0.85 (noisy) and OOS recall 0.90 ≥ 0.80, with OOS precision 1.00.

Compared with the first P4 run (no RNN class weights, weights 0.4/0.3/0.3), the test macro-F1 rose from 0.9715 to 0.9866, mostly on the small meta intents (affirm, deny, greeting, goodbye). On val the ensemble moved only from 0.9770 to 0.9778, and those intents have 16–30 test examples each, so part of the test gain is noise. The remaining errors are greeting → goodbye (3), deny → affirm, get_invoice → check_invoice and greeting → affirm (2 each). The plain RNN has a high val F1 but generalizes worse to test and noisy text than the BiGRU.

Intent classification, GPU profile (E2, P-G1; same test sets; mean ± std over seeds 42 / 1337 / 2026, the kept model is the best-val seed; `reports/intent_models.csv`, `reports/gpu_training.csv`):

| Model | Best-seed val F1 | Test macro-F1 | Noisy macro-F1 | ECE test (T / T = 1) | OOS recall | Train (3 seeds) | ms/utt | Peak VRAM |
|---|---|---|---|---|---|---|---|---|
| `bigru_gpu` (300-d skip-gram, 2 × 256) | 0.9687 | 0.9501 ± 0.0073 | 0.9268 ± 0.0081 | 0.0096 / 0.0100 | 0.80 | 1.6 min | 0.04 | 0.12 GB |
| `roberta` (LR 1e-5 from {1e-5, 2e-5, 3e-5}) | 0.9924 | **0.9898 ± 0.0023** | 0.9614 ± 0.0056 | **0.0021** / 0.0772 | 0.90 | 24 min (5 runs) | 0.19 | 1.93 GB |
| `joint` (BERT-base-cased, intent + slots) | 0.9888 | 0.9772 ± 0.0021 | 0.9503 ± 0.0074 | 0.0054 / 0.0078 | 0.85 | 23 min | 0.25 | 2.17 GB |
| **`ensemble_gpu`** (roberta 0.6 / tfidf_svm 0.2 / bigru_gpu 0.2) | **0.9928** | **0.9908** | **0.9681** | 0.0095 | **0.90** (P 1.00) | +15 s tuning | 0.60 | — |

All GPU-profile E2 targets are met by `ensemble_gpu`: macro-F1 0.9908 ≥ 0.985 (clean), 0.9681 ≥ 0.93 (noisy), OOS recall 0.90 ≥ 0.90 and ECE 0.0095 ≤ 0.03. Against the CPU ensemble, test macro-F1 goes from 0.9866 to 0.9908, noisy from 0.9670 to 0.9681 and val from 0.9778 to 0.9928. Only 13 of the 2,661 test utterances are misclassified (`reports/intent_errors.csv`); the most frequent confusions are get_invoice → check_invoice and out_of_scope → registration_problems (2 each).

Notes:
- **RoBERTa alone almost matches the ensemble** (val 0.9924 vs 0.9928). The val weight search found no weights better than the start weights 0.6 / 0.2 / 0.2, so they stay. The ensemble mainly helps on noisy text (0.968 vs 0.961 for the RoBERTa mean).
- **Label smoothing makes RoBERTa under-confident** (fitted temperature ≈ 0.59 < 1). Temperature scaling on val cuts its test ECE from 0.077 to 0.002. Averaging calibrated members makes the ensemble slightly under-confident again (ECE 0.0095), still well inside the target.
- **OOS recall is exactly at the target.** It is 18 of the 20 out-of-scope test messages, so one more miss would fail it. Both misses are predicted as registration_problems. Since P-G3 the GPU ensemble's OOS similarity uses the fine-tuned bi-encoder (`intent.gpu_oos_similarity`); the re-tuned thresholds and all E2 GPU numbers stayed the same.
- **The joint model** trades a little intent accuracy (0.977) for a slot head with 0.9987 ± 0.0011 entity-F1 on `slots_test` (P-G2 target 0.95; see the slot table below).
- **DeBERTa-v3** (`--max-quality`) is implemented but not trained yet.

Slot tagging (E3; `slots_test`, 1,347 BIO sentences; entity-level F1, exact span + type; `reports/slot_comparison.csv`):

| Slot | HMM | BiLSTM | BiLSTM (GPU settings) | BERT-base-cased (P-G2) | Joint slot head |
|---|---|---|---|---|---|
| **All (micro)** | 0.952 | 0.996 | 0.996 | **1.000** | 0.999 |
| customer_name | 0.848 | 0.993 | 0.993 | 1.000 | 0.998 |
| country | 0.595 | 0.958 | 0.936 | 1.000 | 0.980 |
| city | 1.000 | 0.970 | 0.970 | 1.000 | 1.000 |
| phone | 0.847 | 0.980 | 1.000 | 1.000 | 1.000 |
| refund_amount | 0.843 | 0.975 | 1.000 | 1.000 | 1.000 |
| serial_number | 0.897 | 1.000 | 1.000 | 1.000 | 1.000 |
| order / invoice / email / device / payment / address / account type | 1.000 | 1.000 | 0.993–1.000 | 1.000 | 1.000 |
| val entity-F1 (same evaluator) | 0.932 | 0.972 | 0.991 | 0.994 | 0.992 |
| mean ± std over 3 seeds (test) | – | – | – | 0.998 ± 0.003 | 0.999 ± 0.001 |
| train time / ms per sentence | 0.2 s / 0.54 | 35 s / 0.07 | 21 s / 0.10 | 9 min (5 runs) / 0.32 | 11 min per seed (with intents) / 0.33 |

Both E3 targets are met: the BiLSTM (CPU) reaches 0.996 ≥ 0.90, and BERT (0.998 ± 0.003) and the joint slot head (0.999 ± 0.001) reach ≥ 0.95. The HMM is the classical baseline: it handles slots that context words identify (cities, orders, devices) but loses names, countries and amounts, because one first-order transition and one emission per token cannot tell "from Jordan" (a person in this data) from a country. The transformers close the last gaps (countries, names), which depend on casing and wider context. The test sentences are synthetic fillings of templates, so every learned tagger is close to perfect here; the differences matter more on real messages. The kept BERT run (seed 1337, best val) has no error on the test set. The LR search picked 3e-5 (val 0.9875 / 0.9897 / 0.9827 for 2e-5 / 3e-5 / 5e-5).

**Production tagger.** On the GPU profile the entity extractor uses the BERT tagger: `slots.gpu_production_tagger: auto` picks it over the joint head by val entity-F1 (0.9939 vs 0.9924). On the CPU profile, or without CUDA, it uses the BiLSTM. The regex extractors pass all 319 unit tests (≥ 30 per pattern).

The merged entity extractor (regex > expected slot > tagger > NER > dictionary, every value validated; value-level, same test sentences):

| Tagger behind the extractor | Precision | Recall | F1 | ms / message |
|---|---|---|---|---|
| HMM | 0.976 | 0.977 | 0.977 | 10 |
| BiLSTM (CPU production) | 0.980 | 0.980 | 0.980 | 8 |
| **BERT (GPU production)** | **0.987** | **0.988** | **0.987** | 17 |
| Joint slot head | 0.986 | 0.987 | 0.987 | 17 |

Text similarity (E4) and KB question answering (E5, P6). Weights are learned and every design choice was made on the 50 `fit` questions only; the numbers are on the 30 held-out questions (`reports/similarity_eval.json`, `reports/kb_qa_eval.json`):

| Measure | E4 Pearson r | E4 MAE (1–5) | E4 QWK | Retrieval MRR alone | P@1 | R@3 |
|---|---|---|---|---|---|---|
| char (edit distance + char 3-grams) | 0.257 | 0.812 | 0.078 | 0.274 | 0.13 | 0.27 |
| term (Jaccard, Dice, BoW cosine) | 0.248 | 0.835 | 0.032 | 0.633 | 0.50 | 0.73 |
| TF-IDF cosine | 0.170 | 0.861 | 0.039 | 0.609 | 0.47 | 0.77 |
| LSA (k = 150) | 0.157 | 0.840 | 0.118 | 0.325 | 0.13 | 0.43 |
| WordNet (Wu-Palmer) | 0.286 | 0.833 | 0.057 | 0.496 | 0.37 | 0.57 |
| word2vec (TF-IDF-weighted mean) | 0.487 | 0.778 | 0.333 | 0.542 | 0.40 | 0.63 |
| SBERT (MiniLM) | **0.555** | **0.738** | **0.446** | 0.762 | 0.63 | 0.87 |
| combined, config weights | 0.452 | 0.813 | 0.284 | – | – | – |
| combined, learned weights | 0.484 | 0.797 | 0.225 | 0.795 (no boosts) | 0.70 | 0.90 |

Learned weights: sbert 0.38, tfidf 0.17, w2v 0.15, lsa 0.11, wordnet 0.10, term 0.08, char 0.01.

| E5 (held-out, n = 30) | P@1 | R@3 | MRR | Sentence accuracy@1 | ROUGE-L | Answered |
|---|---|---|---|---|---|---|
| Full system (learned weights + focus-keyword boost) | 0.667 | 0.867 | **0.771** | 0.667 | 0.668 | 0.90 |
| Same, config weights | | | 0.758 | | | |
| All 80 questions (50 of them seen by the weight fit) | 0.700 | 0.887 | 0.800 | 0.600 | 0.639 | 0.95 |

**The E5 target (MRR ≥ 0.80) is not met by the CPU baseline: 0.771 on the held-out questions**, about two questions short (DECISIONS D-050). SBERT carries most of the ranking. The learned combination adds lexical evidence and gains about 0.03 MRR over SBERT alone, but the logistic regression learns from *random* negative passages (spec §7.7), an easier task than ranking the right passage against its close neighbours. The worst misses are questions whose honest answer is "we don't" ("Do you sell gaming consoles?", "Do you have a loyalty points program?"): they share almost nothing with the passage that answers them. P-G3 (fine-tuned MPNet bi-encoder, hybrid search and a cross-encoder re-ranker; target MRR ≥ 0.90) addresses exactly this. On E4, SBERT alone correlates better with the human relevance scores than any combination. The human scores are mostly 4–5 (25 of 30), so correlations on 30 pairs are noisy. A warm answer takes 65 ms on average (p95 96 ms); loading torch + SBERT takes ~5 s once.

**GPU KB retrieval (P-G3, E5).** Fine-tuned MPNet bi-encoder → hybrid with TF-IDF → cross-encoder re-ranker fused with the first-stage score → SQuAD 2.0 span reader. Every setting (checkpoints, hybrid weight, fusion alpha, reader threshold) was chosen on the hold-out of the KB *training* questions; the 30 held-out evaluation questions are the test set (`reports/kb_qa_eval_gpu.json`, `reports/retrieval_ablation.csv`):

| Test set (30 questions) | P@1 | R@3 | MRR |
|---|---|---|---|
| TF-IDF | 0.467 | 0.767 | 0.595 |
| MPNet zero-shot | 0.700 | 0.800 | 0.774 |
| MPNet fine-tuned | 0.733 | 0.867 | 0.814 |
| **Hybrid (w = 0.8)** | **0.767** | **0.900** | **0.839** |
| Hybrid + re-ranker (spec: re-ranker order) | 0.767 | 0.867 | 0.820 |
| Hybrid + re-ranker, fused (alpha 0.7) — the production pipeline | 0.733 | 0.900 | 0.828 |
| CPU system (P6) | 0.667 | 0.867 | 0.771 |

Answers on the test set: exact-sentence accuracy 0.767 (CPU 0.667), exact match 0.533, token-F1 0.714, ROUGE-L 0.704, 97% answered. On all 80 evaluation questions the pipeline reaches MRR 0.860 / R@3 0.938 (hybrid alone 0.878 / 0.938).

**The E5 GPU targets (MRR ≥ 0.90, R@3 ≥ 0.95) are not met: MRR 0.828, R@3 0.900 on the test set.** What helped most: repeating the 201 KB pairs ×10 in the bi-encoder training (they were 0.4% of the batches) and mined hard negatives. On the KB hold-out the re-ranker still helps a little (fused MRR 0.955 vs plain 0.947), but on the test questions — paraphrases that share few words with the KB — the hybrid alone ranks best: the re-ranker was fine-tuned on KB training questions in a different style. An earlier version tuned its settings on the 50 "fit" evaluation questions and scored 0.847 / 0.933; that broke the rule that evaluation data never tunes anything, so it was replaced (DECISIONS D-055..D-058).

## Evaluation

```
python scripts/evaluate_all.py                         # isolation check + E8 + reports/SUMMARY.md
python scripts/evaluate_all.py --rerun E3 E5 E6 E7 E9  # also recompute these from the saved models (or --rerun all)
python scripts/evaluate_all.py --only E8 --configs cpu
python scripts/evaluate_all.py --summary-only          # rebuild SUMMARY.md from the reports on disk
```

`evaluate_all.py` first checks that no evaluation data trains, tunes or selects a model (`chatbot/evaluation/isolation.py` → `reports/isolation.json`). It then runs E8, the end-to-end dialogues (`chatbot/evaluation/eval_dialogues.py` → `reports/e2e_eval.json`, GPU and CPU profiles), and writes [`reports/SUMMARY.md`](reports/SUMMARY.md): every E1–E10 table, CPU vs GPU side by side, each target with PASS / FAIL, the production configuration and the isolation checks. E1, E2, E4 and E10 are scored where the models are trained, so they are collected from the reports `train_all.py` wrote; re-scoring them means re-training.

## How the transformer encoder works

Course topic: Transformers. The `sbert_lr` and `distilbert` intent models, RoBERTa / DeBERTa and the joint intent + slot model of the GPU profile are BERT-style **encoders**. This is what happens inside one.

1. **Token IDs → embeddings.** A subword tokenizer (WordPiece for BERT/DistilBERT, byte-level BPE for RoBERTa) turns the message into token IDs. For example, "cancelling" becomes `cancel ##ling`, so typos and rare words still map to known pieces. An embedding table maps each ID to a vector of size `d_model`: 384 in all-MiniLM-L6-v2, 768 in DistilBERT and RoBERTa-base.
2. **Positional encoding.** Self-attention by itself ignores word order (the same problem as averaged word2vec, where "man bites dog" = "dog bites man"). So a position vector is added to each token vector. The original Transformer uses fixed sinusoids:

   PE(pos, 2i) = sin(pos / 10000^(2i/d_model)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

   Each dimension pair is a wave with its own wavelength, from 2π up to 10000·2π. A shift by k positions is then a linear function of PE(pos), so the model can learn relative offsets. BERT-family models, including the ones used here, *learn* their position vectors instead (one trainable vector per position, up to 512). The role is the same.
3. **Self-attention.** Each token vector *x* is projected into a query *Q = xW_Q*, a key *K = xW_K* and a value *V = xW_V*:

   Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V

   Row *i* of the softmax says how much token *i* attends to every other token, and the output is the matching weighted mix of value vectors. In "I did **not** get my refund", the vector for "refund" can take in "not" and "get". Dividing by √d_k keeps the dot products from growing with the dimension, which would saturate the softmax and kill its gradients.
4. **Multi-head attention.** *h* heads (12 in these models) each run attention in their own *d_model / h*-dimensional subspace. Their outputs are concatenated and projected back to *d_model*, so different heads can track different relations (negation, the object of a verb, an entity placeholder).
5. **The encoder layer.** Attention → residual connection + LayerNorm → a position-wise feed-forward network (two linear layers with a GELU, 4·d_model wide) → residual + LayerNorm. The layer is stacked N times: 6 in MiniLM and DistilBERT, 12 in RoBERTa-base. Unlike an RNN, every token is processed in parallel, which is what makes GPUs so effective here.
6. **Why an encoder suits classification and tagging.** Classification reads a whole, already-written message, so every token may attend to both its left and right context (bidirectional). A decoder (as in GPT or the generator of P-G4) masks future tokens because it produces text one token at a time. A classifier needs no masked decoder. The sentence is summarized as one vector, either the `[CLS]` token's output (DistilBERT, fine-tuned with a linear softmax head) or the mean of all token outputs (Sentence-BERT, whose frozen 384-d vectors feed the logistic regression in `sbert_lr`). That vector goes to a softmax over the 35 intents. Fine-tuning updates all encoder weights for the task. In P4 the fine-tuned DistilBERT (0.9732 test macro-F1, 0.9487 noisy) and the much cheaper frozen SBERT + LR (0.9731 / 0.9391) are the two strongest single models. For **slot tagging** (P-G2) the same encoder keeps one output vector per sub-word instead of pooling them: a linear softmax over the BIO tags runs on every token (token classification). WordPiece can split one word into several pieces (`ORD-100234` → `OR ##D - 100 ##23 ##4`), so only the first piece of each word carries the word's training label (`word_ids()` alignment) and gives its prediction.

## Responses, backend and the NLU facade (P7)

- **NLU** (`chatbot/nlu/pipeline.py`): `NLU.load()` loads the pre-processor, the production intent classifier, the entity extractor and the sentiment analyzer once; `parse(text, expected_slot, active_intent)` returns intent, confidence, top-3, out-of-scope flag, entities, invalid values and sentiment. A short message (≤ 6 tokens) with a valid value for the slot the bot asked for becomes the `inform` pseudo-intent, unless the classifier is confident of a *different* non-meta intent. About 65 ms per message on the CPU with the transformer models, ~30 ms with `--no-transformers` (TF-IDF classifier, BiLSTM tagger, lexicon sentiment).
- **Sentiment** (`chatbot/nlu/sentiment.py`): negative probability from DistilBERT SST-2 on the CPU profile, the 3-class Twitter RoBERTa on the GPU profile (P-G4; lexicon fallback), plus lexicon hits, ALL-CAPS ratio and exclamation marks → frustration in [0, 1]. Replies with fewer than 3 words ("ORD-100234", "yes") are never negative. The binary CPU model also rates plain requests as negative (frustration ≈ 0.6, below the escalation thresholds); the GPU model's "neutral" class fixes this.
- **Replies** (`chatbot/response/`): our own templates (2–3 variants for every question, validation error, confirmation and backend result; facts filled from `company_info.json`) and retrieval-based Bitext responses (the TRAIN response whose instruction is closest to the message, `{{Placeholders}}` filled from slots, company facts and fallbacks, trimmed to 6 sentences, personalised with the first name at most every 3 turns). **P7 acceptance:** no `{{` in 1,000 responses rendered for test instructions.
- **Mock backend** (`chatbot/backend/mock_api.py`): order status, cancel, address change, default address, invoices, refunds, password reset and newsletter on the seeded fixtures in `data/mock_backend/`, with an ownership check (another customer's order answers "not found"). Writes go to `*.runtime.json` copies; the fixtures never change.

**Why a mock backend?** NovaTech is a fictional company, so there is no real order system to call. The scripted evaluation dialogues (E8) need fixed, known orders, and tests must never cancel a real order or read real customer data. The dialogue manager only uses `call(action, **args)` and the result codes (`success`, `not_found`, `not_allowed`, `unknown_email`), so a client for a real API with the same interface could replace the mock without changing the bot.

## GPU generation, sentiment and handoff summaries (P-G4)

- **Sentiment on the GPU profile**: `cardiffnlp/twitter-roberta-base-sentiment-latest` (negative / neutral / positive, trained on tweets, so closer to chat than SST-2 movie reviews); `neg_prob` = P(negative). Without CUDA the CPU model is used.
- **Response generator** (`chatbot/response/generator.py`): FLAN-T5-base (encoder-decoder; the decoder's self-attention is masked so each token sees only earlier ones; trained with teacher forcing, decoded with beam search) fine-tuned on the 19,198 TRAIN pairs `intent: … | customer: … | known: slot=value` → Bitext response with its `{{Placeholders}}` kept, so the model writes `{{Order Number}}` and the engine fills it. T5's vocabulary has no `{` / `}` and treats a newline as a space, so `{{`, `}}` and `\n` are added as tokens (they fit in T5's 28 unused embedding rows: resizing the matrix would shrink it and tie FLAN-T5's separate output layer to its input embeddings). bf16 (never fp16 with T5), gradient checkpointing, batch 8 × 4, epoch chosen on validation ROUGE-L of 500 generated replies.
- **Guardrails** (`chatbot/response/guardrails.py`): the generated reply is used only for INFO intents and only if all checks pass, otherwise the retrieved reply is sent: (1) every `{{Placeholder}}` is known to the engine; (2) every number appears in the company file, the KB or the current slots, with its unit ("3 days" needs "3 days" in the facts, `24/7`, prices and percentages included); (3) fine-tuned bi-encoder cosine with the retrieved reply ≥ 0.5; (4) 1–8 sentences (a list counts as one) and no URL or e-mail outside `novatech.example`; (5) the intent classifier is not ≥ 0.80 sure that the reply belongs to another category than the active intent. Missing tools fail the check. Every rejection is logged with its reasons. Run on 300 correct human-written validation replies, the guardrails reject 1.7% (19.7% before the list rule, a URL bug fix and the confidence condition, all chosen on validation data).
- **Handoff summaries** (`chatbot/handoff/summarizer.py`): extractive (user sentences scored by mean TF-IDF weight of their lemmas + slot / entity bonus + frustration + first-request bonus; top 3 in order) on every profile; abstractive with DistilBART-CNN on the GPU profile (lazy-loaded, CPU fallback; input "Customer said: …" lines + the collected slots in words; the minimum length is capped at the input length so a one-line request is not padded with invented content). Tickets show both, because the abstractive one can still change details.

**E6 — response text** (1,000 test instructions, gold and replies filled with the same slot values; `reports/response_eval.json`):

| System | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| Retrieval | 0.258 | 0.554 | 0.280 | 0.396 |
| FLAN-T5 generator (no guardrails) | 0.292 | 0.568 | 0.333 | 0.435 |
| Guarded generator (retrieval when rejected) | 0.312 | 0.593 | 0.346 | **0.454** |
| Bot policy (guarded generator for INFO intents only) | 0.275 | 0.570 | 0.305 | 0.418 |

The generator beats retrieval, as the spec expected; with the true intent instead of the predicted one the numbers change by < 0.001 (intent accuracy 0.997). 6.5% of generated replies are rejected, almost all for broken or invented placeholders. Higher ROUGE means closer wording to Bitext, not more correct facts: the guardrails check numbers, links and placeholders, not names such as payment methods.

**E7 — handoff summaries** (20 reference summaries; `reports/summary_eval.json`):

| Summary | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Extractive (3 sentences) | 0.496 | 0.349 | **0.484** |
| DistilBART abstractive | 0.482 | 0.285 | 0.404 |
| DistilBART, spec's fixed minimum length 30 | 0.457 | 0.261 | 0.372 |

The references paraphrase the customer's own words, which favours the extractive summary.

## Dialogue manager, escalation and tickets (P8)

- **State** (`chatbot/dialogue/state.py`): phase (ONBOARDING → IDLE → COLLECTING → CONFIRMING / AWAITING_FEEDBACK → HANDOFF / CLOSED), customer, active intent and slots, attempts, a stack of interrupted intents, fallback count, frustration and intent histories, the transcript and an event log; saved atomically to `data/sessions/<id>.json` after every turn.
- **Policy** (`chatbot/dialogue/manager.py`): the spec's steps in order — global commands (`/restart`, `/quit`, `/agent`), live handoff, escalation check, onboarding (name, e-mail checked against the accounts, optional phone), confirmation, slot collection (any order; invalid answers re-asked, 3 failures escalate; a confident different intent is handled first and the old one resumed: "Now, back to changing your shipping address."), execution by intent type (INFO: KB answer, else the retrieved Bitext reply; ACTION: mock backend; TICKET: non-urgent ticket, technical issues get KB tips first; ESCALATE: details first, then a live agent), and ELIZA-style clarification for messages it cannot place (`chatbot/dialogue/eliza.py`: "You said your laptop is broken — is this about 1) a technical issue 2) an order 3) your account?").
- **Escalation** (`chatbot/handoff/escalation.py`): 1 explicit request, 2 always-escalate intents once their details are collected, 3 repeated fallback, 4 frustration (one turn ≥ 0.9 or two ≥ 0.75), 5 slot validation failed, 6 low-confidence sensitive intent (asks first), 7 backend refusal + "no" to the alternative; each with a priority.
- **Tickets** (`chatbot/handoff/tickets.py`): append-only `data/handoff/tickets.jsonl` and one message file per ticket, shared by the customer and agent processes (a half-written last line is skipped). Outside support hours tickets are queued instead of live. The agent sees a structured summary: customer, main issue, priority and reason, details, frustration trend, the DistilBART summary (GPU profile) and the key customer sentences.

The golden dialogues D1–D7 of the spec run as tests with a scripted NLU and, as slow tests, with the real NLU (DECISIONS D-066 lists the two classifier errors that still change D4 and D6 on the GPU profile).

## GPU inference at chat time (P-G5)

- **Everything on the GPU.** On the GPU profile every model (RoBERTa / BERT / BiGRU intent ensemble, BERT slot tagger, RoBERTa sentiment, MPNet bi-encoder, MiniLM cross-encoder, RoBERTa SQuAD2 reader, FLAN-T5 generator, DistilBART summarizer) is loaded once on CUDA and runs under `torch.inference_mode()` with bf16 autocast (the generator in bf16, DistilBART in fp16). Encoder weights stay fp32: the thresholds were tuned on those outputs and the VRAM budget is met anyway (DECISIONS D-069).
- **Warm-up.** `chat.py` runs a few throw-away turns behind "Loading models..." (`NLU.warm_up`, `DialogueManager.warm_up`: a greeting, a slot answer, one KB question), so the first real message is as fast as the others. The generator and DistilBART load on first use.
- **CPU fallback.** If CUDA fails in the middle of a chat (out of memory, a lost device), the bot switches CUDA off, moves every loaded model to the CPU and retries the step once, so the conversation goes on, slower. A CUDA failure while loading loads the models on the CPU.

**E9 — latency per turn** (the 40 E8 dialogues, load time excluded; `reports/latency_eval.json`, `python scripts/train_all.py --only latency_eval`):

| Configuration | Mean | p95 | Peak VRAM | Target |
|---|---|---|---|---|
| GPU, generator off | 78 ms | 328 ms | 3.74 GB | < 250 ms ✔ |
| GPU, generator on | 76 ms | 336 ms | 4.31 GB | < 900 ms ✔ |
| GPU, only the turns the generator answers (34 TEST requests) | 2,483 ms | 3,714 ms | | < 900 ms ✘ |
| CPU profile on the CPU | 28 ms | 54 ms | – | < 500 ms ✔ |

A standard GPU turn takes 54 ms (46 ms of NLU); a handoff turn 340–360 ms (the DistilBART summary). In these dialogues the KB answers every information question, so the generator never runs; when it does, a reply of ~110 tokens takes 2–4 s. Each decoding step is bound by Python and kernel-launch overhead (5 ms of GPU work out of 15–18 ms per token), `torch.compile` would remove it but needs Triton, which is not installed here, and hand-built CUDA graphs would be a larger change (D-069). Peak VRAM with every model resident and the generator running stays under the 5 GB target.

## Running the bot

Run both from the project root **with the virtual environment active** (`.venv\Scripts\activate`; a plain `python` outside it has none of the packages and `chat.py` says so). Two terminals share the ticket folder `data/handoff/`: the customer talks to Nova in the first, and a customer care executive picks up handed-off conversations in the second.

```powershell
python scripts/chat.py                  # terminal 1: the customer
python scripts/agent.py --name Omar     # terminal 2: the customer care executive
```

**`scripts/chat.py`** (customer; logic in `chatbot/cli/customer.py`) prints a banner, loads the models behind a "Loading models..." spinner (about 6 s with `--no-transformers`, 15–20 s on the GPU profile; the KB index is loaded at start too) and greets you. Inside the chat: `/agent` (talk to a person), `/restart`, `/quit`.

| Flag | Effect |
|---|---|
| `--debug` | After each message: intent and confidence (and the classifier's intent when the `inform` rule overrode it), top 3, entities (and invalid ones), sentiment parts, NLU and turn latency, the dialogue phase; DEBUG logs; at start the loaded components, the device of every model (`cuda` / `cpu`) and the VRAM in use after the warm-up turns. |
| `--session <id>` | Resume `data/sessions/<id>.json` (the last lines are shown; a live handoff continues where it stopped), or start a new session with that id. |
| `--no-transformers` | CPU profile without Transformer NLU models (TF-IDF SVM intent, BiLSTM slots, lexicon sentiment). The rest of the bot follows the CPU profile: no generator, CPU KB QA, extractive summaries only. |
| `--profile gpu\|cpu` | Override `hardware.profile`. |
| `--ignore-hours` | Treat the support team as available, so a handoff is live outside Sunday–Thursday 9:00–17:00 Cairo time (sets `handoff.ignore_support_hours`). Without it, an off-hours handoff creates a queued ticket and the chat stays with the bot; the CLI says so at start. |
| `--handoff-dir`, `--sessions-dir` | Other ticket / session folders (give the agent console the same `--handoff-dir`). |

In a live handoff a background thread polls the ticket's message file every `handoff.poll_interval_sec` and prints `[Agent Omar]: ...`; whatever the customer types goes to the agent, and the bot stays silent apart from a one-time "An agent will be with you shortly" if nobody joins within `dialogue.agent_wait_notice_sec`. When the agent closes the ticket, the chat prints the closing note and "Nova is back. Anything else I can help you with?". Ctrl+C saves the session (and tells the agent the customer disconnected); resume it with `--session <id>`.

**`scripts/agent.py --name Omar`** (agent; logic in `chatbot/cli/agent.py`):

| Command | Effect |
|---|---|
| `list` / `list all` | Tickets that are not closed (or all), by priority (high > medium > low), then oldest first, numbered. |
| `open <ticket>` | By id (`T-20261220-0001`), its last 4 digits (`0001`) or its row number (`1`). Assigns an open ticket to you (the customer sees "Omar joined the conversation."), prints the ticket summary and the last 20 lines of the conversation, then streams the customer's new messages. |
| `reply <text>` | Send a message; while a ticket is open, any line that is not a command is sent as well. |
| `close <note>` | Close the ticket; the note is shown to the customer and Nova takes over again. |
| `back` | Leave the ticket (it stays assigned to you). |
| `help`, `quit` | Command list; sign out. |

While no ticket is open, the console announces new live tickets (`* New ticket T-... | HIGH | payment_issue | Sara Ali`). Queued tickets (off hours, or the non-urgent tickets of TICKET intents) have no live chat: they can be read and closed, not answered.

### Desktop chat window

```powershell
python scripts/gui.py --analysis --ignore-hours   # the customer, in a window
python scripts/agent.py --name Omar               # the agent, in a terminal (as above)
```

**`scripts/gui.py`** (logic in `chatbot/cli/gui.py`) is a tkinter window (standard library, no new dependency) for the customer side. It drives the same `CustomerChat` as `chat.py`, so every turn goes through the same NLU, dialogue manager and handoff channel. The window shows:

- message bubbles: the customer on the right, Nova on the left, the human agent in orange with their name, system notes centred, and the `Source:` of a KB answer as a caption under it;
- the buttons **Talk to a person** (sends `/agent`) and **New chat**;
- a status bar with the phase, the ticket number and the last reply time;
- with `--analysis`, or the *Show NLU analysis* box, a panel with the `--debug` view of the last message: intent and confidence, top 3, entities, sentiment parts and latency.

Models load, and every turn runs, in background threads, so the window never freezes. They hand their lines to the Tk thread through a queue. Closing the window saves the session, and during a live handoff it tells the agent the customer disconnected, like Ctrl+C. The flags are those of `chat.py`, with `--analysis` in place of `--debug`.

`tests/test_gui.py` has 24 fast tests of the window (scripted NLU, no models), plus 14 **system test cases** marked slow. Those run the real models through the window: onboarding with an invalid e-mail, tracking, a misspelled request, a KB answer, a cancellation, an intent switch, out-of-scope input, the payment handoff, the *Talk to a person* button, a technical ticket, another customer's order and goodbye. 12 pass. TC13 (a heavily misspelled "wher is my oder?") and TC14 (an out-of-scope question naming Cairo, answered with the store-locations passage) are known limitations, kept as `xfail`.

### Manual two-terminal checklist (P9 acceptance)

Use `--ignore-hours` outside support hours. Each step lists what you should see.

**D1: order tracking, bot only (terminal 1)**

1. `python scripts/chat.py --debug`: banner, "Loading models... done", then "May I have your name?" (or "Before we start, may I have your name?").
2. `hey, I'm Sara Ali` → asks for the e-mail, calling you Sara.
3. `sara.ali@gmail` → says the address looks incomplete and asks again.
4. `sara.ali@gmail.com` → finds the account ("welcome back, Sara") and asks for an optional phone.
5. `01012345678` → "How can I help you today?"
6. `where is my package` → asks for the order number ("type skip if you don't have it").
7. `100023` → ORD-100023 (NovaBuds 2) is shipped, expected 18 Dec 2026; "anything else?".
8. `no thanks bye` → "You're welcome, Sara. Have a great day!" and the chat ends ("session ... saved").

**D4: payment problem, live handoff (both terminals)**

1. Terminal 2: `python scripts/agent.py --name Omar` → "signed in as Omar", and the ticket list.
2. Terminal 1: `python scripts/chat.py --ignore-hours`, then `Sara Ali`, `sara.ali@gmail.com`, `skip`.
3. Terminal 1: `There is a problem with my payment, I was charged twice!!!` → asks for the order number. *(The golden transcript's opening, "I was charged TWICE for my order this is ridiculous!!!", is not recognised as a payment issue by the trained classifiers. With `--no-transformers` its frustration score hands off at once, before the order details are collected; on the GPU profile the bot asks "do you want to request a refund?". DECISIONS D-066 / D-067.)*
4. Terminal 1: `ORD-100045` → asks how you paid. `visa card` → "connecting you with a customer care executive ... Your ticket number is T-...-.... Estimated wait: ~2 minutes."
5. Terminal 2 (within ~1 s): `* New ticket T-... | MEDIUM | payment_issue | Sara Ali` (HIGH when the frustration score is ≥ 0.6, escalation rule 2: about 0.50 with `--no-transformers`, 0.73 on the GPU profile for this message). `list` shows it.
6. Terminal 2: `open 1` → the summary (customer, `Main issue: payment_issue`, `Priority: MEDIUM | Reason: always_escalate_intent` (or HIGH, see step 5), `order_number=ORD-100045; payment_method=credit card`, sentiment, key customer sentences, plus the DistilBART "Auto summary" on the GPU profile) and the conversation so far. Terminal 1 shows `[NovaTech] Omar joined the conversation.`
7. Terminal 2: `Hi Sara, I can see the double charge on ORD-100045.` → terminal 1 shows `[Agent Omar]: Hi Sara, ...`.
8. Terminal 1: `great, how long will it take?` → terminal 2 shows `[Sara]: great, how long will it take?`; Nova says nothing.
9. Terminal 2: `close Duplicate charge reversed, 3-5 business days.` → terminal 1 shows `[NovaTech] Ticket closed: Duplicate charge reversed, ...` then "Nova is back. Anything else I can help you with?".
10. Terminal 1: `/quit` → goodbye. Terminal 2: `quit` → "Signed out."

Also worth checking: wait 60 s after step 4 without opening the ticket ("An agent will be with you shortly" appears once); press Ctrl+C in terminal 1 during the handoff (terminal 2 shows "The customer disconnected"), then run `python scripts/chat.py --ignore-hours --session <id>` to continue.

The same D4 flow runs automatically as two real processes on both profiles: `pytest tests/test_cli.py -m slow` (`test_two_processes_d4_live_handoff`).

## Demo script (D1, D3, D4)

Three of the spec's golden conversations (§10), typed on the GPU profile. Nova's replies below were recorded on 2026-12-20 (template variants and the greeting by first name can differ from run to run). Use `--ignore-hours` outside Sunday–Thursday 9:00–17:00 Cairo time, so that D4 gets a live agent.

**D1 — order tracking, resolved by the bot** (terminal 1: `python scripts/chat.py`)

| Customer types | Nova |
|---|---|
| *(start)* | Hi, I'm Nova, NovaTech's virtual assistant. May I have your name? |
| `hey, I'm Sara Ali` | Nice to meet you, Sara! What's your email address? |
| `sara.ali@gmail` | Sara, hmm, that email address seems incomplete. Could you type it again (name@example.com)? |
| `sara.ali@gmail.com` | I found your account - welcome back, Sara! / Thanks! And a phone number in case we need to call you? (type "skip" to skip) |
| `01012345678` | Great, you're all set. How can I help you today? |
| `where is my package` | Sara, happy to help with that. / Could you share your order number? It looks like ORD-123456 … (type "skip" if you don't have it) |
| `100023` | Here's the latest on order ORD-100023 (NovaBuds 2): it's shipped, and the expected delivery date is 18 Dec 2026. / Is there anything else I can help you with? |
| `no thanks bye` | You're welcome, Sara. Have a great day! *(the chat ends and the session is saved)* |

Shown: name and e-mail extraction, e-mail validation and re-ask, the account lookup, the `track_order` intent, the bare 6-digit order number accepted because the bot asked for it, the mock-backend lookup.

**D3 — policy question answered from the knowledge base** (terminal 1: `python scripts/chat.py`)

| Customer types | Nova |
|---|---|
| `I'm Omar Khaled` | Nice to meet you, Omar! What's your email address? |
| `omar.khaled@outlook.com` | Welcome back, Omar - I can see your account. / Thanks! And a phone number …? |
| `skip` | Omar, great, you're all set. How can I help you today? |
| `how long do I have to send back a laptop I don't like?` | You can return most products within 14 days of delivery as long as they are in their original condition and packaging. Source: Return Policy / Is there anything else I can help you with? |
| `thanks, bye` | You're welcome, Omar. Have a great day! |

Shown: KB question answering. The question shares almost no words with the policy ("send back" vs "return", "laptop" vs "products"), so the answer comes from the hybrid MPNet retrieval + re-ranker + answer extraction, with its source document.

**D4 — payment problem, live handoff to a human** (two terminals; start terminal 2 first)

| Step | Terminal 1 — customer: `python scripts/chat.py --ignore-hours` | Terminal 2 — agent: `python scripts/agent.py --name Omar` |
|---|---|---|
| 1 | | NovaTech agent console - signed in as Omar. … No open tickets. |
| 2 | `Sara Ali`, `sara.ali@gmail.com`, `skip` → "How can I help you today?" | |
| 3 | `There is a problem with my payment, I was charged twice!!!` → I'm sorry about the trouble. / Could you share your order number? | |
| 4 | `ORD-100045` → How did you pay for it? | |
| 5 | `visa card` → Thank you. / I'm connecting you with a customer care executive now. I've shared the details of our conversation, so you won't need to repeat yourself. / Your ticket number is T-20261220-0001. Estimated wait: ~2 minutes. | `* New ticket T-20261220-0001 \| HIGH \| payment_issue \| Sara Ali` |
| 6 | | `list` → `1  T-20261220-0001  HIGH  open  payment_issue  Sara Ali / always_escalate_intent` |
| 7 | `[NovaTech] Omar joined the conversation.` | `open 1` → the ticket summary (below) and the conversation so far |
| 8 | `[Agent Omar]: Hi Sara, I can see the double charge on ORD-100045.` | `Hi Sara, I can see the double charge on ORD-100045.` |
| 9 | `great, how long will it take?` (Nova stays silent) | `[Sara]: great, how long will it take?` |
| 10 | `[NovaTech] Ticket closed: Duplicate charge reversed, 3-5 business days.` / Sara, Nova is back. Anything else I can help you with? | `close Duplicate charge reversed, 3-5 business days.` |
| 11 | `/quit` → You're welcome, Sara. Have a great day! | `quit` → Signed out. |

The summary the agent sees at step 7:

```text
=== T-20261220-0001 | HIGH | assigned | opened 3s ago ===
Customer: Sara Ali <sara.ali@gmail.com> | verified
Main issue: payment_issue (conf 0.96) | Priority: HIGH | Reason: always_escalate_intent
Details: issue_description='There is a problem with my payment, I was charged twice!!!'; order_number=ORD-100045; payment_method=credit card
Sentiment: frustration steady at 0.00 (peak 0.73)
Auto summary: Issue description: There is a problem with my payment, I was charged twice!!! Order number: ORD-100045. ...
Key customer sentences: There is a problem with my payment, I was charged twice!!!
```

Shown: an always-escalate intent whose details are collected first ("visa card" normalised to `credit card`), the priority raised to HIGH by the frustration peak (0.73 ≥ 0.6), the ticket with both summaries, live messages in both directions through `data/handoff/`, and the hand-back to Nova when the agent closes the ticket. The golden transcript opens with "I was charged TWICE for my order this is ridiculous!!!", which the trained classifiers do not read as a payment issue (see [Limitations](#limitations)), so the demo uses a plainer complaint.

## Results

All numbers come from [`reports/SUMMARY.md`](reports/SUMMARY.md), which `scripts/evaluate_all.py` generates from the files in `reports/` (every E1–E10 table, CPU vs GPU side by side). TEST splits and `data/eval/` were never used to train, tune or select anything; `evaluate_all.py` checks this before it reports (`chatbot/evaluation/isolation.py`, last table of SUMMARY.md). The per-phase sections above explain each result.

**16 of 22 targets met.**

| Eval | What | Target | CPU profile | GPU profile |
|---|---|---|---|---|
| E1 | POS tagging accuracy (no target; best tagger) | – | HMM 0.9474 | – |
| E2 | Intent macro-F1, clean test | ≥ 0.95 / ≥ 0.985 | **0.9866 ✔** | **0.9908 ✔** |
| E2 | Intent macro-F1, noisy test | ≥ 0.85 / ≥ 0.93 | **0.9670 ✔** | **0.9681 ✔** |
| E2 | Out-of-scope recall | ≥ 0.80 / ≥ 0.90 | **0.90 ✔** | **0.90 ✔** |
| E2 | Calibration (ECE) | – / ≤ 0.03 | – | **0.0095 ✔** |
| E3 | Slot entity-F1 (BiLSTM / BERT; joint head 0.9993) | ≥ 0.90 / ≥ 0.95 | **0.9963 ✔** | **1.0000 ✔** |
| E4 | Similarity vs human grades, best measure (no target) | – | SBERT Pearson 0.555, QWK 0.446 | – |
| E5 | KB QA MRR, 30 held-out questions | ≥ 0.80 / ≥ 0.90 | 0.771 ✘ | 0.828 ✘ |
| E5 | KB QA Recall@3 | – / ≥ 0.95 | 0.867 | 0.900 ✘ |
| E6 | Response ROUGE-L: generator > retrieval | generator wins | retrieval 0.396 | **generator 0.435 ✔** (guarded 0.454) |
| E7 | Handoff summary ROUGE-L (no target) | – | extractive 0.484 | abstractive 0.404 |
| E8 | Task success, 40 scripted dialogues | ≥ 0.85 | 0.700 ✘ | 0.750 ✘ |
| E8 | Escalation precision / recall | – | 1.00 / 0.70 | 1.00 / 0.75 |
| E9 | Mean latency per turn | < 500 ms / < 250 ms | **28 ms ✔** | **78 ms ✔** (76 ms with the generator on ✔) |
| E9 | Turns the generator answers | < 900 ms | – | 2,483 ms ✘ |
| E9 | Peak inference VRAM | < 5 GB | – | **4.31 GB ✔** |
| E10 | GPU training (no target) | – | – | 7 GPU models, 28 runs, peak 6.08 GB (bi-encoder); `reports/gpu_training.csv` |

What the numbers say:
- **Understanding a single message is solved on this data.** Intent and slot targets are all met on both profiles, with OOS precision 1.00. The slot test sentences are synthetic template fillings, so near-perfect slot scores overstate real-world accuracy.
- **The GPU profile is better wherever there is headroom:** KB QA MRR 0.771 → 0.828, answer-sentence accuracy 0.667 → 0.767, E8 success 0.700 → 0.750, response ROUGE-L 0.396 → 0.454 (guarded generator).
- **End-to-end success is the weakest number.** The pieces score ≥ 0.98, but a conversation fails if any turn goes wrong. 10 of the 40 dialogues fail on the GPU profile, almost all on the customer's opening request (an emotional or indirect complaint classified as another intent). When Nova does hand off, it is always right (precision 1.00), but it misses a quarter of the conversations that need a human.

## Limitations

- **Targets missed** (reported, not tuned away; DECISIONS D-050, D-057, D-069, D-070):
  - *E8 task success* 0.75 GPU / 0.70 CPU (< 0.85). The remaining failures are classifier and policy errors on the opening request: "I was charged TWICE for my order this is ridiculous!!!" (D4) is read as `get_refund` or `switch_account`, a frustrated repeat contact (E39) stays just below the one-turn frustration threshold, and the vague opening of the repeated-fallback dialogue D6 is classified as `technical_issue` (0.73), so the fallback limit is never reached. Fixing them by tuning on the evaluation dialogues would break the isolation rule; the honest fix is more training data for complaints and indirect requests.
  - *E5 KB QA* MRR 0.828 / R@3 0.900 on the GPU profile (targets 0.90 / 0.95) and 0.771 on the CPU (0.80). The misses are mostly "do you sell X?" questions whose answer is "we don't": the answering passage shares almost no words with them. 30 test questions make each one worth about 0.03 MRR.
  - *E9 generator turns* take 2.5 s on average (target 0.9 s). FLAN-T5 decoding is bound by Python and kernel-launch overhead; `torch.compile` needs Triton, which is not installed. In practice the generator rarely runs (only INFO questions the KB cannot answer), and every other turn is well under target.
- **GUI system cases TC13 and TC14 are `xfail`**: a short request with two misspelled key words is not corrected (Nova asks a clarifying question), and an out-of-scope question that names a city the KB mentions gets the store-locations passage from the unsure-question KB lookup.
- **Golden dialogues D4 and D6 are `xfail`** with the real GPU NLU (and D4 also with `--no-transformers`), for the classifier errors above. The live D4 demo uses a plainer opening message.
- **English only.** Arabic support (extension X3, CAMeL Tools) is not implemented; nor are X4 (Doc2Vec) and X5 (a Gradio web UI; the desktop window `scripts/gui.py` covers the graphical customer side).
- **DeBERTa-v3** (`--max-quality`) is implemented and unit-tested, but was not trained; the RoBERTa-based ensemble already meets every E2 target.
- **Synthetic data.** The 6 META and 2 TECH_SUPPORT intents, the slot fillings, the KB and all evaluation dialogues were written for this project (seed 42). Scores on them overstate accuracy on real customer messages, and the synthetic TECH data has a known template bias (D-026).
- **Mock world.** NovaTech, its policies, orders and customers are fictional; the backend is a JSON mock (`chatbot/backend/mock_api.py`). A real API client with the same `call(action, **args)` interface would replace it.
- **Sentiment.** The binary SST-2 model on the CPU profile rates plain requests as fairly negative (frustration ≈ 0.6, below the thresholds); the GPU model's neutral class fixes this.
- **Support hours.** Without the `tzdata` package Egypt's summer time can be one hour off (D-008); it is installed here through pandas.
- **Single machine.** Customer and agent processes share files in `data/handoff/`; there is no network service or authentication, and a second agent opening an assigned ticket simply takes it over.
- **Interactive check.** The two-terminal checklist below was run by a driver typing into both real terminals (19/19 steps, both profiles); a fully manual run, by a person, of the spinner animation and the prompt re-print after an incoming message is still open in CHECKLIST.md.
