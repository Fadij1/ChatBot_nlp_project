# Nova — Customer-Support Chatbot with Human Handoff

NLP course project 1 (Chatbot). **Nova** is a task-oriented support bot for the fictional tech retailer **NovaTech**. It greets the customer and collects their details. It then classifies the request (35 intents), extracts slots (order number, email, device, …), and asks for anything still missing. Policy questions are answered from a knowledge base and simple actions run against a mock backend. When a human is needed, Nova hands the conversation to a customer-care executive along with a ticket and an automatic summary.

The full specification is in [chatbot_project_spec.txt](chatbot_project_spec.txt) and the progress tracker is [CHECKLIST.md](CHECKLIST.md). Every design decision or deviation goes in [docs/DECISIONS.md](docs/DECISIONS.md).

> **Status:** P0 (scaffold) done. Later sections are filled in as each phase lands.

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

`check_gpu.py` on the development laptop (2026-12-14):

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

Later phases add: `scripts/download_resources.py`, `scripts/prepare_data.py`, `scripts/train_all.py`, `scripts/evaluate_all.py`.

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
scripts/       CLIs: data prep, training, evaluation, chat, agent console
tests/         pytest suite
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
| `paths.*` | Folder of each artefact type, relative to the project root (`data`, `models`, `reports`, `raw`, `synthetic`, `processed`, `kb`, `eval`, `mock_backend`, `sessions`, `handoff`, `config_dir`, `docs`, `logs`). Read with `chatbot.config.get_path(key)`. |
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
| `intent.rnn` | BiGRU hyper-parameters (CPU profile): sizes, dropout, lr, batch, epochs, patience, clipping, `max_len`, `init_from_word2vec`, `min_freq` (vocabulary), `pooling` (`last_max` = final states + max-pool; `last`), `weight_decay` (0 = Adam), `amp` (bf16 autocast on CUDA). |
| `intent.simple_rnn` | Overrides of `intent.rnn` for the plain-RNN comparison model (unidirectional `nn.RNN`, last state). |
| `intent.w2v` | `vectors`: which saved word2vec model `w2v_lr` averages (`sg`, `cbow`). |
| `intent.sbert_lr` | `C_grid` of the LR on SBERT embeddings (unit-length vectors need larger C). |
| `intent.ensemble` | Ensemble tuning: `tune_weights` + `weight_step` (simplex grid on val), `similarity` (`sbert`, TF-IDF fallback) for the OOS test, `confidence_grid` / `similarity_grid` (`[start, stop, step]`), `max_gap_to_best_member` (0.005 = the spec's 0.5 F1 points). |
| `intent.distilbert` | Optional DistilBERT fine-tune (CPU profile only, off by default). |
| `intent.gpu_production_model` / `gpu_ensemble_members` | GPU-profile ensemble and its member weights. |
| `intent.oos_confidence_threshold` / `oos_similarity_threshold` | Defaults of the out-of-scope rule (below both -> OOS); the tuned values are in `reports/thresholds.json` and `models/intent/ensemble/`. |
| `intent.switch_intent_confidence` | Confidence needed to switch intent while collecting slots. |
| `slots.production_tagger` | `bilstm` or `hmm` (GPU profile: `transformer` / `joint`). |
| `slots.rnn` | BiLSTM slot-tagger hyper-parameters. |
| `slots.max_attempts_per_slot` | Invalid answers allowed before escalating. |
| `similarity.weights` | Weights of the 7 similarity measures. `learn_weights` refits them on held-out questions. |
| `similarity.lsa_components` | SVD dimensions for LSA. |
| `kb_qa.*` | Passages/sentences retrieved, minimum answer score, maximum answer length. |
| `sentiment.hf_model` / `use_transformer` | CPU sentiment model; the lexicon fallback is used when it is disabled or missing. |
| `sentiment.frustration_weights` | Mix of negative probability, lexicon, CAPS and `!` in the frustration score. |
| `escalation.always_escalate_intents` | Intents handed to a human once their details are collected. |
| `escalation.max_consecutive_fallbacks` | Misunderstood turns in a row before handoff. |
| `escalation.frustration_single_turn` / `frustration_two_turns` | Frustration thresholds (one turn / two turns in a row). |
| `escalation.low_confidence_sensitive` / `sensitive_intents` | Below this confidence, sensitive intents get a clarifying question first. |
| `response.max_sentences` | Trim retrieved responses to this many sentences. |
| `response.randomize_templates` | Pick template variants with the seeded RNG. |
| `handoff.summary_sentences` | Sentences in the extractive ticket summary. |
| `handoff.poll_interval_sec` | How often the CLIs poll the message channel. |
| `gpu.seeds` | Seeds for multi-seed GPU runs (mean ± std reported). |
| `gpu.word2vec_vector_size` | 300-d word2vec for the GPU RNNs. |
| `gpu.bigru` / `gpu.bilstm_slots` | Larger RNN settings for the GPU profile. |
| `gpu.intent_roberta` / `gpu.intent_deberta` | Transformer intent classifiers (LR grid, epochs, warmup, label smoothing, augmentation). |
| `gpu.slots_bert` / `gpu.joint` | BERT slot tagger and the joint intent+slot model. |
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
```

| Step | Output |
|---|---|
| `pos` | Default, Regexp, Unigram, Bigram, Trigram (backoff chain), Brill and the from-scratch HMM, trained on treebank + Brown news (universal tagset, 90/10 split) → `reports/pos.json`, `models/pos_backoff.pkl`, `models/pos_hmm.pkl` |
| `spell` | Spelling-corrector vocabulary → `models/spell_vocab.json` |
| `preprocess` | `Preprocessor` output for the intent splits and the noisy test set → `data/processed/pre_{train,val,test,noisy}.pkl` |
| `w2v` | Word2vec skip-gram and CBOW trained on the GPU with PyTorch (100-d; plus 300-d skip-gram on the GPU profile; gensim on the CPU without CUDA) on train utterances + their Bitext responses + KB + Brown, a co-occurrence → PPMI → SVD baseline, the NLTK pretrained sample and a sentence-vector demo → `models/w2v_{sg,cbow}.model`, `reports/w2v.json` |
| `intent` | Intent models `nb`, `tfidf_lr`, `tfidf_svm` (TF-IDF word 1–2 + char 2–5 grams), `w2v_lr`, `simple_rnn`, `bigru` (PyTorch on the GPU) and `sbert_lr` (SBERT on the GPU), C / alpha tuned on val → `models/intent/<name>/`, `reports/intent_models.csv` (clean + noisy test) |
| `ensemble` | Soft-voting ensemble (`tfidf_svm` + `bigru` + `sbert_lr`): weights and out-of-scope thresholds tuned on val → `models/intent/ensemble/`, `reports/thresholds.json`, `reports/intent_eval.json` (per-intent report, 20 most confused pairs, E2 targets), `reports/intent_confusion.csv` |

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
| `nb` (counts + MultinomialNB) | 0.9464 | 0.9485 | 0.9230 | 0.45 | 4.3 s | 0.006 | CPU |
| `tfidf_lr` | 0.9583 | 0.9579 | 0.9496 | 0.75 | 13.4 s | 0.037 | CPU |
| `tfidf_svm` (calibrated) | 0.9596 | 0.9503 | 0.9433 | 0.45 | 16.9 s | 0.044 | CPU |
| `w2v_lr` (TF-IDF-weighted skip-gram) | 0.9546 | 0.9478 | 0.9084 | 0.50 | 6.9 s | 0.021 | CPU |
| `simple_rnn` (unidirectional, last state) | 0.9674 | 0.9484 | 0.9269 | 0.30 | 16.2 s | 0.030 | RTX 4060 |
| `bigru` | 0.9576 | 0.9559 | 0.9360 | 0.55 | 29.2 s | 0.021 | RTX 4060 |
| `sbert_lr` | 0.9692 | **0.9731** | 0.9391 | 0.80 | 7.3 s | 0.156 | RTX 4060 |
| **`ensemble`** (production) | **0.9770** | 0.9715 | **0.9620** | **0.80** | +4.7 s tuning | 0.308 | CPU + GPU |

The ensemble uses weights tfidf_svm 0.4 / bigru 0.3 / sbert_lr 0.3. A message is out of scope when the top probability is < 0.50 and its SBERT similarity to every in-scope training utterance is < 0.40, or when the predicted label is `out_of_scope`. All three CPU-profile E2 targets are met: macro-F1 0.9715 ≥ 0.95 (clean), 0.9620 ≥ 0.85 (noisy) and OOS recall 0.80 ≥ 0.80. The OOS recall rests on only 20 test examples, and the 4 misses come from two unseen phrasings ("fix a leaking tap", "sing me a song"). OOS precision is 1.00. The most frequent errors are deny → affirm and greeting → goodbye (7 each). The plain RNN scores the best val F1 of the non-SBERT models, but it generalizes worse to test and noisy text than the BiGRU.

## Running the bot

*(P9: `scripts/chat.py` and `scripts/agent.py` — two-terminal demo.)*

## Results

*(P10: tables from `reports/SUMMARY.md`.)*
