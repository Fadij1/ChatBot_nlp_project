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
| `intent.rnn` | BiGRU hyper-parameters (CPU profile): sizes, dropout, lr, batch, epochs, patience, clipping, `max_len`, `init_from_word2vec`, `min_freq` (vocabulary), `pooling` (`last_max` = final states + max-pool; `last`), `weight_decay` (0 = Adam), `amp` (bf16 autocast on CUDA), `class_weights` (`sqrt_inv`, `balanced` or `none`), `predict_batch_size`. |
| `intent.simple_rnn` | Overrides of `intent.rnn` for the plain-RNN comparison model (unidirectional `nn.RNN`, last state). |
| `intent.w2v` | `vectors`: which saved word2vec model `w2v_lr` averages (`sg`, `cbow`). |
| `intent.sbert_lr` | `C_grid` of the LR on SBERT embeddings (unit-length vectors need larger C). |
| `intent.ensemble` | Ensemble tuning: `tune_weights` + `weight_step` (simplex grid on val), `similarity` (`sbert`, TF-IDF fallback) for the OOS test, `confidence_grid` / `similarity_grid` (`[start, stop, step]`), `max_gap_to_best_member` (0.005 = the spec's 0.5 F1 points). |
| `intent.distilbert` | Optional DistilBERT fine-tune (CPU profile only, off by default): `model`, epochs, lr, batch, `max_len`, `train_subset`, `predict_batch_size`. When enabled, it is skipped without CUDA unless `train_all.py --force-distilbert` is given. The flag also trains it when disabled. |
| `intent.gpu_production_model` / `gpu_ensemble_members` | GPU-profile production model (`ensemble_gpu`, or a single GPU model) and the ensemble's members with their start weights (`roberta` stands for the better of RoBERTa / DeBERTa). Used when the profile is gpu and CUDA is present; otherwise the CPU model is loaded. |
| `intent.oos_confidence_threshold` / `oos_similarity_threshold` | Defaults of the out-of-scope rule (below both -> OOS); the tuned values are in `reports/thresholds.json` and `models/intent/ensemble/`. |
| `intent.switch_intent_confidence` | Confidence needed to switch intent while collecting slots. |
| `slots.production_tagger` | `bilstm` or `hmm` (GPU profile: `transformer` / `joint`). |
| `slots.train_models` / `gpu_train_models` | Taggers the `slots` step trains (`hmm`, `bilstm`; `bilstm_gpu` only on the GPU profile). |
| `slots.hmm` | HMM slot tagger: add-k `smoothing_k`, `min_count` (rarer tokens become `<UNK>` shape classes). |
| `slots.rnn` | BiLSTM slot tagger: `embedding_dim` (skip-gram init when `init_from_word2vec`, `w2v_vectors`), `shape_dim` (orthographic-shape embedding), `hidden_dim`, `num_layers`, dropout, lr, batch, epochs, patience (early stopping on val entity-F1), clipping, `weight_decay`, `min_freq`, `predict_batch_size`. |
| `slots.extractor.max_confidence` | Confidence ceilings of the learned sources (tagger 0.90, NER 0.85, name heuristics 0.90), so the regex (0.99) and the expected-slot extractor (0.95) always rank first. |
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
| `gpu.bigru` | GPU BiGRU (`bigru_gpu`): overrides of `intent.rnn` (300-d, 2 × 256, batch 128, 25 epochs), `w2v_vectors` (`sg_gpu` = the 300-d skip-gram), `calibrate` (temperature on val). |
| `gpu.intent_roberta` / `gpu.intent_deberta` | Transformer intent classifiers: `lr_grid` (LR search on the first seed), epochs, patience, warmup, weight decay, label smoothing, `augment_prob` / `augment_p_word` (typo + casing noise on train rows), `max_len_percentile` (max_len = p99 of train token lengths, multiple of 8, ≤ 128), `predict_batch_size`; DeBERTa: `enabled`, `precision` (bf16 only). |
| `gpu.slots_bert` / `gpu.joint` | BERT slot tagger and the joint intent+slot model (`encoder`, `max_len`, lr, epochs, patience, `slot_loss_weight`, dropout, `class_weights` of the intent loss, `dynamic_refill` of slot values, `augment_prob` of the intent rows). |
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
python scripts/train_all.py --profile gpu --only intent_bigru_gpu intent_roberta joint ensemble_gpu
python scripts/train_all.py --profile gpu --only intent_roberta --seeds 1   # quick: seed 42 only (still the LR search)
python scripts/train_all.py --profile gpu --max-quality                  # also DeBERTa-v3-base
```

| Step | Output |
|---|---|
| `pos` | Default, Regexp, Unigram, Bigram, Trigram (backoff chain), Brill and the from-scratch HMM, trained on treebank + Brown news (universal tagset, 90/10 split) → `reports/pos.json`, `models/pos_backoff.pkl`, `models/pos_hmm.pkl` |
| `spell` | Spelling-corrector vocabulary → `models/spell_vocab.json` |
| `preprocess` | `Preprocessor` output for the intent splits and the noisy test set → `data/processed/pre_{train,val,test,noisy}.pkl` |
| `w2v` | Word2vec skip-gram and CBOW trained on the GPU with PyTorch (100-d; plus 300-d skip-gram on the GPU profile; gensim on the CPU without CUDA) on train utterances + their Bitext responses + KB + Brown, a co-occurrence → PPMI → SVD baseline, the NLTK pretrained sample and a sentence-vector demo → `models/w2v_{sg,cbow}.model`, `reports/w2v.json` |
| `intent` | Intent models `nb`, `tfidf_lr`, `tfidf_svm` (TF-IDF word 1–2 + char 2–5 grams), `w2v_lr`, `simple_rnn`, `bigru` (PyTorch on the GPU) and `sbert_lr` (SBERT on the GPU), C / alpha tuned on val → `models/intent/<name>/`, `reports/intent_models.csv` (clean + noisy test) |
| `ensemble` | Soft-voting ensemble (`tfidf_svm` + `bigru` + `sbert_lr`): weights and out-of-scope thresholds tuned on val → `models/intent/ensemble/`, `reports/thresholds.json`, `reports/intent_eval.json` (per-intent report, 20 most confused pairs, E2 targets), `reports/intent_confusion.csv` |
| `slots` | BIO slot taggers: the from-scratch HMM (Viterbi, forward-backward confidences) and the BiLSTM (word + shape embeddings), plus `bilstm_gpu` on the GPU profile → `models/slots/<name>/`; E3 entity P/R/F1 per slot type on `slots_test` (and the joint model's slot head when trained) → `reports/slot_models.csv`, `reports/slots_eval.json` |
| `intent_bigru_gpu` | GPU profile: BiGRU with `gpu.bigru` (300-d skip-gram init, 2 × 256), 3 seeds, temperature → `models/intent/bigru_gpu/` |
| `intent_roberta` | GPU profile: RoBERTa-base fine-tune (mask special tokens, typo/casing augmentation, weighted loss + label smoothing): LR search on seed 42, then seeds 1337 and 2026, temperature on val → `models/intent/roberta/` |
| `intent_deberta` | Same recipe for DeBERTa-v3-base (bf16 only); only with `--max-quality` or `gpu.intent_deberta.enabled` → `models/intent/deberta/` |
| `joint` | GPU profile: joint intent + BIO slot model (BERT-base-cased, shared encoder, two heads), 3 seeds → `models/intent/joint/` |
| `ensemble_gpu` | Calibrated soft voting (RoBERTa or DeBERTa + `tfidf_svm` + `bigru_gpu`, start 0.6/0.2/0.2), weights and OOS thresholds re-tuned on val → `models/intent/ensemble_gpu/`, `reports/thresholds_gpu.json`, `reports/intent_eval_gpu.json`, `reports/intent_confusion_gpu.csv`, `reports/intent_errors.csv` |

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
- **OOS recall is exactly at the target.** It is 18 of the 20 out-of-scope test messages, so one more miss would fail it. Both misses are predicted as registration_problems. The OOS similarity uses MiniLM SBERT until P-G3's fine-tuned bi-encoder.
- **The joint model** trades a little intent accuracy (0.977) for a slot head with 0.9987 ± 0.0011 entity-F1 on `slots_test`. That is already above the P-G2 target of 0.95.
- **DeBERTa-v3** (`--max-quality`) is implemented but not trained yet.

Slot tagging (E3, P5; `slots_test`, 1,347 BIO sentences; entity-level F1, exact span + type; `reports/slot_models.csv`):

| Slot | HMM | BiLSTM | BiLSTM (GPU settings) | Joint slot head (P-G1) |
|---|---|---|---|---|
| **All (micro)** | 0.952 | **0.996** | 0.996 | 0.999 |
| customer_name | 0.848 | 0.993 | 0.993 | 0.998 |
| country | 0.595 | 0.958 | 0.936 | 0.980 |
| city | 1.000 | 0.970 | 0.970 | 1.000 |
| phone | 0.847 | 0.980 | 1.000 | 1.000 |
| refund_amount | 0.843 | 0.975 | 1.000 | 1.000 |
| serial_number | 0.897 | 1.000 | 1.000 | 1.000 |
| order / invoice / email / device / payment / address / account type | 1.000 | 1.000 | 0.993–1.000 | 1.000 |
| train time / ms per sentence | 0.6 s / 0.29 | 35 s / 0.07 | 21 s / 0.05 | (joint) / 0.42 |

The BiLSTM meets the E3 target (entity-F1 ≥ 0.90) with 0.996. The HMM is the classical baseline: it handles slots that context words identify (cities, orders, devices) but loses names, countries and amounts, because one first-order transition and one emission per token cannot tell "from Jordan" (a person in this data) from a country. The regex extractors pass all 319 unit tests (≥ 30 per pattern).

The entity extractor (regex > expected slot > tagger > NER > dictionary, every value validated) scores precision 0.976 / recall 0.977 / F1 0.977 at the value level on the same test sentences with the HMM as its tagger, against 0.951 for the HMM alone (DECISIONS D-045).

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
6. **Why an encoder suits classification.** Classification reads a whole, already-written message, so every token may attend to both its left and right context (bidirectional). A decoder (as in GPT or the generator of P-G4) masks future tokens because it produces text one token at a time. A classifier needs no masked decoder. The sentence is summarized as one vector, either the `[CLS]` token's output (DistilBERT, fine-tuned with a linear softmax head) or the mean of all token outputs (Sentence-BERT, whose frozen 384-d vectors feed the logistic regression in `sbert_lr`). That vector goes to a softmax over the 35 intents. Fine-tuning updates all encoder weights for the task. In P4 the fine-tuned DistilBERT (0.9732 test macro-F1, 0.9487 noisy) and the much cheaper frozen SBERT + LR (0.9731 / 0.9391) are the two strongest single models.

## Running the bot

*(P9: `scripts/chat.py` and `scripts/agent.py` — two-terminal demo.)*

## Results

*(P10: tables from `reports/SUMMARY.md`.)*
