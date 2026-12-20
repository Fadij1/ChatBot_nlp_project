# Course mapping

Where each course topic is used in Nova (spec §15). Every module's docstring also starts with its "Course topic: …" line (rule R2), so this table can be checked against the code. "Evidence" points to the report or test that shows the technique working.

Paths are relative to `chatbot/` unless they start with `scripts/`, `tests/`, `reports/` or `data/`.

| Course topic | Where it is used | Evidence |
|---|---|---|
| NLP overview, ELIZA, chatbot applications | The whole system: a frame-based, task-oriented bot with a human handoff (`dialogue/manager.py`). ELIZA-style reflection ("You said your laptop is broken — is this about …?") in `dialogue/eliza.py`. Front ends: terminal chat `cli/customer.py`, desktop window `cli/gui.py`, agent console `cli/agent.py` | `tests/test_dialogue_flows.py` (D1–D7), `tests/test_gui.py` (14 system test cases), E8 in `reports/SUMMARY.md` |
| Regular expressions (`findall` / `search` / `sub`) | `preprocessing/regex_cleaner.py` (cleaning, entity masking), `nlu/regex_entities.py` (order, invoice, serial, e-mail, phone, amount patterns with look-arounds), `dialogue/validators.py`, `utils/logging_setup.py` (`mask_pii`) | `tests/test_regex_entities.py` (319 cases, ≥ 30 per pattern), `tests/test_validators.py` |
| Tokenization (words, sentences, n-grams, regexp) | `preprocessing/tokenizer.py` (`word_tokenize` with masked entities protected, `sent_tokenize`, `nltk.util.ngrams`, `RegexpTokenizer`); BIO tokenizer in `nlu/slot_data.py` | `tests/test_preprocessing.py` |
| Stop-word removal | `preprocessing/normalizer.py`, with a keep-list for negations, wh-words and pronouns (`preprocessing.keep_words`) | `tests/test_preprocessing.py` ("not" is never removed) |
| Stemming (Porter / Lancaster / Snowball) | `preprocessing/normalizer.py` (selectable by `preprocessing.normalizer`); frustration-lexicon matching in `nlu/sentiment.py` | `tests/test_preprocessing.py` (the course word list) |
| Lemmatization (WordNet + POS) | `preprocessing/normalizer.py`, `preprocessing/preprocessor.py` (POS-aware lemmas for the classical models) | `tests/test_preprocessing.py` (`lemmatize("better", "a") == "good"`) |
| POS tagging, NLTK tags, Brown corpus | `tagging/backoff_tagger.py`, `tagging/pos_service.py`; trained on treebank + Brown news, universal tagset | E1, `reports/pos.json` |
| Default / Regexp / N-gram / Backoff / Brill taggers | `tagging/backoff_tagger.py` | E1 table (default 0.30 … Brill 0.9445) |
| HMM: Markov chains, Forward, Viterbi, Baum-Welch, HMM for POS tagging | `tagging/hmm.py` from scratch in numpy, log space (`forward`, `backward`, `viterbi`, `baum_welch`), the POS tagger (0.9474, best of E1); `nlu/slot_hmm.py` (HMM slot tagger) | `tests/test_hmm.py` (ice-cream HMM: forward = brute-force sum, Viterbi = brute-force argmax, Baum-Welch raises the likelihood) |
| HMM vs RNN vs LSTM | E3: HMM 0.952 vs BiLSTM 0.996 vs BERT 1.000 entity-F1; E2: plain RNN vs BiGRU | `reports/slot_comparison.csv`, `reports/intent_models.csv` |
| Named Entity Recognition | `nlu/ner.py` (spaCy `en_core_web_sm` + NLTK `ne_chunk`, mapped to slots), merged in `nlu/entity_extractor.py` | `tests/test_slots.py`, entity-extractor table in the README |
| One-hot encoding | `representation/bow.py` (`one_hot_encode`; labels and RNN targets) | `tests/test_representation.py` |
| Bag of Words / CountVectorizer | `representation/bow.py` (`build_count_vectorizer`); the `nb` intent model; term similarity (`similarity/text_similarity.py:bow_cosine`) | E2 `nb` row |
| TF-IDF (with the formula example) | `representation/bow.py` (`tf_idf_manual`: the course example 0.05 × 4 = 0.20), `nlu/intent_classical.py`, `qa/kb_index.py`, `similarity/text_similarity.py`, `response/retriever.py` | `tests/test_similarity.py`, `tests/test_representation.py` |
| N-gram representation | Word 1–2-gram + char 2–5-gram TF-IDF in `nlu/intent_classical.py`; char 3-grams in the character similarity | E2 `tfidf_lr` / `tfidf_svm` |
| Occurrence / co-occurrence matrix + SVD | `representation/cooccurrence.py` (window counts → PPMI → truncated SVD); LSA (TF-IDF + SVD, k = 150) in `similarity/text_similarity.py` | `reports/w2v.json`, E4 `lsa` row |
| Word2vec CBOW / Skip-gram / SGNS | `representation/word2vec.py` (gensim) and `representation/w2v_torch.py` (SGNS in PyTorch on the GPU); used to initialise the RNN embeddings and in `nlu/intent_w2v.py` (`w2v_lr`) | `reports/w2v.json` (`most_similar("refund")` → reimbursement, rebate, …) |
| Pretrained word2vec (NLTK sample) | `representation/word2vec.py` (Google-News sample, comparison and fallback) | `reports/w2v.json` |
| Sentence embeddings (average, SBERT) | `representation/sentence_vectors.py` (mean and TF-IDF-weighted word2vec, SBERT encoder with a fallback); `sbert_lr` intent model; KB QA; OOS similarity | E2 `sbert_lr`, E4 `sbert` row |
| Skip-Thought / Sent2Vec | Discussed and replaced by averaged word2vec + SBERT (DECISIONS D-004: Sent2Vec models are 2–23 GB and need a C++ build) | — |
| RNNs, sequence task types, gradients | `nlu/intent_rnn.py` (many-to-one: plain RNN and BiGRU), `nlu/slot_rnn.py` (many-to-many BiLSTM); gradient clipping and early stopping in `training/loop.py` | E2 `simple_rnn` / `bigru`, E3 `bilstm` |
| LSTM / GRU / bidirectional RNN | BiGRU intent model (`bigru`, `bigru_gpu`), BiLSTM slot tagger (`bilstm`, `bilstm_gpu`) | E2, E3 |
| Slot filling (RNN lecture example) | `nlu/slot_rnn.py`, `nlu/slot_base.py` (BIO encoding and repair), `nlu/entity_extractor.py`, slot collection in `dialogue/manager.py` | E3, E8 slot accuracy |
| Text-similarity taxonomy | `similarity/text_similarity.py`: all 7 measures (character, term, TF-IDF, LSA, WordNet Wu-Palmer, word2vec, SBERT) and learned weights | E4 table and `reports/similarity_ablation.csv` |
| Short-answer grading metrics (QWK, MAE, Pearson) | `evaluation/eval_qa.py`, `evaluation/metrics.py` | E4 |
| Question Answering (3 modules) | `qa/question_analysis.py` (question type, focus keywords, expected answer type), `qa/kb_index.py` (passage retrieval), `qa/kb_qa.py` (answer extraction) | E5, `tests/test_kb_qa.py` |
| Extractive summarization | `handoff/summarizer.py:summarize` (TF-IDF-weighted sentence scores + slot / frustration bonuses) | E7 (ROUGE-L 0.484) |
| Seq2Seq, attention, Transformers, BERT | SBERT encoder, sentiment pipeline, optional DistilBERT fine-tune (`nlu/intent_transformer.py`); the README section "How the transformer encoder works" | E2 `distilbert` / `sbert_lr` |
| Transformer encoder (BERT-style): embeddings, positional encoding, multi-head self-attention | GPU profile: fine-tuned RoBERTa intent model (`nlu/intent_hf.py`), BERT token-classification slot tagger (`nlu/slot_transformer.py`), joint intent + slot model (`nlu/joint_model.py`), MPNet bi-encoder (`qa/biencoder.py`), cross-encoder re-ranker (`qa/reranker.py`), SQuAD 2.0 reader (`qa/reader.py`) | E2 GPU, E3 `bert` / `joint`, E5 GPU, E10 |
| Encoder-decoder (Seq2Seq) with masked decoder attention, teacher forcing | GPU profile: FLAN-T5-base response generator (`response/generator.py`, fine-tuned with teacher forcing, beam-search decoding), DistilBART abstractive summary | E6 (generator ROUGE-L 0.435 > retrieval 0.396) |
| Abstractive summarization | `handoff/summarizer.py:summarize_abstractive` (DistilBART-CNN) | E7 |
| QA answer extraction | `qa/reader.py` (span extraction with a SQuAD 2.0 model, no-answer threshold) | E5 GPU (reader EM 0.533, token-F1 0.714) |
| Hugging Face tools | `datasets` (Bitext, `data_prep/bitext.py`), `transformers` (Trainer, `training/hf_utils.py`), `evaluate` (BLEU / ROUGE), `sentence-transformers` | E2–E7 |
| BLEU / ROUGE (`evaluate` library) | `evaluation/eval_response.py`, `evaluation/eval_summary.py`, `evaluation/eval_qa.py` | E5, E6, E7 |
| Sentiment analysis (NLP application) | `nlu/sentiment.py` (DistilBERT SST-2 on CPU, Twitter-RoBERTa on GPU, lexicon fallback) → frustration score → escalation rule 4 (`handoff/escalation.py`) | `tests/test_sentiment.py`, E8 escalation P / R |

Extra topics the project also covers:

| Topic | Where |
|---|---|
| Spelling correction (edit distance) | `preprocessing/spell.py` (`nltk.edit_distance` with transpositions, ties broken by corpus frequency; entity spans are never corrected) |
| Classifier evaluation: macro-F1, confusion matrix, calibration (ECE) | `evaluation/eval_intent.py`, `training/calibration.py` (temperature scaling) |
| Data augmentation for noisy text | `training/augment.py`, `data_prep/synthetic.py` (typos, casing, prefixes) |
| Reproducible experiments (seeds, mean ± std, held-out data) | `utils/seed.py`, `training/multiseed.py`, `evaluation/isolation.py` |
