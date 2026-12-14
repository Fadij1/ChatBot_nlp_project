"""Unit tests for chatbot/preprocessing and chatbot/tagging (except the HMM, see test_hmm.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
from nltk.corpus import treebank

from chatbot.config import get_path, load_config
from chatbot.preprocessing import normalizer as nz
from chatbot.preprocessing.preprocessor import Preprocessor, PreprocessedText, proper_noun_mask
from chatbot.preprocessing.regex_cleaner import clean, find_entities, is_placeholder, mask_entities
from chatbot.preprocessing.spell import SpellCorrector
from chatbot.preprocessing.tokenizer import ngrams, regexp_tokens, sentences, word_tokens
from chatbot.tagging import backoff_tagger as bt
from chatbot.tagging.pos_service import POSService, choose_tagger_name
from chatbot.utils.io import write_json

CFG = load_config()


# --- regex_cleaner -------------------------------------------------------------------

def test_clean_normalizes_text() -> None:
    assert clean("  I’m   so\tangry!!!!  ") == "I'm so angry!!"
    assert clean("why????") == "why??"
    assert clean("wait.....") == "wait.."
    assert clean("hello\x00\x07 there") == "hello there"
    assert clean("“quoted” – dash") == '"quoted" - dash'
    assert clean("") == ""


def test_clean_keeps_question_mark_and_strips_emoji() -> None:
    assert clean("where is my order? \U0001F621\U0001F621") == "where is my order?"
    assert clean("ok \U0001F44D", strip_emoji=False) == "ok \U0001F44D"


@pytest.mark.parametrize("email", [
    "sara.ali@gmail.com", "john+orders@outlook.com", "nour_adel.99@novatech-mail.com", "A.B-C@yahoo.co.uk",
])
def test_mask_keeps_emails_intact(email: str) -> None:
    masked, mapping = mask_entities(f"my email is {email}, thanks")
    assert masked == "my email is __EMAIL__ , thanks"
    assert mapping == {"__EMAIL__": [email]}


@pytest.mark.parametrize("phone", [
    "01012345678", "+201012345678", "+20 101 234 5678", "+44 7700 900123", "(555) 123-4567", "555-123-4567",
])
def test_mask_phones(phone: str) -> None:
    masked, mapping = mask_entities(f"call me on {phone} please")
    assert masked == "call me on __PHONE__ please"
    assert mapping["__PHONE__"] == [phone]


@pytest.mark.parametrize("text, original, masked", [
    ("track ORD-100234 now", "ORD-100234", "track __ORDER__ now"),
    ("track ord100234 now", "ord100234", "track __ORDER__ now"),
    ("track #100234 now", "#100234", "track __ORDER__ now"),
    ("order 100234 is late", "100234", "order __ORDER__ is late"),
    ("order number: 100234", "100234", "order number: __ORDER__"),
])
def test_mask_order_numbers(text: str, original: str, masked: str) -> None:
    out, mapping = mask_entities(text)
    assert out == masked
    assert mapping["__ORDER__"] == [original]


def test_mask_invoice_serial_url() -> None:
    masked, mapping = mask_entities("invoice INV-2026-00123 for SN-AB12CD34EF, see https://novatech.com/help.")
    assert masked == "invoice __INVOICE__ for __SERIAL__ , see __URL__ ."
    assert mapping == {"__INVOICE__": ["INV-2026-00123"], "__SERIAL__": ["SN-AB12CD34EF"],
                       "__URL__": ["https://novatech.com/help"]}


def test_mask_priorities_and_negatives() -> None:
    # the last 6 digits of an international phone are not an order number
    assert [s.kind for s in find_entities("+44 7700 900123")] == ["PHONE"]
    # an invoice is not a phone
    assert [s.kind for s in find_entities("INV-2026-00123")] == ["INVOICE"]
    # years, prices, short numbers and ordinary words stay
    for text in ["in 2026 it cost $120", "snowboarding is fun", "room 12345", "call 911"]:
        assert mask_entities(text) == (text, {})


def test_mask_mapping_order_and_repeats() -> None:
    masked, mapping = mask_entities("orders ORD-100001 and ORD-100002 for a@b.com")
    assert masked == "orders __ORDER__ and __ORDER__ for __EMAIL__"
    assert mapping == {"__ORDER__": ["ORD-100001", "ORD-100002"], "__EMAIL__": ["a@b.com"]}


# --- tokenizer -----------------------------------------------------------------------

def test_placeholders_survive_tokenization() -> None:
    text = "email __EMAIL__, phone (__PHONE__) and __ORDER__."
    for tokens in (word_tokens(text), regexp_tokens(text)):
        assert "__EMAIL__" in tokens and "__PHONE__" in tokens and "__ORDER__" in tokens
        assert all(t in {"__EMAIL__", "__PHONE__", "__ORDER__"} or "__" not in t for t in tokens)


def test_word_and_regexp_tokens() -> None:
    assert word_tokens("I can't log in.") == ["I", "ca", "n't", "log", "in", "."]
    assert regexp_tokens("I can't log in.") == ["I", "can", "'", "t", "log", "in", "."]
    from chatbot.nlu.slot_data import SLOT_TOKEN_PATTERN

    assert regexp_tokens("it's ORD-100234, sara@x.com", SLOT_TOKEN_PATTERN) == ["it's", "ORD-100234", ",", "sara@x.com"]
    assert word_tokens("") == [] and regexp_tokens("") == []


def test_sentences_and_ngrams() -> None:
    assert sentences("Hi there. Where is my order? Thanks!") == ["Hi there.", "Where is my order?", "Thanks!"]
    assert sentences("   ") == []
    assert ngrams(["a", "b", "c"], 2) == [("a", "b"), ("b", "c")]
    assert ngrams(["a"], 2) == []
    with pytest.raises(ValueError):
        ngrams(["a"], 0)


# --- normalizer ----------------------------------------------------------------------

def test_stopwords_keep_negations_and_question_words() -> None:
    for word in ["not", "no", "nor", "what", "where", "how", "my", "me", "i"]:
        assert word not in nz.STOPWORDS
    for word in ["the", "is", "a", "of"]:
        assert word in nz.STOPWORDS
    assert nz.remove_stopwords(["i", "did", "not", "get", "the", "refund"]) == ["i", "not", "get", "refund"]
    assert nz.remove_stopwords(["the", "__ORDER__"]) == ["__ORDER__"]


@pytest.mark.parametrize("token, expected", [
    ("can't", "can not"), ("won't", "will not"), ("didn't", "did not"), ("I'm", "i am"),
    ("you're", "you are"), ("we've", "we have"), ("she'll", "she will"), ("he'd", "he would"),
    ("Refund", "refund"), ("__EMAIL__", "__EMAIL__"),
])
def test_normalize_token_contractions(token: str, expected: str) -> None:
    assert nz.normalize_token(token) == expected


def test_expand_contractions_treebank_pieces() -> None:
    assert nz.normalize_tokens(word_tokens("I can't and won't, didn't I?")) == [
        "i", "can", "not", "and", "will", "not", ",", "did", "not", "i", "?"]
    assert nz.expand_contractions(word_tokens("I wanna go")) == ["I", "want", "to", "go"]
    assert nz.expand_contractions(["Can't"]) == ["Can", "not"]
    assert nz.expand_contractions(["DIDN'T"]) == ["DID", "NOT"]


def test_lemmatize_course_examples() -> None:
    assert nz.lemmatize("changes") == "change"
    assert nz.lemmatize("better", "a") == "good"
    assert nz.lemmatize(["running", "was", "orders", "better"], ["VERB", "VERB", "NOUN", "ADJ"]) == \
        ["run", "be", "order", "good"]
    assert nz.lemmatize(["running"], ["VBG"]) == ["run"]           # Penn tags work too
    assert nz.lemmatize(["__ORDER__", "?"], ["NOUN", "."]) == ["__ORDER__", "?"]
    with pytest.raises(ValueError):
        nz.lemmatize(["a", "b"], ["NOUN"])


def test_to_wordnet_pos() -> None:
    assert [nz.to_wordnet_pos(t) for t in ["NOUN", "VERB", "ADJ", "ADV", "ADP", "NNS", "VBD", "JJR", "RBR", "DT", None]] == \
        ["n", "v", "a", "r", "n", "n", "v", "a", "r", "n", "n"]


COURSE_WORDS = "playing plays played ran running runs changes changing changed generously fairly maximum".split()


@pytest.mark.parametrize("algo, expected", [
    ("porter", ["play", "play", "play", "ran", "run", "run", "chang", "chang", "chang", "gener", "fairli", "maximum"]),
    ("snowball", ["play", "play", "play", "ran", "run", "run", "chang", "chang", "chang", "generous", "fair", "maximum"]),
    ("lancaster", ["play", "play", "play", "ran", "run", "run", "chang", "chang", "chang", "gen", "fair", "maxim"]),
])
def test_stemmers_course_word_list(algo: str, expected: list[str]) -> None:
    assert nz.stem(COURSE_WORDS, algo) == expected
    assert nz.stem(["__EMAIL__"], algo) == ["__EMAIL__"]


def test_unknown_stemmer() -> None:
    with pytest.raises(ValueError):
        nz.stem(["x"], "krovetz")


# --- spell ---------------------------------------------------------------------------

@pytest.fixture()
def speller() -> SpellCorrector:
    corpus = [["refund", "refund", "refund", "order", "order", "the", "delivery", "package", "cancel", "cancel"],
              ["refunds", "address", "account", "accounts", "accounts", "change", "charge", "charge"]]
    return SpellCorrector(max_edit_distance=2, min_word_len=4).fit(corpus)


def test_spell_corrects_typos(speller: SpellCorrector) -> None:
    assert speller.correct_token("refnud") == "refund"        # transposition counts as 1
    assert speller.correct_token("delivry") == "delivery"
    assert speller.correct_token("Pakage") == "Package"       # case kept
    assert speller.correct_token("CANCLE") == "CANCEL"


def test_spell_frequency_tie_break(speller: SpellCorrector) -> None:
    # "chanje" is 1 edit from "change" (1x) and 2 from "charge" (2x) -> distance wins
    assert speller.correct_token("chanje") == "change"
    # "carx" is 1 edit from both "cart" (2x) and "card" (1x) -> frequency breaks the tie
    tie = SpellCorrector().fit([["cart", "cart", "card"]])
    assert [c[:2] for c in tie.candidates("carx")] == [("cart", 1), ("card", 1)]
    assert tie.correct_token("carx") == "cart"


def test_spell_skips(speller: SpellCorrector) -> None:
    assert speller.correct_token("teh") == "teh"            # shorter than min_word_len
    assert speller.correct_token("ord12345") == "ord12345"  # digits
    assert speller.correct_token("__ORDER__") == "__ORDER__"
    assert speller.correct_token("refund") == "refund"      # in vocabulary
    assert speller.correct_token("Refnud", is_proper=True) == "Refnud"
    assert speller.correct_token("Hassan", pos_tag="PROPN") == "Hassan"
    assert speller.correct_token("xyzzyq") == "xyzzyq"      # no candidate
    assert SpellCorrector().correct_token("refnud") == "refnud"   # not fitted


def test_spell_correct_counts(speller: SpellCorrector, tmp_path: Path) -> None:
    tokens, n = speller.correct(["my", "refnud", "for", "the", "pakage"])
    assert tokens == ["my", "refund", "for", "the", "package"] and n == 2
    path = speller.save(tmp_path / "vocab.json")
    loaded = SpellCorrector.load(path)
    assert loaded.vocab == speller.vocab
    assert loaded.correct_token("refnud") == "refund"


# --- taggers -------------------------------------------------------------------------

def test_regexp_tagger_patterns() -> None:
    tagger = bt.RegexpTagger(bt.REGEXP_PATTERNS)
    assert [t for _, t in tagger.tag(["running", "printed", "should", "dogs", "42", "3.5", "!", "table"])] == \
        ["VERB", "VERB", "VERB", "NOUN", "NUM", "NUM", ".", "NOUN"]


def test_split_and_lowercase_copies() -> None:
    sents = [[("A", "DET"), ("b", "NOUN")], [("c", "NOUN")], [("d", "NOUN")]] * 10
    train, test = bt.split_corpus(sents, 0.1, 42)
    assert len(test) == 3 and len(train) == 27
    assert bt.split_corpus(sents, 0.1, 42) == (train, test)
    aug = bt.add_lowercase_copies([[("The", "DET"), ("cat", "NOUN")], [("a", "DET")]])
    assert aug[-1] == [("the", "DET"), ("cat", "NOUN")] and len(aug) == 3


def test_load_corpus_drops_traces() -> None:
    sents = bt.load_corpus("treebank")
    assert not any(t == "X" and (w.startswith("*") or w == "0") for s in sents[:300] for w, t in s)
    with pytest.raises(ValueError):
        bt.load_corpus("wsj")


@pytest.fixture(scope="module")
def small_training(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path, Path]:
    models = tmp_path_factory.mktemp("models")
    reports = tmp_path_factory.mktemp("reports")
    sents = [list(s) for s in treebank.tagged_sents(tagset="universal")[:400]]
    report = bt.train_and_evaluate(CFG, models, reports, sents=sents, brill_max_rules=5)
    return report, models, reports


def test_train_and_evaluate_writes_report(small_training: tuple[dict, Path, Path]) -> None:
    report, models, reports = small_training
    assert list(report["accuracy"]) == ["default", "regexp", "unigram", "bigram", "trigram", "brill", "hmm"]
    assert set(report["accuracy_lowercased_test"]) == set(report["accuracy"])
    acc = report["accuracy"]
    assert acc["default"] < acc["regexp"] < acc["unigram"] <= acc["trigram"] + 0.01
    assert (reports / "pos.json").exists()
    assert (models / "pos_backoff.pkl").exists() and (models / "pos_hmm.pkl").exists()


def test_saved_taggers_reload(small_training: tuple[dict, Path, Path]) -> None:
    _, models, _ = small_training
    backoff = bt.load_tagger_file(models / "pos_backoff.pkl")
    # the regexp backoff must still work after pickling (NLTK redos sentinel bug)
    assert len(backoff.tag(["zzzqing", "the", "dogs"])) == 3
    hmm = bt.load_tagger_file(models / "pos_hmm.pkl")
    assert len(hmm.tag(["the", "dog", "zzzqing"])) == 3


def test_pos_service_auto_choice(small_training: tuple[dict, Path, Path], tmp_path: Path) -> None:
    _, models, reports = small_training
    write_json(tmp_path / "pos.json", {"accuracy": {"default": 0.3, "trigram": 0.9, "brill": 0.91, "hmm": 0.95}})
    assert choose_tagger_name(CFG, tmp_path) == "hmm"
    write_json(tmp_path / "pos.json", {"accuracy": {"trigram": 0.9, "brill": 0.93, "hmm": 0.92}})
    assert choose_tagger_name(CFG, tmp_path) == "backoff"
    assert choose_tagger_name(CFG, tmp_path / "missing") == "nltk"
    assert choose_tagger_name({**CFG, "pos": {"tagger": "hmm"}}, tmp_path) == "hmm"
    svc = POSService(CFG, models_dir=models, reports_dir=reports)
    tags = svc.tag(["my", "email", "is", "__EMAIL__"])
    assert tags[-1] == ("__EMAIL__", "NOUN") and svc.name in {"hmm", "backoff"}


class _Broken:
    def tag(self, tokens):  # noqa: ANN001, ANN201
        raise RuntimeError("boom")


class _AllVerbs:
    def tag(self, tokens):  # noqa: ANN001, ANN201
        return [(t, "VERB") for t in tokens]


def test_pos_service_placeholders_and_fallbacks(tmp_path: Path) -> None:
    assert POSService(CFG, tagger=_AllVerbs()).tag(["send", "__ORDER__"]) == [("send", "VERB"), ("__ORDER__", "NOUN")]
    assert [t for _, t in POSService(CFG, tagger=_Broken()).tag(["the", "dog"])] == ["DET", "NOUN"]
    assert POSService(CFG, tagger=_Broken()).tag([]) == []
    # missing model files -> nltk.pos_tag
    write_json(tmp_path / "pos.json", {"accuracy": {"hmm": 0.95}})
    svc = POSService(CFG, models_dir=tmp_path / "none", reports_dir=tmp_path)
    assert len(svc.tag(["hello", "there"])) == 2 and svc.name == "nltk"


# --- preprocessor --------------------------------------------------------------------

def test_proper_noun_mask() -> None:
    assert proper_noun_mask(["Hi", "I", "am", "Hassan", ".", "Thanks", "NOVA"]) == \
        [False, False, False, True, False, False, False]


def test_preprocessor_full_pipeline() -> None:
    sc = SpellCorrector().fit([["refund", "order", "package", "where", "track", "cannot"]])
    p = Preprocessor(CFG, POSService(CFG, tagger=_AllVerbs()), sc)
    r = p.process("I didn't get my refnud for ORD-100234!!!! Where is it?")
    assert isinstance(r, PreprocessedText)
    assert r.cleaned == "I didn't get my refnud for ORD-100234!! Where is it?"
    assert r.entity_map == {"__ORDER__": ["ORD-100234"]}
    assert "__ORDER__" in r.tokens
    assert r.tokens_lower[:4] == ["i", "did", "not", "get"]
    assert r.corrected[:6] == ["i", "did", "not", "get", "my", "refund"]
    assert r.n_spell_corrections == 1 and r.corrections == [("refnud", "refund")]
    assert len(r.pos) == len(r.corrected) == len(r.lemmas)
    assert ("__ORDER__", "NOUN") in r.pos
    assert "not" in r.content_tokens and "the" not in r.content_tokens
    assert "!" not in r.content_tokens and "?" not in r.content_tokens
    assert r.text_for_classical == " ".join(r.content_tokens)
    assert r.text_for_neural == " ".join(r.corrected)
    assert r.sentences == ["I didn't get my refnud for ORD-100234!!", "Where is it?"]


def test_preprocessor_never_corrects_entities() -> None:
    sc = SpellCorrector().fit([["email", "sara", "address"]])
    p = Preprocessor(CFG, POSService(CFG, tagger=_AllVerbs()), sc)
    r = p.process("my email is sarra.ali@gmail.com")
    assert r.entity_map["__EMAIL__"] == ["sarra.ali@gmail.com"]
    assert r.n_spell_corrections == 0


def test_preprocessor_options_and_edge_cases() -> None:
    svc = POSService(CFG, tagger=_AllVerbs())
    p = Preprocessor({**CFG, "preprocessing": {**CFG["preprocessing"], "normalizer": "porter"}}, svc, None)
    r = p.process("Changing my addresses")
    assert r.content_tokens == ["chang", "my", "address"] and r.n_spell_corrections == 0
    empty = p.process("")
    assert empty.tokens == [] and empty.text_for_classical == "" and empty.sentences == []
    assert p.process(None).raw == ""  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Preprocessor({**CFG, "preprocessing": {**CFG["preprocessing"], "normalizer": "magic"}}, svc, None)


# --- trained artefacts (skip when scripts/train_all.py has not run) -----------------

REPORT = get_path("reports") / "pos.json"


@pytest.mark.skipif(not REPORT.exists(), reason="run scripts/train_all.py --only pos")
def test_pos_report_acceptance() -> None:
    from chatbot.utils.io import read_json

    report = read_json(REPORT)
    assert set(report["accuracy"]) == {"default", "regexp", "unigram", "bigram", "trigram", "brill", "hmm"}
    assert report["accuracy"]["hmm"] >= 0.90          # P2 acceptance criterion
    assert report["accuracy"]["brill"] >= report["accuracy"]["default"]


@pytest.mark.skipif(not (get_path("models") / "spell_vocab.json").exists(), reason="run scripts/train_all.py")
def test_trained_preprocessor_on_real_text() -> None:
    p = Preprocessor.from_config()
    r = p.process("i wanna cancel my ordr ORD-100234, can't find the buton")
    assert r.entity_map == {"__ORDER__": ["ORD-100234"]}
    assert r.corrected[:4] == ["i", "want", "to", "cancel"]
    assert "button" in r.corrected
    assert is_placeholder(r.pos[[t for t, _ in r.pos].index("__ORDER__")][0])
