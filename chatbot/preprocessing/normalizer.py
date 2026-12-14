"""Stop-word removal, stemming, lemmatization and token normalization.

Course topic: Text Pre-Processing — Stop words, Stemming (Porter / Snowball /
Lancaster), Lemmatization (WordNet + POS), Normalization (case folding,
contractions).

``STOPWORDS`` is NLTK's English list minus ``preprocessing.keep_words`` from
the config: negations and question words carry intent meaning ("I did NOT get
my refund" vs "I got my refund"). Contractions are expanded before stop-word
removal, so "didn't" becomes "did not" and "not" survives.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Iterable, Sequence, overload

from nltk.corpus import stopwords as nltk_stopwords
from nltk.corpus import wordnet
from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer, WordNetLemmatizer

from chatbot.config import load_config
from chatbot.preprocessing.regex_cleaner import is_placeholder

logger = logging.getLogger(__name__)

# --- stop words --------------------------------------------------------------------


def build_stopwords(keep_words: Iterable[str] | None = None) -> frozenset[str]:
    """NLTK English stop words minus ``keep_words`` (default: from the config)."""
    if keep_words is None:
        keep_words = load_config().get("preprocessing", {}).get("keep_words", [])
    base = set(nltk_stopwords.words("english"))
    return frozenset(base - {w.lower() for w in keep_words})


STOPWORDS: frozenset[str] = build_stopwords()


def remove_stopwords(tokens: Sequence[str], stopwords: Iterable[str] | None = None) -> list[str]:
    """Drop stop words (case-insensitive); placeholders are never dropped."""
    stops = STOPWORDS if stopwords is None else frozenset(stopwords)
    return [t for t in tokens if is_placeholder(t) or t.lower() not in stops]


# --- stemming ----------------------------------------------------------------------

STEMMER_NAMES = ("porter", "snowball", "lancaster")


@lru_cache(maxsize=None)
def _stemmer(algo: str):  # noqa: ANN202 - nltk stemmer
    if algo == "porter":
        return PorterStemmer()
    if algo == "snowball":
        return SnowballStemmer("english")
    if algo == "lancaster":
        return LancasterStemmer()
    raise ValueError(f"Unknown stemmer {algo!r}; choose one of {STEMMER_NAMES}")


def stem(tokens: Sequence[str], algo: str = "porter") -> list[str]:
    """Stem every token with Porter, Snowball or Lancaster; placeholders unchanged."""
    stemmer = _stemmer(algo)
    return [t if is_placeholder(t) else stemmer.stem(t) for t in tokens]


# --- lemmatization -----------------------------------------------------------------

_UNIVERSAL_TO_WN = {"NOUN": wordnet.NOUN, "VERB": wordnet.VERB, "ADJ": wordnet.ADJ, "ADV": wordnet.ADV}
_WN_LETTERS = {wordnet.NOUN, wordnet.VERB, wordnet.ADJ, wordnet.ADV, wordnet.ADJ_SAT}
_lemmatizer = WordNetLemmatizer()


def to_wordnet_pos(tag: str | None) -> str:
    """Map a universal / Penn / WordNet tag to a WordNet POS letter (default noun).

    NOUN/NN* -> n, VERB/VB*/MD -> v, ADJ/JJ* -> a, ADV/RB* -> r, else n.
    """
    if not tag:
        return wordnet.NOUN
    if tag in _WN_LETTERS:
        return wordnet.ADJ if tag == wordnet.ADJ_SAT else tag
    if tag in _UNIVERSAL_TO_WN:
        return _UNIVERSAL_TO_WN[tag]
    if tag.startswith("NN"):
        return wordnet.NOUN
    if tag.startswith("VB"):
        return wordnet.VERB
    if tag.startswith("JJ"):
        return wordnet.ADJ
    if tag.startswith("RB"):
        return wordnet.ADV
    return wordnet.NOUN


def _lemma(token: str, tag: str | None) -> str:
    if is_placeholder(token) or not any(ch.isalpha() for ch in token):
        return token
    return _lemmatizer.lemmatize(token, to_wordnet_pos(tag))


@overload
def lemmatize(tokens: str, pos_tags: str | None = None) -> str: ...
@overload
def lemmatize(tokens: Sequence[str], pos_tags: Sequence[str] | None = None) -> list[str]: ...


def lemmatize(tokens, pos_tags=None):  # noqa: ANN001, ANN201 - see overloads
    """WordNet lemmatization with POS mapping.

    ``tokens`` is a list of tokens with a parallel list of tags (universal,
    Penn or WordNet letters; ``(token, tag)`` pairs are accepted too), or a
    single word with a single tag: ``lemmatize("better", "a") == "good"``.
    Without tags every token is treated as a noun.
    """
    if isinstance(tokens, str):
        tag = pos_tags if isinstance(pos_tags, str) or pos_tags is None else None
        return _lemma(tokens, tag)
    if pos_tags is None:
        tags: list[str | None] = [None] * len(tokens)
    else:
        tags = [t[1] if isinstance(t, tuple) else t for t in pos_tags]
        if len(tags) != len(tokens):
            raise ValueError(f"{len(tokens)} tokens but {len(tags)} POS tags")
    return [_lemma(tok, tag) for tok, tag in zip(tokens, tags)]


# --- normalization (case folding + contractions) -----------------------------------

# Whole-token expansions (lowercase keys). Spec dict + a few informal spellings
# common in Bitext (DECISIONS D-027).
CONTRACTIONS: dict[str, str] = {
    "can't": "can not", "cannot": "can not", "won't": "will not", "shan't": "shall not",
    "ain't": "is not", "let's": "let us",
    "dont": "do not", "doesnt": "does not", "didnt": "did not", "cant": "can not",
    "isnt": "is not", "wasnt": "was not", "arent": "are not", "werent": "were not",
    "havent": "have not", "hasnt": "has not", "hadnt": "had not",
    "wouldnt": "would not", "couldnt": "could not", "shouldnt": "should not",
    "im": "i am", "ive": "i have",
    "wanna": "want to", "gonna": "going to", "gotta": "got to",
    "pls": "please", "plz": "please", "thx": "thanks", "thanx": "thanks",
    "u": "you", "ur": "your",
}
# Suffix expansions, applied to "xxx<suffix>" and to the bare suffix token that
# the Treebank tokenizer produces ("did", "n't").
SUFFIXES: dict[str, str] = {
    "n't": "not", "'m": "am", "'re": "are", "'ve": "have", "'ll": "will", "'d": "would",
}
# Treebank splits "can't" -> "ca" + "n't", "won't" -> "wo" + "n't".
_TREEBANK_STEMS = {"ca": "can", "wo": "will", "sha": "shall"}
# ... and "wanna" -> "wan" + "na", "gonna" -> "gon" + "na", "gotta" -> "got" + "ta".
_TREEBANK_PAIRS = {("wan", "na"): "want to", ("gon", "na"): "going to", ("got", "ta"): "got to"}


def _match_case(src: str, words: list[str]) -> list[str]:
    if len(src) > 1 and src.isupper():
        return [w.upper() for w in words]
    if src[:1].isupper():
        return [words[0][:1].upper() + words[0][1:], *words[1:]]
    return words


def _expand_one(tok: str) -> list[str]:
    low = tok.lower()
    if low in CONTRACTIONS:
        return _match_case(tok, CONTRACTIONS[low].split())
    if low in SUFFIXES:
        return _match_case(tok, [SUFFIXES[low]])
    for suffix, word in SUFFIXES.items():
        if low.endswith(suffix) and len(low) > len(suffix):
            head = tok[: len(tok) - len(suffix)]
            return [head, word.upper() if tok.isupper() else word]
    return [tok]


def expand_contractions(tokens: Sequence[str]) -> list[str]:
    """Expand contractions, keeping the case of the original token.

    ["I", "ca", "n't"] -> ["I", "can", "not"]; ["Won't"] -> ["Will", "not"].
    """
    out: list[str] = []
    for tok in tokens:
        if is_placeholder(tok):
            out.append(tok)
            continue
        if tok.lower() == "n't" and out and out[-1].lower() in _TREEBANK_STEMS:
            prev = out.pop()
            out.extend(_match_case(prev, [_TREEBANK_STEMS[prev.lower()]]))
        if out and (out[-1].lower(), tok.lower()) in _TREEBANK_PAIRS:
            prev = out.pop()
            out.extend(_match_case(prev, _TREEBANK_PAIRS[(prev.lower(), tok.lower())].split()))
            continue
        out.extend(_expand_one(tok))
    return out


def normalize_token(tok: str) -> str:
    """Lowercase a token and expand its contraction ("can't" -> "can not").

    The result may contain a space; :func:`normalize_tokens` returns the split
    form. Placeholders are returned unchanged.
    """
    if is_placeholder(tok):
        return tok
    return " ".join(w.lower() for w in _expand_one(tok))


def normalize_tokens(tokens: Sequence[str]) -> list[str]:
    """Lowercased tokens with contractions expanded (placeholders unchanged)."""
    return [t if is_placeholder(t) else t.lower() for t in expand_contractions(tokens)]
