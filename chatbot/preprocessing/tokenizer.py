"""Word, sentence, n-gram and regexp tokenization.

Course topic: Tokenization — word tokenization (``nltk.word_tokenize``),
sentence segmentation (``nltk.sent_tokenize``), n-grams (``nltk.util.ngrams``)
and regular-expression tokenization (``nltk.RegexpTokenizer``).

Placeholder tokens (``__EMAIL__`` ...) always come out as single tokens: the
text is split on them first (``re.split``), the pieces are tokenized, and the
placeholders are put back. Slot (BIO) data uses
``chatbot.nlu.slot_data.SLOT_TOKEN_PATTERN`` with :func:`regexp_tokens`
(DECISIONS D-019).
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Sequence, TypeVar

from nltk import sent_tokenize, word_tokenize
from nltk.tokenize import RegexpTokenizer
from nltk.util import ngrams as nltk_ngrams

from chatbot.preprocessing.regex_cleaner import PLACEHOLDER_RE

logger = logging.getLogger(__name__)

DEFAULT_REGEXP_PATTERN = r"\w+|[^\w\s]"
_SPLIT_RE = re.compile(f"({PLACEHOLDER_RE.pattern})")

T = TypeVar("T")


def _protected(text: str, tokenize) -> list[str]:  # noqa: ANN001 - callable str -> list[str]
    out: list[str] = []
    for piece in _SPLIT_RE.split(text):
        if not piece or piece.isspace():
            continue
        if PLACEHOLDER_RE.fullmatch(piece):
            out.append(piece)
        else:
            out.extend(tokenize(piece))
    return out


def word_tokens(text: str) -> list[str]:
    """NLTK Treebank-style word tokens (``nltk.word_tokenize``); placeholders kept whole.

    Note: Treebank tokenization splits contractions ("can't" -> "ca", "n't");
    :func:`chatbot.preprocessing.normalizer.normalize_tokens` expands them.
    """
    if not text:
        return []
    return _protected(text, word_tokenize)


def sentences(text: str) -> list[str]:
    """Sentence segmentation with the Punkt model (``nltk.sent_tokenize``)."""
    if not text or not text.strip():
        return []
    return [s.strip() for s in sent_tokenize(text) if s.strip()]


def ngrams(tokens: Sequence[T], n: int) -> list[tuple[T, ...]]:
    """All contiguous n-grams of ``tokens`` (``nltk.util.ngrams``)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return list(nltk_ngrams(list(tokens), n))


@lru_cache(maxsize=16)
def _regexp_tokenizer(pattern: str) -> RegexpTokenizer:
    return RegexpTokenizer(pattern)


def regexp_tokens(text: str, pattern: str = DEFAULT_REGEXP_PATTERN) -> list[str]:
    """Tokens matching ``pattern`` (``nltk.RegexpTokenizer``); placeholders kept whole."""
    if not text:
        return []
    return _protected(text, _regexp_tokenizer(pattern).tokenize)
