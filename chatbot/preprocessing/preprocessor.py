"""Pre-processing facade: raw message -> :class:`PreprocessedText`.

Course topic: Text Pre-Processing pipeline — regular-expression cleaning and
masking, tokenization, normalization (case folding, contractions), spelling
correction (edit distance), POS tagging, WordNet lemmatization, stop-word
removal.

Steps of :meth:`Preprocessor.process`:
    raw -> clean() -> mask_entities() -> word_tokens()                [tokens]
        -> expand contractions + lowercase                            [tokens_lower]
        -> spell correction (not proper nouns, not placeholders)       [corrected]
        -> POS tagging of the corrected tokens (original case)        [pos]
        -> lemmatization with the POS tags                            [lemmas]
        -> normalizer choice, minus stop words and punctuation        [content_tokens]

``tokens`` are the surface tokens of the masked text; ``tokens_lower``,
``corrected``, ``pos`` and ``lemmas`` are aligned with each other and may be
longer than ``tokens`` because contractions are expanded ("can't" -> "can
not"). Entities are masked before spell correction, so they are never
"corrected" (spec §14). The raw text is kept for NER and sentiment.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from chatbot.preprocessing.normalizer import (
    STEMMER_NAMES,
    build_stopwords,
    expand_contractions,
    lemmatize,
    stem,
)
from chatbot.preprocessing.regex_cleaner import clean, is_placeholder, mask_entities
from chatbot.preprocessing.spell import SpellCorrector
from chatbot.preprocessing.tokenizer import regexp_tokens, sentences, word_tokens
from chatbot.tagging.pos_service import POSService

logger = logging.getLogger(__name__)

SPELL_VOCAB_FILE = "spell_vocab.json"
_SENTENCE_END = {".", "!", "?", "..", "!!", "??", ":", ";", "``", '"', "''"}


@dataclass
class PreprocessedText:
    """Every intermediate representation of one message."""

    raw: str
    cleaned: str
    masked: str
    entity_map: dict[str, list[str]]
    tokens: list[str]                  # surface tokens (after masking)
    tokens_lower: list[str]            # lowercased, contractions expanded
    corrected: list[str]               # after spell correction (lowercase)
    pos: list[tuple[str, str]]         # (corrected token in original case, universal tag)
    lemmas: list[str]
    content_tokens: list[str]          # lemmas (or stems) minus stopwords minus punctuation
    sentences: list[str]
    n_spell_corrections: int
    text_for_classical: str            # " ".join(content_tokens)
    text_for_neural: str               # " ".join(corrected) (stopwords kept)
    corrections: list[tuple[str, str]] = field(default_factory=list)  # (before, after)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_punct(tok: str) -> bool:
    return not is_placeholder(tok) and not any(ch.isalnum() for ch in tok)


def proper_noun_mask(tokens: list[str]) -> list[bool]:
    """Capitalized, not all-caps, not sentence-initial -> treated as a proper noun.

    The universal tagset has no PROPN tag, so this casing heuristic stands in
    for the spec's "skip proper nouns" rule in spelling correction.
    """
    mask: list[bool] = []
    for i, tok in enumerate(tokens):
        sentence_initial = i == 0 or tokens[i - 1] in _SENTENCE_END
        mask.append(tok[:1].isupper() and not tok.isupper() and not sentence_initial)
    return mask


class Preprocessor:
    """Runs the pre-processing pipeline with the configured options."""

    def __init__(self, cfg: dict[str, Any] | None = None, pos_service: POSService | None = None,
                 spell_corrector: SpellCorrector | None = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        pre = cfg.get("preprocessing", {})
        self.lowercase: bool = pre.get("lowercase", True)
        self.remove_stopwords: bool = pre.get("remove_stopwords_for_classical", True)
        self.normalizer: str = pre.get("normalizer", "lemma")
        if self.normalizer not in ("lemma", "none", *STEMMER_NAMES):
            raise ValueError(f"Unknown preprocessing.normalizer {self.normalizer!r}")
        self.strip_emoji: bool = pre.get("strip_emoji", True)
        self.use_spell: bool = pre.get("spell_correction", True) and spell_corrector is not None
        self.stopwords = build_stopwords(pre.get("keep_words", []))
        self.pos_service = pos_service if pos_service is not None else POSService(cfg)
        self.spell = spell_corrector

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None = None, models_dir: Path | None = None) -> "Preprocessor":
        """Preprocessor with the saved POS tagger and spell vocabulary (if they exist)."""
        from chatbot.config import get_path, load_config

        cfg = cfg if cfg is not None else load_config()
        models_dir = models_dir or get_path("models", cfg)
        spell: SpellCorrector | None = None
        if cfg.get("preprocessing", {}).get("spell_correction", True):
            path = models_dir / SPELL_VOCAB_FILE
            if path.exists():
                spell = SpellCorrector.load(path)
            else:
                logger.warning("%s not found (run scripts/train_all.py --only spell); spelling correction off", path)
        return cls(cfg, POSService(cfg, models_dir=models_dir), spell)

    # --- pipeline ------------------------------------------------------------

    def _tokenize(self, masked: str) -> list[str]:
        try:
            return word_tokens(masked)
        except LookupError as exc:  # punkt missing -> regexp tokenizer (R6)
            logger.warning("word_tokenize unavailable (%s); using the regexp tokenizer", exc)
            return regexp_tokens(masked)

    def _sentences(self, cleaned: str) -> list[str]:
        try:
            return sentences(cleaned)
        except LookupError:
            return [cleaned] if cleaned else []

    def _lower(self, tok: str) -> str:
        return tok if is_placeholder(tok) else tok.lower()

    def _normalize_for_classical(self, lemmas: list[str], corrected: list[str]) -> list[str]:
        if self.normalizer == "lemma":
            return lemmas
        if self.normalizer == "none":
            return corrected
        return stem(corrected, self.normalizer)

    def process(self, text: str) -> PreprocessedText:
        """Run the whole pipeline on one message."""
        raw = text if isinstance(text, str) else ("" if text is None else str(text))
        cleaned = clean(raw, strip_emoji=self.strip_emoji)
        masked, entity_map = mask_entities(cleaned)
        tokens = self._tokenize(masked)
        cased = expand_contractions(tokens)
        tokens_lower = [self._lower(t) for t in cased]

        corrections: list[tuple[str, str]] = []
        if self.use_spell and self.spell is not None:
            proper = proper_noun_mask(cased)
            fixed_cased = []
            for tok, prop in zip(cased, proper):
                new = self.spell.correct_token(tok, is_proper=prop)
                if new != tok:
                    corrections.append((tok, new))
                fixed_cased.append(new)
        else:
            fixed_cased = list(cased)
        corrected = [self._lower(t) for t in fixed_cased]

        pos = self.pos_service.tag(fixed_cased)
        lemmas = lemmatize(corrected, [t for _, t in pos])
        content = [t for t in self._normalize_for_classical(lemmas, corrected) if not _is_punct(t)]
        if self.remove_stopwords:
            content = [t for t in content if is_placeholder(t) or t not in self.stopwords]

        neural = corrected if self.lowercase else fixed_cased
        return PreprocessedText(
            raw=raw,
            cleaned=cleaned,
            masked=masked,
            entity_map=entity_map,
            tokens=tokens,
            tokens_lower=tokens_lower,
            corrected=corrected,
            pos=pos,
            lemmas=lemmas,
            content_tokens=content,
            sentences=self._sentences(cleaned),
            n_spell_corrections=len(corrections),
            text_for_classical=" ".join(content),
            text_for_neural=" ".join(neural),
            corrections=corrections,
        )

    def process_many(self, texts: Iterable[str]) -> list[PreprocessedText]:
        return [self.process(t) for t in texts]
