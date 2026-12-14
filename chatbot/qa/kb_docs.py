"""Knowledge-base documents: loading, paragraph ids and sentence splitting.

Course topic: Question Answering — the passage collection for passage
retrieval (spec §6.7; used by ``qa/kb_index.py`` in P6).

Format of ``data/kb/<doc_id>.txt``: the first line is the title, then
paragraphs separated by a blank line. Paragraphs are numbered from 1 and get
the id ``"<doc_id>#<n>"`` (e.g. ``"refund_policy#2"``). Sentences are split
with NLTK ``sent_tokenize`` so the eval file's ``answer_sentence`` can be
matched exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_BLANK_LINE_RE = re.compile(r"\n\s*\n")
_WORD_RE = re.compile(r"\b\w[\w'-]*\b")


@dataclass(frozen=True)
class KBParagraph:
    """One retrievable passage."""

    paragraph_id: str   # "<doc_id>#<n>"
    doc_id: str
    title: str
    index: int          # 1-based
    text: str


@dataclass(frozen=True)
class KBDocument:
    doc_id: str
    title: str
    paragraphs: list[KBParagraph]

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.paragraphs)

    @property
    def n_words(self) -> int:
        return count_words(self.title + " " + self.text)


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def parse_kb_text(doc_id: str, raw: str) -> KBDocument:
    """Split a KB file into title + numbered paragraphs (line breaks inside a paragraph are joined)."""
    raw = raw.replace("\r\n", "\n").strip()
    title, _, body = raw.partition("\n")
    blocks = [" ".join(b.split()) for b in _BLANK_LINE_RE.split(body.strip()) if b.strip()]
    paragraphs = [KBParagraph(f"{doc_id}#{i}", doc_id, title.strip(), i, text) for i, text in enumerate(blocks, start=1)]
    return KBDocument(doc_id, title.strip(), paragraphs)


def load_kb(kb_dir: str | Path | None = None) -> dict[str, KBDocument]:
    """All ``*.txt`` documents of the KB folder, keyed by doc id (file stem)."""
    if kb_dir is None:
        from chatbot.config import get_path

        kb_dir = get_path("kb")
    docs = {}
    for path in sorted(Path(kb_dir).glob("*.txt")):
        docs[path.stem] = parse_kb_text(path.stem, path.read_text(encoding="utf-8"))
    return docs


def all_paragraphs(docs: dict[str, KBDocument]) -> dict[str, KBParagraph]:
    return {p.paragraph_id: p for d in docs.values() for p in d.paragraphs}


def split_sentences(text: str) -> list[str]:
    """NLTK sentence tokenizer (falls back to a regex split if punkt is missing)."""
    try:
        from nltk import sent_tokenize

        return sent_tokenize(text)
    except LookupError:
        return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
