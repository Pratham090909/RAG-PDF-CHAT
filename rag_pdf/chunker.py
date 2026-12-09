"""Chunking: split pages at 'ITEM n.' headings first (SEC filings), then by size.

With ``section_headers`` on, every chunk is prefixed with the heading it falls under
(``[Note 16 – Segment Reporting ...]``), carried across page breaks. A chunk cut from
the middle of a section then still says what it is about, which helps both keyword
search and the reranker.

With ``table_captions`` on, a chunk that starts inside a table also gets the sentence
that introduced the table ("The following table presents revenues by geographic area
... (in millions):"). Otherwise a chunk holding only the rows "United States $ 47,627"
never says what the figures are.
"""

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Config

HEADER_PREFIX = "["
HEADER_SEPARATOR = " | "
MAX_HEADING_LEN = 120
MAX_CAPTION_LEN = 300
# A caption is carried into chunks that start at most this many characters after it:
# about one page, the length of a financial statement.
CAPTION_REACH = 4000
# Bump when chunking output changes, so indexes cached by older code are rebuilt.
CHUNKER_VERSION = 3

# A line that introduces a table: "... consisted of the following (in millions):"
_CAPTION_LINE_RE = re.compile(
    r"^.*\b(?:following|as follows|in millions|in thousands|in billions)\b.*:[ \t]*$",
    re.M | re.I,
)
# A statement title above its units: "Consolidated Balance Sheets\n(in millions, ...)"
_TITLE_RE = re.compile(
    r"^([^\n]{3,120})\n(\((?:dollars )?in (?:millions|thousands|billions)[^)\n]*\))[ \t]*$",
    re.M | re.I,
)
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")


def find_captions(text: str) -> list[tuple[int, str]]:
    """(start, caption) for each table caption in ``text``, in order of position.

    Two forms are recognised. A sentence that ends with a colon: captions often wrap
    ("... for the years ended December 31, 2025, 2024 and\\n2023 consisted of the
    following (in millions):"), and while a line starts in lowercase or with a digit it
    continues the line above, so up to two lines above are included, from the start of
    their last sentence. And a title above a units line, as financial statements have:
    "Consolidated Balance Sheets\\n(in millions, except per share data)".
    """
    found = [(m.start(), f"{m.group(1).strip()} {m.group(2)}") for m in _TITLE_RE.finditer(text)]
    for m in _CAPTION_LINE_RE.finditer(text):
        start = m.start()
        for _ in range(2):
            if start == 0 or not _continues_sentence(text[start]):
                break
            line_start = text.rfind("\n", 0, start - 1) + 1
            ends = list(_SENTENCE_END_RE.finditer(text, line_start, start - 1))
            start = ends[-1].end() if ends else line_start
            if ends:
                break
        sentence = " ".join(text[start : m.end()].split())
        if 10 <= len(sentence) <= MAX_CAPTION_LEN:
            found.append((start, sentence))
    return sorted(found)


def _continues_sentence(first_char: str) -> bool:
    return first_char.islower() or first_char.isdigit() or first_char in "(,;"


class SectionChunker:
    # Splits just before a line that starts with "ITEM 4." etc. Does nothing on other PDFs.
    ITEM_RE = re.compile(r"(?=^ITEM\s+\d+[A-C]?\.)", re.M | re.I)
    # Lines that open a section: "ITEM 7. Management's Discussion..." or "Note 16 – Segment..."
    HEADING_RE = re.compile(r"^(?:ITEM\s+\d+[A-C]?\.|Note\s+\d+\s*[–—-]\s*\S).*$", re.M | re.I)

    def __init__(self, config: Config):
        self._headers = config.section_headers
        self._captions = config.table_captions
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

    def chunk(self, pages: list[Document]) -> list[Document]:
        chunks: list[Document] = []
        heading: str | None = None  # carried from page to page
        for page in pages:
            for part in self.ITEM_RE.split(page.page_content):
                part = part.strip()
                if not part:
                    continue
                marks = [
                    (m.start(), m.group(0).strip())
                    for m in self.HEADING_RE.finditer(part)
                    if len(m.group(0).strip()) <= MAX_HEADING_LEN
                ]
                captions = find_captions(part) if self._captions else []
                cursor = 0
                for piece in self._splitter.split_text(part):
                    found = part.find(piece, cursor)
                    start = found if found >= 0 else cursor
                    cursor = start
                    section = next((h for pos, h in reversed(marks) if pos <= start), heading)
                    caption = _caption_for(start, captions, marks)
                    chunks.append(self._make_chunk(piece, section, caption, page.metadata))
                if marks:
                    heading = marks[-1][1]

        for chunk_id, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = chunk_id
        return chunks

    def _make_chunk(
        self, text: str, section: str | None, caption: str | None, page_meta: dict
    ) -> Document:
        metadata = dict(page_meta)
        parts = []
        if self._headers and section and not text.startswith(section):
            metadata["section"] = section
            parts.append(section)
        if caption:
            metadata["caption"] = caption
            parts.append(caption)
        if parts:
            text = f"{HEADER_PREFIX}{HEADER_SEPARATOR.join(parts)}]\n{text}"
        return Document(page_content=text, metadata=metadata)


def _caption_for(
    start: int, captions: list[tuple[int, str]], marks: list[tuple[int, str]]
) -> str | None:
    """Caption for a chunk starting at ``start``: the last caption before it, unless it is
    too far back or a heading comes in between. A caption inside the chunk is not used:
    the chunk already contains it."""
    before = [(pos, text) for pos, text in captions if pos < start]
    if not before:
        return None
    pos, text = before[-1]
    if start - pos > CAPTION_REACH or any(pos < h <= start for h, _ in marks):
        return None
    return text


def strip_header(chunk: Document) -> str:
    """The chunk text without the ``[section | caption]`` line ``SectionChunker`` may add."""
    if "section" in chunk.metadata or "caption" in chunk.metadata:
        return chunk.page_content.split("\n", 1)[-1]
    return chunk.page_content
