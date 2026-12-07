"""Chunking: split pages at 'ITEM n.' headings first (SEC filings), then by size.

With ``section_headers`` on, every chunk is prefixed with the heading it falls under
(``[Note 16 – Segment Reporting ...]``), carried across page breaks. A chunk cut from
the middle of a section then still says what it is about, which helps both keyword
search and the reranker.
"""

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Config

HEADER_PREFIX = "["
MAX_HEADING_LEN = 120


class SectionChunker:
    # Splits just before a line that starts with "ITEM 4." etc. Does nothing on other PDFs.
    ITEM_RE = re.compile(r"(?=^ITEM\s+\d+[A-C]?\.)", re.M | re.I)
    # Lines that open a section: "ITEM 7. Management's Discussion..." or "Note 16 – Segment..."
    HEADING_RE = re.compile(r"^(?:ITEM\s+\d+[A-C]?\.|Note\s+\d+\s*[–—-]\s*\S).*$", re.M | re.I)

    def __init__(self, config: Config):
        self._headers = config.section_headers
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
                cursor = 0
                for piece in self._splitter.split_text(part):
                    found = part.find(piece, cursor)
                    start = found if found >= 0 else cursor
                    cursor = start
                    section = next((h for pos, h in reversed(marks) if pos <= start), heading)
                    chunks.append(self._make_chunk(piece, section, page.metadata))
                if marks:
                    heading = marks[-1][1]

        for chunk_id, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = chunk_id
        return chunks

    def _make_chunk(self, text: str, section: str | None, page_meta: dict) -> Document:
        metadata = dict(page_meta)
        if self._headers and section and not text.startswith(section):
            metadata["section"] = section
            text = f"{HEADER_PREFIX}{section}]\n{text}"
        return Document(page_content=text, metadata=metadata)


def strip_header(chunk: Document) -> str:
    """The chunk text without the ``[section]`` line that ``SectionChunker`` may add."""
    if "section" in chunk.metadata:
        return chunk.page_content.split("\n", 1)[-1]
    return chunk.page_content
