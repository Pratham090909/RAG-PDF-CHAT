"""Chunking: split pages at 'ITEM n.' headings first (SEC filings), then by size."""

import re
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Config


class SectionChunker:
    # Splits just before a line that starts with "ITEM 4." etc. Does nothing on other PDFs.
    ITEM_RE = re.compile(r"(?=^ITEM\s+\d+[A-C]?\.)", re.M | re.I)

    def __init__(self, config: Config):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

    def chunk(self, pages: List[Document]) -> List[Document]:
        sections = []
        for page in pages:
            for part in self.ITEM_RE.split(page.page_content):
                if part.strip():
                    sections.append(Document(page_content=part.strip(),
                                             metadata=dict(page.metadata)))

        chunks = self._splitter.split_documents(sections)
        for chunk_id, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = chunk_id
        return chunks
