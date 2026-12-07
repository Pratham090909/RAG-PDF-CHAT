"""PDF loading: one Document per page, optionally with tables appended as markdown."""

import re
from pathlib import Path
from typing import Literal

import pdfplumber
from langchain_core.documents import Document

TableMode = Literal["text", "both"]


class PDFLoader:
    """Reads a PDF into page-level Documents. ``metadata["page"]`` is the 0-based page index.

    ``table_mode="text"`` keeps tables only as they appear in the page text, which for
    financial filings keeps column headers (years) and captions next to the figures.
    ``"both"`` also appends each table as markdown.
    """

    def __init__(self, table_mode: TableMode = "text"):
        self._table_mode = table_mode

    def load(self, path: str) -> list[Document]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

        documents = []
        with pdfplumber.open(path) as pdf:
            for page_number, page in enumerate(pdf.pages):
                text = self._normalize(page.extract_text() or "")
                raw_tables = page.extract_tables()
                if self._table_mode == "both":
                    tables = [t for t in map(self._table_to_markdown, raw_tables) if t]
                    if tables:
                        text += "\n\n[TABLES ON THIS PAGE]\n\n" + "\n\n".join(tables)
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"page": page_number, "has_table": bool(raw_tables)},
                        )
                    )
        return documents

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"[ \t\xa0]+", " ", text)

    @staticmethod
    def _clean_row(row: list[str | None]) -> list[str]:
        """Drop empty cells and join a lone "$" cell onto the number after it."""
        cells: list[str] = []
        pending = ""
        for value in row:
            cell = str(value).replace("\n", " ").strip() if value else ""
            if not cell:
                continue
            if cell == "$":
                pending = "$"
                continue
            cells.append(pending + cell)
            pending = ""
        return cells

    @classmethod
    def _table_to_markdown(cls, table: list[list[str | None]] | None) -> str:
        if not table or len(table) < 2:
            return ""
        rows = [r for r in (cls._clean_row(row) for row in table) if r]
        if len(rows) < 2:
            return ""
        width = max(len(r) for r in rows)
        lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
        lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        return "\n".join(lines)
