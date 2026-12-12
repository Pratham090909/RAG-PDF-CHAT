"""PDF loading: one Document per page, optionally with tables appended as markdown, and
the page's section headings found from its layout."""

import re
from pathlib import Path
from typing import Literal

import pdfplumber
from langchain_core.documents import Document
from pdfplumber.page import Page

from .headings import Line, find_headings, line_from_chars

TableMode = Literal["text", "both"]


class PDFLoader:
    """Reads a PDF into page-level Documents. ``metadata["page"]`` is the 0-based page index.

    ``table_mode="text"`` keeps tables only as they appear in the page text, which for
    financial filings keeps column headers (years) and captions next to the figures.
    ``"both"`` also appends each table as markdown.
    """

    def __init__(self, table_mode: TableMode = "text", detect_headings: bool = True):
        self._table_mode = table_mode
        self._detect_headings = detect_headings

    def load(self, path: str) -> list[Document]:
        """With ``detect_headings``, ``metadata["headings"]`` lists the page's heading lines
        found from the layout (see ``headings.py``), for the chunker's section labels."""
        if not Path(path).is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

        documents: list[Document] = []
        page_lines: list[list[Line]] = []
        with pdfplumber.open(path) as pdf:
            for page_number, page in enumerate(pdf.pages):
                tables = page.find_tables()
                text = self._normalize(page.extract_text() or "")
                if self._detect_headings:
                    page_lines.append(self._lines(page, [t.bbox for t in tables]))
                if self._table_mode == "both":
                    markdown = [
                        md for md in (self._table_to_markdown(t.extract()) for t in tables) if md
                    ]
                    if markdown:
                        text += "\n\n[TABLES ON THIS PAGE]\n\n" + "\n\n".join(markdown)
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"page": page_number, "has_table": bool(tables)},
                        )
                    )
        if self._detect_headings:
            headings = find_headings(page_lines)
            for doc in documents:
                doc.metadata["headings"] = headings[doc.metadata["page"]]
        return documents

    @classmethod
    def _lines(cls, page: Page, table_boxes: list[tuple[float, float, float, float]]) -> list[Line]:
        lines = []
        for line in page.extract_text_lines(return_chars=True):
            mid_x, mid_y = (line["x0"] + line["x1"]) / 2, (line["top"] + line["bottom"]) / 2
            in_table = any(
                x0 <= mid_x <= x1 and top <= mid_y <= bottom for x0, top, x1, bottom in table_boxes
            )
            lines.append(line_from_chars(cls._normalize(line["text"]), line["chars"], in_table))
        return lines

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
