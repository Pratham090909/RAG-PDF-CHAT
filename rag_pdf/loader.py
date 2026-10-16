"""PDF loading: one Document per page, with tables appended as markdown."""

import re
from pathlib import Path
from typing import List

import pdfplumber
from langchain_core.documents import Document


class PDFLoader:
    """Reads a PDF into page-level Documents. `metadata["page"]` is the 0-based page index."""

    def load(self, path: str) -> List[Document]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

        documents = []
        with pdfplumber.open(path) as pdf:
            for page_number, page in enumerate(pdf.pages):
                text = self._normalize(page.extract_text() or "")
                tables = [self._table_to_markdown(t) for t in page.extract_tables()]
                tables = [t for t in tables if t]

                if tables:
                    text += "\n\n[TABLES ON THIS PAGE]\n\n" + "\n\n".join(tables)
                if text.strip():
                    documents.append(Document(
                        page_content=text,
                        metadata={"page": page_number, "has_table": bool(tables)},
                    ))
        return documents

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"[ \t\xa0]+", " ", text)

    @staticmethod
    def _table_to_markdown(table) -> str:
        if not table or len(table) < 2:
            return ""

        def cell(value) -> str:
            return str(value).replace("\n", " ") if value else ""

        header, rows = table[0], table[1:]
        lines = ["| " + " | ".join(cell(c) for c in header) + " |",
                 "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
        return "\n".join(lines)
