import pytest
from langchain_core.documents import Document

from rag_pdf import Config
from rag_pdf.chunker import SectionChunker, find_captions, strip_header
from rag_pdf.loader import PDFLoader

from .conftest import build_pdf


class TestPDFLoader:
    def test_loads_one_document_per_page(self, tmp_path):
        pdf = build_pdf(tmp_path / "doc.pdf", ["Hello first page", "Second page text"])
        docs = PDFLoader().load(str(pdf))
        assert [d.metadata["page"] for d in docs] == [0, 1]
        assert "Hello first page" in docs[0].page_content
        assert docs[0].metadata["has_table"] is False

    def test_skips_blank_pages(self, tmp_path):
        pdf = build_pdf(tmp_path / "doc.pdf", ["Text", "", "More text"])
        assert [d.metadata["page"] for d in PDFLoader().load(str(pdf))] == [0, 2]

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            PDFLoader().load(str(tmp_path / "nope.pdf"))

    def test_normalize_collapses_spaces(self):
        assert PDFLoader._normalize("a \t\xa0 b") == "a b"

    def test_table_to_markdown(self):
        table = [["Year", "Revenue"], ["2025", "94,827"], ["2024", None]]
        assert PDFLoader._table_to_markdown(table) == (
            "| Year | Revenue |\n|---|---|\n| 2025 | 94,827 |\n| 2024 |"
        )

    def test_table_cleanup_merges_dollar_signs_and_drops_empty_cells(self):
        # the shape pdfplumber produces for SEC financial tables
        table = [
            ["United States", "", "$", "47,627", "", "$", "47,725", None],
            ["China", "", "20,962", None, "", "20,944", None, ""],
        ]
        assert PDFLoader._table_to_markdown(table) == (
            "| United States | $47,627 | $47,725 |\n|---|---|---|\n| China | 20,962 | 20,944 |"
        )

    @pytest.mark.parametrize("table", [None, [], [["header only"]], [["a"], [None, ""]]])
    def test_table_without_rows_is_dropped(self, table):
        assert PDFLoader._table_to_markdown(table) == ""


class TestSectionChunker:
    def test_splits_at_item_headings(self):
        page = Document(
            page_content="Intro text\nITEM 1. Business\nWe sell cars.\n"
            "Item 1A. Risk Factors\nRisks.",
            metadata={"page": 7},
        )
        chunks = SectionChunker(Config(_env_file=None)).chunk([page])
        assert [c.page_content.split("\n")[0] for c in chunks] == [
            "Intro text",
            "ITEM 1. Business",
            "Item 1A. Risk Factors",
        ]
        assert all(c.metadata["page"] == 7 for c in chunks)

    def test_heading_must_start_a_line(self):
        page = Document(page_content="See ITEM 1. Business for details.", metadata={"page": 0})
        assert len(SectionChunker(Config(_env_file=None)).chunk([page])) == 1

    def test_long_sections_split_by_size_with_sequential_ids(self):
        cfg = Config(_env_file=None, chunk_size=100, chunk_overlap=10)
        pages = [Document(page_content="word " * 100, metadata={"page": p}) for p in range(2)]
        chunks = SectionChunker(cfg).chunk(pages)
        assert len(chunks) > 2
        assert all(len(c.page_content) <= 100 for c in chunks)
        assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))

    def test_metadata_is_copied_not_shared(self):
        page = Document(page_content="ITEM 1. A\nx\nITEM 2. B\ny", metadata={"page": 0})
        chunks = SectionChunker(Config(_env_file=None)).chunk([page])
        chunks[0].metadata["page"] = 99
        assert chunks[1].metadata["page"] == 0
        assert page.metadata == {"page": 0}


class TestSectionHeaders:
    PAGES = (
        "ITEM 8. Financial Statements\nIntro.\nNote 16 – Segment Reporting\nSegments text.",
        "United States $ 47,627\nChina 20,962",
        "Note 17 – Subsequent Events\nNothing to report.",
    )

    def _chunks(self, headers: bool = True) -> list[Document]:
        pages = [Document(page_content=t, metadata={"page": i}) for i, t in enumerate(self.PAGES)]
        cfg = Config(_env_file=None, section_headers=headers, chunk_size=60, chunk_overlap=0)
        return SectionChunker(cfg).chunk(pages)

    def _page(self, chunks: list[Document], page: int) -> list[Document]:
        return [c for c in chunks if c.metadata["page"] == page]

    def test_heading_is_carried_to_the_next_page(self):
        first = self._page(self._chunks(), 1)[0]
        assert first.page_content.startswith("[Note 16 – Segment Reporting]\nUnited States")
        assert first.metadata["section"] == "Note 16 – Segment Reporting"

    def test_new_heading_takes_over(self):
        assert all("Note 16" not in c.page_content for c in self._page(self._chunks(), 2))

    def test_chunk_that_starts_with_its_heading_is_not_prefixed_twice(self):
        first = self._chunks()[0]
        assert first.page_content.startswith("ITEM 8. Financial Statements")
        assert "section" not in first.metadata

    def test_can_be_disabled(self):
        assert all("section" not in c.metadata for c in self._chunks(headers=False))

    def test_strip_header(self):
        first = self._page(self._chunks(), 1)[0]
        assert strip_header(first).startswith("United States")
        tables = Document(page_content="[TABLES ON THIS PAGE]\n| a |", metadata={})
        assert strip_header(tables) == tables.page_content

    def test_long_lines_are_not_used_as_headings(self):
        page = Document(page_content="Note 3 - " + "x" * 200 + "\nbody", metadata={"page": 0})
        cfg = Config(_env_file=None, chunk_size=100, chunk_overlap=0)
        assert all("section" not in c.metadata for c in SectionChunker(cfg).chunk([page]))


class TestFindCaptions:
    def test_single_line_caption(self):
        text = "Intro.\nThe following table presents revenues by area (in millions):\nUS $ 1"
        [(start, caption)] = find_captions(text)
        assert caption == "The following table presents revenues by area (in millions):"
        assert text[start:].startswith("The following")

    def test_wrapped_caption_is_joined(self):
        text = (
            "Our income before taxes for the years ended December 31, 2025, 2024 and\n"
            "2023 consisted of the following (in millions):\nDomestic $ 1"
        )
        assert find_captions(text)[0][1] == (
            "Our income before taxes for the years ended December 31, 2025, 2024 and "
            "2023 consisted of the following (in millions):"
        )

    def test_wrapped_caption_starts_after_the_previous_sentence(self):
        text = "Prices fell. Our inventory\nconsisted of the following (in millions):\nRaw $ 1"
        assert find_captions(text)[0][1] == (
            "Our inventory consisted of the following (in millions):"
        )

    def test_rows_of_the_previous_table_are_not_included(self):
        text = "Total $ 94,827\nThe following table presents long-lived assets (in millions):"
        assert find_captions(text)[0][1].startswith("The following table")

    def test_statement_title_above_units_line(self):
        text = (
            "Tesla, Inc.\nConsolidated Balance Sheets\n(in millions, except per share data)\nCash 1"
        )
        [(start, caption)] = find_captions(text)
        assert caption == "Consolidated Balance Sheets (in millions, except per share data)"
        assert text[start:].startswith("Consolidated")

    def test_captions_are_in_order_of_position(self):
        text = (
            "Statements of Cash Flows\n(in millions)\nNet income 1\n"
            "Cash consisted of the following (in millions):\nBank 1"
        )
        assert [c for _, c in find_captions(text)] == [
            "Statements of Cash Flows (in millions)",
            "Cash consisted of the following (in millions):",
        ]

    def test_lines_without_a_colon_are_not_captions(self):
        assert find_captions("Revenue grew as follows in most regions.\nUS $ 1") == []


class TestTableCaptions:
    CAPTION = "The following table presents revenues by geographic area (in millions):"
    PAGE = (
        "Note 16 - Segments\n" + CAPTION + "\n"
        "United States $ 47,627\nChina 20,962\nOther international 26,238\nTotal $ 94,827\n"
        "Note 17 - Subsequent Events\nNothing to report after the end of the year."
    )

    def _chunks(self, **overrides) -> list[Document]:
        cfg = Config(_env_file=None, chunk_size=80, chunk_overlap=0, **overrides)
        return SectionChunker(cfg).chunk([Document(page_content=self.PAGE, metadata={"page": 0})])

    def _containing(self, chunks: list[Document], text: str) -> Document:
        return next(c for c in chunks if text in strip_header(c))

    def test_chunk_starting_inside_a_table_gets_its_caption(self):
        rows = self._containing(self._chunks(), "United States")
        assert rows.page_content.startswith(f"[Note 16 - Segments | {self.CAPTION}]\nUnited States")
        assert rows.metadata["caption"] == self.CAPTION
        assert strip_header(rows).startswith("United States")

    def test_chunk_that_contains_the_caption_is_not_prefixed_with_it(self):
        own = self._containing(self._chunks(), "The following table")
        assert "caption" not in own.metadata

    def test_caption_stops_at_the_next_heading(self):
        after = self._containing(self._chunks(), "Nothing to report")
        assert "caption" not in after.metadata

    def test_caption_is_not_carried_too_far(self, monkeypatch):
        monkeypatch.setattr("rag_pdf.chunker.CAPTION_REACH", 10)
        rows = self._containing(self._chunks(), "United States")
        assert "caption" not in rows.metadata

    def test_caption_without_section_header(self):
        rows = self._containing(self._chunks(section_headers=False), "United States")
        assert rows.page_content.startswith(f"[{self.CAPTION}]\nUnited States")
        assert "section" not in rows.metadata

    def test_can_be_disabled(self):
        assert all("caption" not in c.metadata for c in self._chunks(table_captions=False))
