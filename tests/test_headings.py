"""Section headings for any PDF: found from the layout (bold or larger lines)."""

import pytest
from langchain_core.documents import Document

from rag_pdf import Config
from rag_pdf.chunker import SectionChunker, _Outline
from rag_pdf.headings import Line, body_size, find_headings, is_bold_font, line_from_chars
from rag_pdf.loader import PDFLoader

from .conftest import build_styled_pdf

BODY = "Verifiers should allow long passwords so people can use passphrases."


def body(text: str = BODY) -> Line:
    return Line(text, 10.0, False)


def bold(text: str) -> Line:
    return Line(text, 10.0, True)


class TestLineStyle:
    @pytest.mark.parametrize(
        ("font", "expected"),
        [
            ("Helvetica-Bold", True),
            ("ABCDEF+Arial-BoldMT", True),
            ("TimesNewRomanPS-BoldItalicMT", True),
            ("QBIBAA+DejaVuSerif-Bold", True),
            ("Calibri-Semibold", True),
            ("Helvetica", False),
            ("TimesNewRomanPS-ItalicMT", False),
            ("BOLDFACE+Helvetica", False),  # only the subset prefix says bold
        ],
    )
    def test_bold_font_names(self, font, expected):
        assert is_bold_font(font) is expected

    def test_line_from_chars_ignores_spaces_and_takes_the_common_size(self):
        chars = [
            {"text": "A", "size": 14.0, "fontname": "X+Arial-BoldMT"},
            {"text": " ", "size": 9.0, "fontname": "X+ArialMT"},  # a regular-font space
            {"text": "b", "size": 14.0, "fontname": "X+Arial-BoldMT"},
            {"text": "c", "size": 13.96, "fontname": "X+Arial-BoldMT"},
        ]
        assert line_from_chars("A bc", chars) == Line("A bc", 14.0, True)

    def test_body_size_is_weighted_by_text_length(self):
        pages = [[Line("Big title", 20, True), body("x" * 200)], [Line("small print", 7, False)]]
        assert body_size(pages) == 10.0


class TestFindHeadings:
    def test_bold_and_larger_lines_are_headings(self):
        pages = [[Line("Introduction", 16, False), body(), bold("2.1 Scope"), body()]]
        assert find_headings(pages) == [["Introduction", "2.1 Scope"]]

    def test_slightly_larger_text_is_not_a_heading(self):
        assert find_headings([[Line("Slightly Larger", 10.5, False), body()]]) == [[]]

    @pytest.mark.parametrize(
        "text",
        [
            "Total revenues 94,827 97,690",  # a bold table row: mostly figures
            "$ 1,204",
            "Introduction ........................ 3",  # contents page
            "and the verifier SHALL",  # starts in lower case: part of a sentence
            "Verifier-",  # a word broken across lines
            "Revenue, net of returns,",
            "Ab",
            "A heading that goes on and on for far too many words to be a real heading",
        ],
    )
    def test_text_that_does_not_read_as_a_title(self, text):
        assert find_headings([[bold(text), body()]]) == [[]]

    def test_lines_inside_tables_are_not_headings(self):
        header_cell = Line("Requirement", 10, True, in_table=True)
        assert find_headings([[header_cell, body()]]) == [[]]

    def test_running_headers_repeated_on_many_pages_are_ignored(self):
        pages = [[bold("NIST SP 800-63B"), bold(f"Page {n}"), body()] for n in range(1, 6)]
        pages[2].insert(1, bold("5 Authenticators"))
        found = find_headings(pages)
        assert found[2] == ["5 Authenticators"]
        assert found[0] == []

    def test_empty_document(self):
        assert find_headings([]) == []
        assert find_headings([[]]) == [[]]


class TestLoaderHeadings:
    def test_headings_are_found_from_the_layout(self, tmp_path):
        pdf = build_styled_pdf(
            tmp_path / "manual.pdf",
            [
                [("Installation Guide", 20, False), (BODY, 10, False), (BODY, 10, False)],
                [("3.2 Configuring the Server", 10, True), (BODY, 10, False), (BODY, 10, False)],
            ],
        )
        docs = PDFLoader().load(str(pdf))
        assert [d.metadata["headings"] for d in docs] == [
            ["Installation Guide"],
            ["3.2 Configuring the Server"],
        ]

    def test_can_be_turned_off(self, tmp_path):
        pdf = build_styled_pdf(tmp_path / "a.pdf", [[("Title", 20, True), (BODY, 10, False)]])
        assert "headings" not in PDFLoader(detect_headings=False).load(str(pdf))[0].metadata


def page(text: str, number: int, headings: list[str]) -> Document:
    return Document(page_content=text, metadata={"page": number, "headings": headings})


class TestChunkerWithLayoutHeadings:
    CFG = Config(_env_file=None, chunk_size=80, chunk_overlap=0)

    def test_chunks_are_labelled_with_layout_headings(self):
        pages = [
            page("5.1 Passwords\nThey must be long.", 0, ["5.1 Passwords"]),
            page("More about length limits and other password rules.", 1, []),
        ]
        chunks = SectionChunker(self.CFG).chunk(pages)
        assert chunks[-1].metadata["section"] == "5.1 Passwords"
        assert chunks[-1].page_content.startswith("[5.1 Passwords]\nMore about")

    def test_heading_must_be_a_whole_line(self):
        pages = [page("Rules for Passwords are below.\nThey must be long.", 0, ["Passwords"])]
        assert all("section" not in c.metadata for c in SectionChunker(self.CFG).chunk(pages))

    def test_heading_list_is_not_copied_into_chunks(self):
        chunks = SectionChunker(self.CFG).chunk([page("Intro\ntext", 0, ["Intro"])])
        assert all("headings" not in c.metadata for c in chunks)

    def test_sec_filings_keep_their_wording_based_headings(self):
        # in a 10-K the bold lines are mostly table labels; layout headings are ignored
        text = (
            "Note 1 – Overview\nText.\nNote 2 – Revenue\nRevenues\nMore text.\n"
            "Note 3 – Leases\nLease text."
        )
        chunks = SectionChunker(Config(_env_file=None, chunk_size=30, chunk_overlap=0)).chunk(
            [page(text, 0, ["Revenues"])]
        )
        assert "Revenues" not in {c.metadata.get("section") for c in chunks}
        assert "Note 2 – Revenue" in {c.metadata.get("section") for c in chunks}

    def test_numbered_headings_are_labelled_with_their_parent(self):
        pages = [
            page("5.1.1 Memorized Secrets\nIntro text.", 0, ["5.1.1 Memorized Secrets"]),
            page(
                "5.1.1.2 Verifiers\nVerifiers SHALL check length.\nMore rules follow here.",
                1,
                ["5.1.1.2 Verifiers"],
            ),
            page("Further rules that continue on this page.", 2, []),
        ]
        chunks = SectionChunker(self.CFG).chunk(pages)
        assert chunks[-1].metadata["section"] == "5.1.1 Memorized Secrets > 5.1.1.2 Verifiers"


class TestOutline:
    def test_paths_follow_the_numbering(self):
        outline = _Outline()
        assert outline.label("5 Authenticators") == "5 Authenticators"
        assert outline.label("5.1 Types") == "5 Authenticators > 5.1 Types"
        assert outline.label("5.1.1 Secrets") == "5.1 Types > 5.1.1 Secrets"  # two levels
        assert outline.label("5.2 Rules") == "5 Authenticators > 5.2 Rules"
        assert outline.label("6. Sessions") == "6. Sessions"

    def test_unnumbered_headings_stand_alone(self):
        outline = _Outline()
        outline.label("2 Introduction")
        assert outline.label("Privacy Requirements") == "Privacy Requirements"
        assert outline.label("2.1 Scope") == "2 Introduction > 2.1 Scope"

    def test_a_repeated_heading_is_not_nested_in_itself(self):
        outline = _Outline()
        outline.label("3 Definitions")
        assert outline.label("3 Definitions") == "3 Definitions"
