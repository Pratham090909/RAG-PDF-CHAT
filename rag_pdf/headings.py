"""Find section headings in any PDF from its layout: bold or larger-than-body text.

SEC filings are recognised by their wording ("ITEM 7.", "Note 16 – ..."; see
``chunker.py``). Other documents, such as reports, papers, manuals and standards, mark their
headings with type instead: "5.1.4 Out-of-Band Devices" set in bold, or "Introduction" in a
larger font than the body text. This module picks those lines out so the chunker can label
each chunk with the section it comes from.

A line counts as a heading when its text is set in bold or noticeably larger than the
document's body text, *and* it reads like a title: short, starting with a capital or a
section number, not a sentence or a table row. Running headers and footers repeated on many
pages are ignored.
"""

import re
from collections import Counter
from dataclasses import dataclass

MAX_HEADING_LEN = 120
MAX_HEADING_WORDS = 15
# a line this much larger than the body text is a heading even when it isn't bold
LARGER_THAN_BODY = 1.15
# text repeated on at least this share of pages (and at least 3) is a running header/footer
REPEATED_SHARE = 0.3
_BOLD_RE = re.compile(r"bold|black|heavy|semibold|demibold", re.I)
_DOT_LEADER_RE = re.compile(r"\.{4,}|(?:\. ){3,}")  # "Introduction ........ 3" in a contents page
_LETTER_RE = re.compile(r"[^\W\d_]")
_FIGURE_RE = re.compile(r"[(\-–$€£]*\d[\d,.]*[)%]*")  # 94,827  (1,204)  12.5%


@dataclass(frozen=True)
class Line:
    """A line of page text and how it is set."""

    text: str
    size: float  # font size of most of its characters
    bold: bool  # every visible character is in a bold font
    in_table: bool = False  # inside a table pdfplumber detected: a header cell, not a heading


def is_bold_font(fontname: str) -> bool:
    return bool(_BOLD_RE.search(fontname.split("+")[-1]))  # drop the "ABCDEF+" subset prefix


def line_from_chars(text: str, chars: list[dict], in_table: bool = False) -> Line:
    """A ``Line`` from pdfplumber's characters (each with ``size``, ``fontname``, ``text``)."""
    visible = [c for c in chars if str(c.get("text", "")).strip()]
    if not visible:
        return Line(text, 0.0, False, in_table)
    sizes = Counter(round(float(c["size"]), 1) for c in visible)
    return Line(
        text=text,
        size=sizes.most_common(1)[0][0],
        bold=all(is_bold_font(str(c.get("fontname", ""))) for c in visible),
        in_table=in_table,
    )


def body_size(pages: list[list[Line]]) -> float:
    """The font size most of the document's text is set in, weighted by length."""
    sizes: Counter[float] = Counter()
    for lines in pages:
        for line in lines:
            sizes[line.size] += len(line.text)
    return sizes.most_common(1)[0][0] if sizes else 0.0


def find_headings(pages: list[list[Line]]) -> list[list[str]]:
    """For each page, the text of its heading lines, in page order."""
    body = body_size(pages)
    repeated = _repeated_lines(pages)
    return [
        [
            line.text.strip()
            for line in lines
            if not line.in_table
            and _styled_as_heading(line, body)
            and _reads_as_heading(line.text)
            and _shape(line.text) not in repeated
        ]
        for lines in pages
    ]


def _styled_as_heading(line: Line, body: float) -> bool:
    return line.bold or (body > 0 and line.size >= body * LARGER_THAN_BODY)


def _reads_as_heading(text: str) -> bool:
    text = text.strip()
    if not 3 <= len(text) <= MAX_HEADING_LEN or len(text.split()) > MAX_HEADING_WORDS:
        return False
    if not (text[0].isupper() or text[0].isdigit()):
        return False
    # a heading doesn't end mid-sentence or mid-word ("Verifier-" wrapped in a table cell)
    if text[-1] in ",;-" or _DOT_LEADER_RE.search(text) or "$" in text:
        return False
    letters = len(_LETTER_RE.findall(text))
    digits = sum(ch.isdigit() for ch in text)
    # a section number may lead ("5.1.2 Look-Up Secrets"), but several figures after it
    # make a table row ("Total revenues 94,827 97,690")
    figures = sum(bool(_FIGURE_RE.fullmatch(token)) for token in text.split()[1:])
    return letters >= 3 and digits <= letters and figures < 2


def _shape(text: str) -> str:
    """Text with digits blurred, so "Page 3" and "Page 4" count as the same line."""
    return re.sub(r"\d+", "#", " ".join(text.split()).lower())


def _repeated_lines(pages: list[list[Line]]) -> set[str]:
    if len(pages) < 3:
        return set()
    seen: Counter[str] = Counter()
    for lines in pages:
        seen.update({_shape(line.text) for line in lines})
    threshold = max(3, REPEATED_SHARE * len(pages))
    return {shape for shape, count in seen.items() if count >= threshold}
