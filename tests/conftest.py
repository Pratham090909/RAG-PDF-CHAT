"""Shared fixtures. Fakes replace the embedding model, reranker and LLM so the suite
runs offline in seconds, with no model downloads and no API key."""

import hashlib
import math
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_pdf import Config, RAGPipeline
from rag_pdf.retriever import Reranker

DIM = 256


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HashEmbeddings(Embeddings):
    """Bag-of-words hashed into a fixed vector: texts sharing words end up close."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for w in _words(text):
            vec[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class OverlapScorer:
    """Stands in for the cross-encoder: score = number of shared words."""

    def predict(self, pairs: list[list[str]]) -> list[float]:
        return [float(len(set(_words(q)) & set(_words(p)))) for q, p in pairs]


class FakeLLM:
    """Records every prompt and answers via a routing function."""

    def __init__(self, respond: Callable[[str], str] | None = None):
        self.prompts: list[str] = []
        self._respond = respond or self.default_response

    @staticmethod
    def default_response(prompt: str) -> str:
        if '"standalone"' in prompt:  # combined follow-up rewrite
            return '{"standalone": "standalone question", "keywords": "keyword query"}'
        if "numbered passages" in prompt:  # answer
            return '{"found": true, "answer": "The answer is 42 [1]."}'
        if "keyword search query" in prompt:
            return "keywords"
        if "standalone question" in prompt:
            return "standalone version of the question"
        return "unexpected prompt"

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._respond(prompt)


PAGES = [
    "Tesla, Inc. Annual Report. Principal executive offices: Austin, Texas.",
    "ITEM 1. Business\nWe design and sell electric vehicles and energy storage.\n"
    "ITEM 4. Mine Safety Disclosures\nNot applicable.",
    "Consolidated Statements of Operations. Total revenues 94,827 million in 2025.",
    "Risk factors: supply chain, competition, and regulation.",
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the developer's shell settings out of the tests, and the index cache out
    of the repository."""
    import os

    for name in list(os.environ):
        if name.startswith("RAG_") or name == "GROQ_API_KEY":
            monkeypatch.delenv(name)
    monkeypatch.setenv("RAG_CACHE_DIR", str(tmp_path / "rag_cache"))


@pytest.fixture
def config() -> Config:
    # _env_file=None: tests must not depend on a developer's local .env
    return Config(_env_file=None, groq_api_key=None, final_k=2, search_k=5, candidate_k=5)


@pytest.fixture
def pages() -> list[Document]:
    return [Document(page_content=t, metadata={"page": i}) for i, t in enumerate(PAGES)]


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def make_pipeline(config: Config, pages: list[Document]) -> Callable[..., RAGPipeline]:
    def _make(llm: FakeLLM | None = None, **config_overrides: object) -> RAGPipeline:
        cfg = config.model_copy(update=config_overrides)
        pipeline = RAGPipeline(
            cfg,
            embeddings=HashEmbeddings(),
            reranker=Reranker("unused", model=OverlapScorer()),
            llm=llm or FakeLLM(),
        )
        pipeline.index_documents(pages)
        return pipeline

    return _make


def build_pdf(path: Path, page_texts: list[str]) -> Path:
    """Write a minimal valid PDF with one line of Helvetica text per page."""
    return build_styled_pdf(path, [[(text, 12, False)] for text in page_texts])


# A line of a styled test page: (text, font size, bold)
StyledLine = tuple[str, float, bool]


def build_styled_pdf(path: Path, pages: list[list[StyledLine]]) -> Path:
    """Write a minimal valid PDF whose pages hold lines in Helvetica or Helvetica-Bold,
    each at its own size, one under the other."""
    n = len(pages)
    regular_id, bold_id, pages_id = 3 + 2 * n, 4 + 2 * n, 2
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        pages_id: (
            f"<< /Type /Pages /Count {n} /Kids ["
            + " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
            + "] >>"
        ).encode(),
        regular_id: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        bold_id: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    }
    for i, lines in enumerate(pages):
        page_id, content_id = 3 + 2 * i, 4 + 2 * i
        commands, y = [], 720.0
        for text, size, bold in lines:
            safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            commands.append(f"BT /F{2 if bold else 1} {size} Tf 72 {y:.1f} Td ({safe}) Tj ET")
            y -= size * 1.8
        stream = "\n".join(commands).encode()
        objects[page_id] = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {regular_id} 0 R /F2 {bold_id} 0 R >> >> >>"
        ).encode()
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for obj_id in sorted(objects):
        offsets[obj_id] = len(out)
        out += f"{obj_id} 0 obj\n".encode() + objects[obj_id] + b"\nendobj\n"
    xref = len(out)
    size = max(objects) + 1
    out += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    for obj_id in range(1, size):
        out += f"{offsets[obj_id]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path
