"""RAGPipeline: ties loading, chunking, retrieval, reranking and generation together."""

import logging
import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from . import prompts
from .chunker import SectionChunker, strip_header
from .config import Config
from .llm import CompletionModel, LLMClient, QueryRewriter, parse_json_object
from .loader import PDFLoader
from .logging_utils import timed
from .retriever import HybridRetriever, Reranker

logger = logging.getLogger(__name__)


_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_ODD_SPACES = re.compile(r"[\u00a0\u2007\u2009\u202f]")


def _clean_spaces(text: str) -> str:
    """Models put no-break and narrow spaces inside numbers (e.g. between "94.83" and
    "billion"). They look like spaces but break text search and some Windows consoles."""
    return _ODD_SPACES.sub(" ", text).strip()


@dataclass
class Source:
    page: int  # 1-based, like a PDF viewer
    snippet: str
    ref: int = 0  # the [n] the answer uses for this passage; 0 when the model cited nothing


@dataclass
class Answer:
    question: str
    text: str  # may contain [n] citation markers that match Source.ref
    found: bool = True
    sources: list[Source] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)


def parse_citations(text: str, n_passages: int) -> list[int]:
    """Passage ids cited as [2] or [1, 3], in order of first use, ignoring invalid ids."""
    cited: list[int] = []
    for group in _CITATION_RE.findall(text):
        for part in re.split(r"[,;]", group):
            ref = int(part)
            if 1 <= ref <= n_passages and ref not in cited:
                cited.append(ref)
    return cited


def strip_citations(text: str) -> str:
    return re.sub(r"\s*" + _CITATION_RE.pattern, "", text)


class RAGPipeline:
    """End-to-end question answering over one PDF.

    The heavy components (embeddings, reranker, LLM) are built from ``config`` unless
    you pass your own, which is how the tests run without models or an API key.
    """

    def __init__(
        self,
        config: Config | None = None,
        api_key: str | None = None,
        *,
        embeddings: Embeddings | None = None,
        reranker: Reranker | None = None,
        llm: CompletionModel | None = None,
    ):
        self.config = config or Config()
        self._loader = PDFLoader(self.config.table_mode)
        self._api_key = api_key
        self._chunker = SectionChunker(self.config)
        if embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings  # loads torch

            embeddings = HuggingFaceEmbeddings(model_name=self.config.embedding_model)
        self._embeddings = embeddings
        self._reranker = reranker or Reranker(
            self.config.reranker_model, fusion_c=self.config.rerank_fusion_c
        )
        self._llm = llm
        self._rewriter: QueryRewriter | None = None
        self._retriever = HybridRetriever(self._embeddings, self.config)
        self.pdf_path: str | None = None
        self.n_pages = 0

    @property
    def llm(self) -> CompletionModel:
        """Created on first use, so retrieval-only work needs no API key."""
        if self._llm is None:
            self._llm = LLMClient(self.config, self._api_key)
        return self._llm

    @property
    def rewriter(self) -> QueryRewriter:
        if self._rewriter is None:
            self._rewriter = QueryRewriter(self.llm)
        return self._rewriter

    # ---- indexing
    def index_pdf(self, path: str) -> None:
        with timed() as t:
            pages = self._loader.load(path)
            self.index_documents(pages)
        self.pdf_path = path
        logger.info(
            "indexed pdf",
            extra={
                "path": path,
                "pages": self.n_pages,
                "chunks": self.n_chunks,
                "latency_ms": t["ms"],
            },
        )

    def index_documents(self, pages: list[Document]) -> None:
        """Index page-level documents directly (``metadata["page"]`` must be set)."""
        chunks = self._chunker.chunk(pages)
        self._retriever.build(chunks)
        self.n_pages = len(pages)

    @property
    def n_chunks(self) -> int:
        return self._retriever.size

    # ---- retrieval
    def retrieve(
        self,
        query: str,
        final_k: int | None = None,
        expand: bool | None = None,
        keyword_query: str | None = None,
    ) -> list[Document]:
        """Top passages for ``query``. Pass ``keyword_query`` if you already have the
        rewrite (as ChatSession does) to skip the LLM call that would produce it."""
        cfg = self.config
        final_k = final_k or cfg.final_k
        expand = cfg.expand_queries if expand is None else expand

        with timed() as t:
            queries = [query]
            alt = keyword_query
            if alt is None and expand:
                alt = self.rewriter.keyword_query(query)
            if alt and alt.strip() and alt.strip() != query:
                queries.append(alt.strip())

            seen: set[int] = set()
            candidates: list[Document] = []
            for q in queries:
                for doc in self._retriever.search(q)[: cfg.candidate_k]:
                    if doc.metadata["chunk_id"] not in seen:
                        seen.add(doc.metadata["chunk_id"])
                        candidates.append(doc)

            results = self._reranker.rank(queries, candidates, final_k)
        logger.info(
            "retrieved",
            extra={
                "queries": queries,
                "candidates": len(candidates),
                "pages": [d.metadata["page"] + 1 for d in results],
                "latency_ms": t["ms"],
            },
        )
        return results

    # ---- generation
    def generate(self, question: str, documents: list[Document], history: str = "") -> Answer:
        if not documents:
            return Answer(question, prompts.NOT_FOUND, found=False)
        passages = prompts.format_passages(
            [(d.metadata["page"] + 1, d.page_content) for d in documents]
        )
        with timed() as t:
            reply = self.llm.complete(prompts.answer(history, passages, question))

        found, text = self._parse_answer(reply)
        answer = Answer(question=question, text=text, found=found, documents=documents)
        if found:
            citations = parse_citations(text, len(documents))
            if not citations:
                logger.warning("answer has no valid citations; listing top passages instead")
            answer.sources = self._sources(documents, citations)
        logger.info(
            "generated",
            extra={
                "found": found,
                "cited": [s.ref for s in answer.sources],
                "latency_ms": t["ms"],
            },
        )
        return answer

    def ask(
        self,
        question: str,
        history: str = "",
        *,
        final_k: int | None = None,
        expand: bool | None = None,
    ) -> Answer:
        return self.generate(question, self.retrieve(question, final_k, expand), history)

    @staticmethod
    def _parse_answer(reply: str) -> tuple[bool, str]:
        data = parse_json_object(reply)
        if data is not None and "found" in data:
            text = _clean_spaces(str(data.get("answer") or ""))
            found = data["found"] is True or str(data["found"]).lower() == "true"
            if found and text:
                return True, text
            return False, prompts.NOT_FOUND
        # Not the JSON we asked for: fall back to the raw text.
        logger.warning("answer was not valid JSON; using the raw reply")
        text = _clean_spaces(reply)
        found = bool(text) and prompts.NOT_FOUND.lower() not in text.lower()
        return found, text if found else prompts.NOT_FOUND

    @staticmethod
    def _sources(documents: list[Document], citations: list[int]) -> list[Source]:
        def source(ref: int, doc: Document) -> Source:
            snippet = strip_header(doc)[:200].replace("\n", " ")
            return Source(page=doc.metadata["page"] + 1, snippet=snippet, ref=ref)

        if citations:
            return [source(ref, documents[ref - 1]) for ref in citations]

        # No usable citations: fall back to the top passages, one per page.
        seen: set[int] = set()
        sources: list[Source] = []
        for doc in documents:
            if doc.metadata["page"] not in seen:
                seen.add(doc.metadata["page"])
                sources.append(source(0, doc))
        return sources[:3]
