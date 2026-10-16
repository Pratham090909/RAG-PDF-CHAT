"""RAGPipeline: ties loading, chunking, retrieval, reranking and generation together."""

from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from . import prompts
from .chunker import SectionChunker
from .config import Config
from .llm import LLMClient, QueryRewriter
from .loader import PDFLoader
from .retriever import HybridRetriever, Reranker


@dataclass
class Source:
    page: int       # 1-based, like a PDF viewer
    snippet: str


@dataclass
class Answer:
    question: str
    text: str
    sources: List[Source] = field(default_factory=list)
    documents: List[Document] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return prompts.NOT_FOUND not in self.text


class RAGPipeline:
    def __init__(self, config: Optional[Config] = None, api_key: Optional[str] = None):
        self.config = config or Config()
        self._loader = PDFLoader()
        self._chunker = SectionChunker(self.config)
        self._embeddings = HuggingFaceEmbeddings(model_name=self.config.embedding_model)
        self._reranker = Reranker(self.config.reranker_model)
        self.llm = LLMClient(self.config, api_key)
        self.rewriter = QueryRewriter(self.llm)
        self._retriever = HybridRetriever(self._embeddings, self.config)
        self.pdf_path: Optional[str] = None
        self.n_pages = 0

    # ---- indexing
    def index_pdf(self, path: str) -> None:
        pages = self._loader.load(path)
        chunks = self._chunker.chunk(pages)
        self._retriever.build(chunks)
        self.pdf_path, self.n_pages = path, len(pages)

    @property
    def n_chunks(self) -> int:
        return self._retriever.size

    # ---- retrieval
    def retrieve(self, query: str, final_k: Optional[int] = None,
                 expand: Optional[bool] = None) -> List[Document]:
        cfg = self.config
        final_k = final_k or cfg.final_k
        expand = cfg.expand_queries if expand is None else expand

        queries = [query]
        if expand:
            alt = self.rewriter.keyword_query(query)
            if alt:
                queries.append(alt)

        seen, candidates = set(), []
        for q in queries:
            for doc in self._retriever.search(q)[:cfg.candidate_k]:
                if doc.metadata["chunk_id"] not in seen:
                    seen.add(doc.metadata["chunk_id"])
                    candidates.append(doc)

        return self._reranker.rank(queries, candidates, final_k)

    # ---- generation
    def generate(self, question: str, documents: List[Document], history: str = "") -> Answer:
        context = "\n\n".join(d.page_content for d in documents)
        text = self.llm.complete(prompts.answer(history, context, question))
        answer = Answer(question=question, text=text, documents=documents)
        if answer.found:
            answer.sources = self._sources(documents)
        return answer

    def ask(self, question: str, history: str = "", **retrieve_kwargs) -> Answer:
        return self.generate(question, self.retrieve(question, **retrieve_kwargs), history)

    @staticmethod
    def _sources(documents: List[Document]) -> List[Source]:
        seen, sources = set(), []
        for doc in documents:
            page = doc.metadata["page"] + 1
            if page not in seen:
                seen.add(page)
                sources.append(Source(page=page, snippet=doc.page_content[:200].replace("\n", " ")))
        return sources[:3]
