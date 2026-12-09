"""Hybrid retrieval (BM25 keywords + FAISS vectors) and cross-encoder reranking."""

import re
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from .config import Config
from .errors import EmptyDocumentError, IndexNotBuiltError


class Tokenizer:
    """Lowercase, strip punctuation, drop filler words. (BM25's default is case-sensitive.)"""

    # fmt: off
    STOP_WORDS = frozenset({
        "where", "is", "the", "a", "an", "of", "to", "in", "for", "does", "do",
        "have", "any", "what", "how", "by", "much", "did", "was", "were", "are",
        "and", "or", "s",
    })
    # fmt: on

    def __call__(self, text: str) -> list[str]:
        return [t for t in re.findall(r"\w+", text.lower()) if t not in self.STOP_WORDS]


class HybridRetriever:
    """Fuses BM25 and vector search with weighted reciprocal-rank fusion."""

    def __init__(self, embeddings: Embeddings, config: Config):
        self._embeddings = embeddings
        self._config = config
        self._tokenizer = Tokenizer()
        self._chunks: list[Document] = []
        self._bm25: BM25Okapi | None = None
        self._vector_db: FAISS | None = None
        self.vectors: np.ndarray | None = None

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Document]:
        return list(self._chunks)

    def build(self, chunks: list[Document], vectors: np.ndarray | None = None) -> None:
        """Index ``chunks``. Pass ``vectors`` (one embedding per chunk, e.g. from the index
        cache) to skip embedding; otherwise the chunks are embedded here."""
        if not chunks:
            raise EmptyDocumentError("No text chunks to index (is the PDF scanned?).")
        texts = [c.page_content for c in chunks]
        if vectors is None:
            vectors = np.asarray(self._embeddings.embed_documents(texts), dtype=np.float32)
        if len(vectors) != len(chunks):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self._chunks = chunks
        self.vectors = vectors
        self._vector_db = FAISS.from_embeddings(
            list(zip(texts, vectors.tolist(), strict=True)),
            self._embeddings,
            metadatas=[c.metadata for c in chunks],
        )
        self._bm25 = BM25Okapi([self._tokenizer(t) or ["_"] for t in texts])

    def search(self, query: str) -> list[Document]:
        if self._bm25 is None or self._vector_db is None:
            raise IndexNotBuiltError("Call build() before search().")
        cfg = self._config
        scores: dict[int, float] = {}

        bm25_scores = self._bm25.get_scores(self._tokenizer(query))
        top = sorted(range(len(bm25_scores)), key=lambda i: -bm25_scores[i])[: cfg.search_k]
        for rank, i in enumerate(top):
            scores[i] = scores.get(i, 0.0) + cfg.bm25_weight / (rank + 1 + cfg.rrf_c)

        for rank, doc in enumerate(self._vector_db.similarity_search(query, k=cfg.search_k)):
            i = doc.metadata["chunk_id"]
            scores[i] = scores.get(i, 0.0) + cfg.vector_weight / (rank + 1 + cfg.rrf_c)

        return [self._chunks[i] for i in sorted(scores, key=lambda i: scores[i], reverse=True)]


class PairScorer(Protocol):
    """Scores (query, passage) pairs; sentence-transformers' CrossEncoder fits this."""

    def predict(self, sentences: list[list[str]]) -> Sequence[float] | Any: ...


class Reranker:
    """Cross-encoder reranker. With several queries, fuses the rankings (reciprocal rank).

    ``search_weight`` also fuses in the order the candidates arrive in (the first-stage
    search ranking). The small cross-encoder reads prose well but scores rows of numbers
    poorly, so a table that hybrid search ranks 2nd could otherwise sink out of the top k.
    """

    def __init__(self, model_name: str, fusion_c: int = 10, model: PairScorer | None = None):
        if model is None:
            from sentence_transformers import CrossEncoder  # heavy import, only when needed

            model = CrossEncoder(model_name)
        self._model = model
        self._fusion_c = fusion_c

    def rank(
        self,
        queries: list[str],
        candidates: list[Document],
        top_k: int,
        search_weight: float = 0.0,
    ) -> list[Document]:
        """Best ``top_k`` of ``candidates``, which must be in first-stage search order."""
        if not candidates:
            return []
        fused = [search_weight / (self._fusion_c + i) for i in range(len(candidates))]
        for query in queries:
            scores = self._model.predict([[query, d.page_content] for d in candidates])
            order = sorted(range(len(candidates)), key=lambda i: -scores[i])
            for rank, i in enumerate(order):
                fused[i] += 1.0 / (self._fusion_c + rank)
        best = sorted(range(len(candidates)), key=lambda i: -fused[i])[:top_k]
        return [candidates[i] for i in best]
