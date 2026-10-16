"""All tunable settings in one place."""

from dataclasses import dataclass


@dataclass
class Config:
    # models
    llm_model: str = "openai/gpt-oss-120b"
    temperature: float = 0.0
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # retrieval
    search_k: int = 20          # results taken from each of BM25 and the vector index
    candidate_k: int = 30       # candidates per query that go to the reranker
    final_k: int = 8            # passages sent to the LLM
    bm25_weight: float = 0.5
    vector_weight: float = 0.5
    rrf_c: int = 60             # rank-fusion constant for the hybrid search
    expand_queries: bool = True  # rewrite the question into filing-style keywords

    # conversation
    max_history_turns: int = 3
