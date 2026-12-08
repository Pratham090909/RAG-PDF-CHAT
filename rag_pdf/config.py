"""All tunable settings in one place.

Every field can be overridden by an environment variable prefixed with ``RAG_``
(for example ``RAG_FINAL_K=5``) or by a line in a ``.env`` file. The Groq key is
read from ``GROQ_API_KEY`` without the prefix. Explicit keyword arguments win over
the environment: ``Config(final_k=5)``.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        validate_assignment=True,
    )

    # credentials
    groq_api_key: SecretStr | None = Field(default=None, validation_alias="GROQ_API_KEY")

    # models
    llm_model: str = "openai/gpt-oss-120b"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM reliability: the Groq client retries rate limits and server errors with
    # exponential backoff, honouring Retry-After
    llm_timeout: float = Field(default=60.0, gt=0)  # seconds per request
    llm_max_retries: int = Field(default=3, ge=0)

    # index cache (see index_store.py)
    cache_index: bool = True
    cache_dir: Path = Path(".rag_cache")

    # parsing and chunking
    # "text": tables only as extracted page text; "both": also append them as markdown
    table_mode: Literal["text", "both"] = "text"
    section_headers: bool = True  # prefix each chunk with its ITEM / Note heading
    table_captions: bool = True  # and with the caption of the table it starts inside
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    # retrieval
    search_k: int = Field(default=20, gt=0)  # results from each of BM25 and the vector index
    candidate_k: int = Field(default=30, gt=0)  # candidates per query that go to the reranker
    final_k: int = Field(default=8, gt=0)  # passages sent to the LLM
    bm25_weight: float = Field(default=0.5, ge=0.0)
    vector_weight: float = Field(default=0.5, ge=0.0)
    rrf_c: int = Field(default=60, ge=0)  # rank-fusion constant for the hybrid search
    rerank_fusion_c: int = Field(default=10, ge=0)  # rank-fusion constant across rewritten queries
    # weight of the first-stage search ranking in the final ranking (the reranker's is 1)
    search_rank_weight: float = Field(default=0.5, ge=0.0)
    expand_queries: bool = True  # rewrite the question into filing-style keywords

    # evaluation
    judge_model: str | None = None  # LLM-as-judge model; defaults to llm_model

    # conversation
    max_history_turns: int = Field(default=3, ge=0)

    # logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "WARNING"
    log_format: Literal["text", "json"] = "text"

    @model_validator(mode="after")
    def _check_consistency(self) -> "Config":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.bm25_weight == 0 and self.vector_weight == 0:
            raise ValueError("bm25_weight and vector_weight cannot both be 0")
        return self

    def api_key(self) -> str | None:
        return self.groq_api_key.get_secret_value() if self.groq_api_key else None
