"""Question answering over PDFs with hybrid retrieval, reranking and page citations."""

import logging

from .chat import ChatSession
from .config import Config
from .errors import (
    ConfigurationError,
    EmptyDocumentError,
    IndexNotBuiltError,
    LLMError,
    QuotaExceededError,
    RAGError,
)
from .evaluator import EvalCase, Evaluator
from .logging_utils import setup_logging
from .pipeline import Answer, RAGPipeline, Source

__version__ = "0.7.0"

# A library should not print logs unless the application asks it to (see setup_logging).
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "Answer",
    "ChatSession",
    "Config",
    "ConfigurationError",
    "EmptyDocumentError",
    "EvalCase",
    "Evaluator",
    "IndexNotBuiltError",
    "LLMError",
    "QuotaExceededError",
    "RAGError",
    "RAGPipeline",
    "Source",
    "setup_logging",
]
