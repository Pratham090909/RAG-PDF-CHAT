"""Exceptions raised by rag_pdf. Catch ``RAGError`` to handle all of them."""


class RAGError(Exception):
    """Base class for every error this package raises on purpose."""


class ConfigurationError(RAGError, ValueError):
    """A setting is missing or invalid, for example no API key."""


class EmptyDocumentError(RAGError, ValueError):
    """The PDF produced no text to index (often a scanned PDF without OCR)."""


class IndexNotBuiltError(RAGError, RuntimeError):
    """Search was called before a document was indexed."""


class LLMError(RAGError, RuntimeError):
    """The LLM call failed after all retries (rate limit, timeout, network or API error)."""


class QuotaExceededError(LLMError):
    """A daily usage limit is used up: retrying within minutes will not help."""
