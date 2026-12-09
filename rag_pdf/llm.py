"""Thin wrapper around the Groq chat model, plus the question-rewriting helper."""

import json
import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from . import prompts
from .config import Config
from .errors import ConfigurationError, LLMError, QuotaExceededError
from .logging_utils import timed

logger = logging.getLogger(__name__)

# Groq names the exhausted limit: "... on tokens per day (TPD) ..." or "(RPD)"
_DAILY_LIMIT_RE = re.compile(r"per day|\((?:TPD|RPD)\)", re.I)
_RETRY_IN_RE = re.compile(r"try again in ([\dhms.]+?)(?:\.\s|\.?$|\s)", re.I)


def _is_daily_quota(exc: Exception) -> bool:
    """A 429 for a per-day limit. Per-minute limits clear by themselves, so the client's
    retries handle those."""
    return getattr(exc, "status_code", None) == 429 and bool(_DAILY_LIMIT_RE.search(str(exc)))


def _whole_seconds(duration: str) -> str:
    """'6m37.871999999s' -> '6m37s'."""
    return re.sub(r"\.\d+s$", "s", duration)


class CompletionModel(Protocol):
    """Anything that turns a prompt into text. Tests pass a fake that implements this."""

    def complete(self, prompt: str) -> str: ...


@runtime_checkable
class StreamingModel(Protocol):
    """A model that can also hand back its reply in pieces as it is generated."""

    def complete(self, prompt: str) -> str: ...

    def stream(self, prompt: str) -> Iterator[str]: ...


def parse_json_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in a model reply, tolerating markdown fences and chatter."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start = text.find("{")
    while start != -1:
        try:
            value, _ = json.JSONDecoder().raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        return value if isinstance(value, dict) else None
    return None


class LLMClient:
    """Groq chat model with a request timeout and automatic retries.

    The Groq SDK retries rate limits (429), timeouts and server errors with exponential
    backoff and honours the server's Retry-After header. When every retry fails, the
    error surfaces as ``LLMError`` with the cause attached.
    """

    def __init__(self, config: Config, api_key: str | None = None, model: str | None = None):
        api_key = api_key or config.api_key()
        if not api_key:
            raise ConfigurationError(
                "No Groq API key. Set GROQ_API_KEY in your environment or .env file."
            )
        from langchain_groq import ChatGroq  # imported here so tests don't need it loaded

        self.model_name = model or config.llm_model
        self._retries = config.llm_max_retries
        self._llm = ChatGroq(  # type: ignore[call-arg]
            model=self.model_name,
            temperature=config.temperature,
            api_key=api_key,
            timeout=config.llm_timeout,
            max_retries=config.llm_max_retries,
        )

    def _failed(self, exc: Exception) -> LLMError:
        logger.error("llm call failed", extra={"model": self.model_name, "error": repr(exc)})
        if _is_daily_quota(exc):
            wait = _RETRY_IN_RE.search(str(exc))
            return QuotaExceededError(
                f"The daily usage limit for {self.model_name} is used up"
                + (f" (Groq says to try again in {_whole_seconds(wait.group(1))})" if wait else "")
                + ". Try again later, or use another model: limits are per model."
            )
        return LLMError(
            f"The {self.model_name} request failed after {self._retries} retries: {exc}"
        )

    def complete(self, prompt: str) -> str:
        import groq

        with timed() as t:
            try:
                message = self._llm.invoke(prompt)
            except groq.APIError as exc:
                raise self._failed(exc) from exc
        usage: dict[str, Any] = getattr(message, "usage_metadata", None) or {}
        logger.info(
            "llm call",
            extra={
                "model": self.model_name,
                "latency_ms": t["ms"],
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
            },
        )
        return self._to_text(message.content)

    def stream(self, prompt: str) -> Iterator[str]:
        """Yield the reply in pieces as the model produces it."""
        import groq

        start = time.perf_counter()
        first_token_ms: float | None = None
        try:
            for chunk in self._llm.stream(prompt):
                text = self._to_text(chunk.content, strip=False)
                if text:
                    if first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - start) * 1000, 1)
                    yield text
        except groq.APIError as exc:
            raise self._failed(exc) from exc
        logger.info(
            "llm stream",
            extra={
                "model": self.model_name,
                "first_token_ms": first_token_ms,
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            },
        )

    @staticmethod
    def _to_text(content: Any, strip: bool = True) -> str:
        if isinstance(content, list):  # some models return content blocks
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return str(content).strip() if strip else str(content)


@dataclass
class Rewrite:
    standalone: str  # the question with conversation context filled in
    keywords: str | None  # document-style keyword query, None when expansion is off


class QueryRewriter:
    """Uses the LLM to reshape questions before searching, in at most one call."""

    def __init__(self, llm: CompletionModel):
        self._llm = llm

    def keyword_query(self, question: str) -> str:
        return self._llm.complete(prompts.keyword_rewrite(question))

    def standalone_question(self, history: str, question: str) -> str:
        if not history:
            return question
        return self._llm.complete(prompts.standalone_question(history, question)) or question

    def rewrite(self, question: str, history: str = "", expand: bool = True) -> Rewrite:
        """Standalone question plus keyword query. LLM calls: 0 or 1, never 2."""
        if not history:
            keywords = self.keyword_query(question) if expand else ""
            return Rewrite(question, keywords or None)
        if not expand:
            return Rewrite(self.standalone_question(history, question), None)

        reply = self._llm.complete(prompts.standalone_and_keywords(history, question))
        data = parse_json_object(reply) or {}
        standalone = str(data.get("standalone") or "").strip()
        keywords = str(data.get("keywords") or "").strip()
        if not standalone:
            logger.warning("follow-up rewrite was not valid JSON; using the raw reply")
            standalone = reply.strip() or question
        return Rewrite(standalone, keywords or None)
