"""Thin wrapper around the Groq chat model, plus the question-rewriting helper."""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from . import prompts
from .config import Config
from .errors import ConfigurationError
from .logging_utils import timed

logger = logging.getLogger(__name__)


class CompletionModel(Protocol):
    """Anything that turns a prompt into text. Tests pass a fake that implements this."""

    def complete(self, prompt: str) -> str: ...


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
    def __init__(self, config: Config, api_key: str | None = None, model: str | None = None):
        api_key = api_key or config.api_key()
        if not api_key:
            raise ConfigurationError(
                "No Groq API key. Set GROQ_API_KEY in your environment or .env file."
            )
        from langchain_groq import ChatGroq  # imported here so tests don't need it loaded

        self.model_name = model or config.llm_model
        self._llm = ChatGroq(  # type: ignore[call-arg]
            model=self.model_name,
            temperature=config.temperature,
            api_key=api_key,
        )

    def complete(self, prompt: str) -> str:
        with timed() as t:
            message = self._llm.invoke(prompt)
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

    @staticmethod
    def _to_text(content: Any) -> str:
        if isinstance(content, list):  # some models return content blocks
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return str(content).strip()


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
