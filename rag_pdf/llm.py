"""Thin wrapper around the Groq chat model, plus the question-rewriting helper."""

import os
from typing import Optional

from langchain_groq import ChatGroq

from . import prompts
from .config import Config


class LLMClient:
    def __init__(self, config: Config, api_key: Optional[str] = None):
        api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("No Groq API key. Set GROQ_API_KEY in your environment or .env file.")
        self._llm = ChatGroq(model=config.llm_model,
                             temperature=config.temperature,
                             api_key=api_key)

    def complete(self, prompt: str) -> str:
        content = self._llm.invoke(prompt).content
        if isinstance(content, list):  # some models return content blocks
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return content.strip()


class QueryRewriter:
    """Uses the LLM to reshape questions before searching."""

    def __init__(self, llm: LLMClient):
        self._llm = llm

    def keyword_query(self, question: str) -> str:
        return self._llm.complete(prompts.keyword_rewrite(question))

    def standalone_question(self, history: str, question: str) -> str:
        if not history:
            return question
        return self._llm.complete(prompts.standalone_question(history, question)) or question
