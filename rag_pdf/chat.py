"""ChatSession: conversation memory on top of a RAGPipeline."""

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.documents import Document

from .pipeline import Answer, RAGPipeline, strip_citations


@dataclass
class Turn:
    question: str
    answer: str  # without [n] markers: they point at passages of an earlier turn


@dataclass
class Retrieved:
    history: str  # the earlier turns as the answer prompt sees them
    standalone: str  # the question rewritten to make sense without the history
    documents: list[Document]


class ChatSession:
    """Keeps recent turns so follow-ups like "and the year before?" work.

    LLM calls per question: one rewrite (standalone question and keyword query together)
    plus the answer. The first question needs no standalone rewrite.
    """

    def __init__(self, pipeline: RAGPipeline):
        self._pipeline = pipeline
        self.turns: list[Turn] = []

    def reset(self) -> None:
        self.turns.clear()

    def _history_text(self) -> str:
        n = self._pipeline.config.max_history_turns
        recent = self.turns[-n:] if n else []
        return "".join(
            f"Previous question: {t.question}\nPrevious answer: {t.answer}\n\n" for t in recent
        )

    def retrieve(self, question: str, final_k: int | None = None) -> Retrieved:
        """Rewrite ``question`` using the earlier turns and retrieve passages for it."""
        history = self._history_text()
        rewrite = self._pipeline.rewriter.rewrite(
            question, history, expand=self._pipeline.config.expand_queries
        )
        documents = self._pipeline.retrieve(
            rewrite.standalone, final_k=final_k, expand=False, keyword_query=rewrite.keywords
        )
        return Retrieved(history, rewrite.standalone, documents)

    def ask(self, question: str, on_token: Callable[[str], None] | None = None) -> Answer:
        """Answer ``question`` in the context of earlier turns. ``on_token`` receives the
        answer text as it streams in (see RAGPipeline.generate)."""
        retrieved = self.retrieve(question)
        answer = self._pipeline.generate(question, retrieved.documents, retrieved.history, on_token)
        self.turns.append(Turn(question, strip_citations(answer.text)))
        return answer
