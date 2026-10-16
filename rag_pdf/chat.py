"""ChatSession: conversation memory on top of a RAGPipeline."""

from dataclasses import dataclass
from typing import List

from .pipeline import Answer, RAGPipeline


@dataclass
class Turn:
    question: str
    answer: str


class ChatSession:
    def __init__(self, pipeline: RAGPipeline):
        self._pipeline = pipeline
        self.turns: List[Turn] = []

    def reset(self) -> None:
        self.turns.clear()

    def _history_text(self) -> str:
        recent = self.turns[-self._pipeline.config.max_history_turns:]
        return "".join(f"Previous question: {t.question}\nPrevious answer: {t.answer}\n\n"
                       for t in recent)

    def ask(self, question: str) -> Answer:
        history = self._history_text()
        standalone = self._pipeline.rewriter.standalone_question(history, question)
        documents = self._pipeline.retrieve(standalone)
        answer = self._pipeline.generate(question, documents, history)
        self.turns.append(Turn(question, answer.text))
        return answer
