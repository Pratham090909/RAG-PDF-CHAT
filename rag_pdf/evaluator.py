"""Evaluation harness: retrieval hit rate and keyword-based answer accuracy."""

import json
import re
from dataclasses import dataclass
from typing import List, Optional

from .pipeline import RAGPipeline


@dataclass
class EvalCase:
    question: str
    expected_answer_contains: List[str]
    expected_pages: List[int]   # 0-based PDF page indices (matches metadata["page"])


@dataclass
class CaseResult:
    case: EvalCase
    retrieved_pages: List[int]
    retrieval_hit: bool
    answer: str
    matched_keywords: List[str]

    @property
    def answer_ok(self) -> bool:
        return bool(self.matched_keywords)


class EvalReport:
    def __init__(self, results: List[CaseResult], final_k: int):
        self.results, self.final_k = results, final_k

    @property
    def recall(self) -> float:
        return sum(r.retrieval_hit for r in self.results) / len(self.results)

    @property
    def accuracy(self) -> float:
        return sum(r.answer_ok for r in self.results) / len(self.results)

    def print(self, verbose: bool = False) -> None:
        print(f"Retrieval Recall@{self.final_k}: {self.recall:.2%}")
        print(f"Answer keyword accuracy: {self.accuracy:.2%}\n")
        for r in self.results:
            ret = "OK  " if r.retrieval_hit else "MISS"
            ans = "OK  " if r.answer_ok else "MISS"
            print(f"retrieval {ret} | answer {ans} | {r.case.question}")
            if not r.retrieval_hit:
                print(f"    expected pages {r.case.expected_pages}, got {r.retrieved_pages}")
            if verbose or not r.answer_ok:
                print(f"    answer: {r.answer}")


class Evaluator:
    def __init__(self, pipeline: RAGPipeline, final_k: Optional[int] = None):
        self._pipeline = pipeline
        self._final_k = final_k or pipeline.config.final_k

    @staticmethod
    def load_cases(path: str, set_name: str) -> List[EvalCase]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return [EvalCase(**item) for item in data[set_name]]

    @staticmethod
    def _normalize(text: str) -> str:
        # models sometimes emit non-breaking / narrow spaces inside numbers
        return re.sub(r"[\u00a0\u202f\u2009]", " ", text).lower()

    def run(self, cases: List[EvalCase]) -> EvalReport:
        results = []
        for case in cases:
            # retrieve once, use the same passages for both retrieval and answer scoring
            docs = self._pipeline.retrieve(case.question, final_k=self._final_k)
            pages = sorted({d.metadata["page"] for d in docs})
            answer = self._pipeline.generate(case.question, docs).text
            normalized = self._normalize(answer)
            matched = [k for k in case.expected_answer_contains if k.lower() in normalized]
            results.append(CaseResult(
                case=case,
                retrieved_pages=pages,
                retrieval_hit=bool(set(pages) & set(case.expected_pages)),
                answer=answer,
                matched_keywords=matched,
            ))
        return EvalReport(results, self._final_k)

    def check_unanswerable(self, questions: List[str]) -> None:
        """Questions the document cannot answer: the model should say so, not guess."""
        for q in questions:
            answer = self._pipeline.ask(q, final_k=self._final_k)
            print(f"\nQ: {q}\nA: {answer.text}")
