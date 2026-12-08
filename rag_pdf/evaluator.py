"""Evaluation harness.

Per question it measures:
- retrieval: did an expected page appear in the top-k passages (recall), and how high
  (reciprocal rank);
- keyword accuracy: does the answer contain an expected string (cheap, but brittle:
  "$94.83 billion" fails a check for "94,827");
- with a judge LLM: is the answer correct (meaning, not wording) and faithful (every
  claim supported by the retrieved passages).

Unanswerable questions are scored by whether the pipeline declined to answer.
"""

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from . import prompts
from .chat import ChatSession
from .errors import RAGError
from .llm import CompletionModel, parse_json_object
from .pipeline import RAGPipeline

logger = logging.getLogger(__name__)


@dataclass
class EvalCase:
    question: str
    expected_answer_contains: list[str]
    expected_pages: list[int]  # 0-based PDF page indices (matches metadata["page"])
    # Earlier questions in the same conversation. They are asked first (answers are
    # generated but not scored), then ``question`` is scored as a follow-up.
    history: list[str] = field(default_factory=list)


@dataclass
class Judgement:
    correct: bool
    faithful: bool
    reason: str


@dataclass
class CaseResult:
    case: EvalCase
    retrieved_pages: list[int]  # in rank order, 0-based
    answer: str | None = None  # None in retrieval-only runs
    matched_keywords: list[str] = field(default_factory=list)
    judgement: Judgement | None = None
    error: str | None = None  # set when an LLM call failed for this question
    standalone: str | None = None  # follow-ups: the question as rewritten for retrieval

    @property
    def first_hit_rank(self) -> int | None:
        """1-based rank of the first expected page, None if not retrieved."""
        return next(
            (i for i, p in enumerate(self.retrieved_pages, 1) if p in self.case.expected_pages),
            None,
        )

    @property
    def retrieval_hit(self) -> bool:
        return self.first_hit_rank is not None

    @property
    def answer_ok(self) -> bool:
        return bool(self.matched_keywords)


def _share(values: Sequence[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


class EvalReport:
    def __init__(self, results: list[CaseResult], final_k: int):
        self.results, self.final_k = results, final_k

    @property
    def recall(self) -> float:
        return _share([r.retrieval_hit for r in self.results]) or 0.0

    @property
    def mrr(self) -> float:
        ranks = [r.first_hit_rank for r in self.results]
        return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0

    @property
    def answered(self) -> list[CaseResult]:
        return [r for r in self.results if r.answer is not None]

    @property
    def accuracy(self) -> float | None:
        return _share([r.answer_ok for r in self.answered])

    @property
    def judged(self) -> list[Judgement]:
        return [r.judgement for r in self.results if r.judgement]

    @property
    def judge_accuracy(self) -> float | None:
        return _share([j.correct for j in self.judged])

    @property
    def faithfulness(self) -> float | None:
        return _share([j.faithful for j in self.judged])

    def summary(self) -> dict[str, Any]:
        return {
            "questions": len(self.results),
            f"recall@{self.final_k}": self.recall,
            "mrr": round(self.mrr, 4),
            "keyword_accuracy": self.accuracy,
            "judge_accuracy": self.judge_accuracy,
            "faithfulness": self.faithfulness,
            "errors": sum(r.error is not None for r in self.results),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "results": [
                {**asdict(r), "retrieval_hit": r.retrieval_hit, "first_hit_rank": r.first_hit_rank}
                for r in self.results
            ],
        }

    def print(self, verbose: bool = False) -> None:
        print(f"Retrieval Recall@{self.final_k}: {self.recall:.2%}   MRR: {self.mrr:.3f}")
        if self.answered:
            print(f"Answer keyword accuracy: {_pct(self.accuracy)}")
        if self.judged:
            print(
                f"Judge accuracy: {_pct(self.judge_accuracy)}   "
                f"Faithfulness: {_pct(self.faithfulness)}"
            )
        print()
        for r in self.results:
            line = f"retrieval {'OK  ' if r.retrieval_hit else 'MISS'}"
            if r.answer is not None:
                line += f" | keywords {'OK  ' if r.answer_ok else 'MISS'}"
            if r.judgement:
                line += f" | judge {'OK  ' if r.judgement.correct else 'MISS'}"
                line += "" if r.judgement.faithful else " UNFAITHFUL"
            print(f"{line} | {r.case.question}")
            if r.case.history:
                print(f"    after: {' / '.join(r.case.history)}")
                print(f"    rewritten as: {r.standalone}")
            if r.error:
                print(f"    ERROR: {r.error}")
                continue
            if not r.retrieval_hit:
                pages = [p + 1 for p in r.retrieved_pages]
                expected = [p + 1 for p in r.case.expected_pages]
                print(f"    expected page {expected}, retrieved {pages}")
            failed = not r.answer_ok or (r.judgement and not r.judgement.correct)
            if r.answer is not None and (verbose or failed):
                print(f"    answer: {r.answer}")
            if r.judgement and (verbose or failed or not r.judgement.faithful):
                print(f"    judge: {r.judgement.reason}")


@dataclass
class UnanswerableResult:
    question: str
    answer: str
    declined: bool
    error: str | None = None


class Evaluator:
    def __init__(
        self,
        pipeline: RAGPipeline,
        final_k: int | None = None,
        judge: CompletionModel | None = None,
    ):
        self._pipeline = pipeline
        self._final_k = final_k or pipeline.config.final_k
        self._judge = judge

    @staticmethod
    def load_cases(path: str, set_name: str) -> list[EvalCase]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return [EvalCase(**item) for item in data[set_name]]

    @staticmethod
    def _normalize(text: str) -> str:
        # models sometimes emit non-breaking / narrow spaces inside numbers
        return re.sub(r"[\u00a0\u202f\u2009]", " ", text).lower()

    def run(self, cases: list[EvalCase], generate: bool = True) -> EvalReport:
        """``generate=False`` scores retrieval only (no LLM calls when expansion is off).

        A question whose LLM call fails (after the client's retries) is recorded with
        its error and scored as wrong; the run carries on with the next question.
        """
        if not generate and any(c.history for c in cases):
            raise ValueError("follow-up cases need the LLM: they cannot run retrieval-only")
        return EvalReport([self._run_case(c, generate) for c in cases], self._final_k)

    def _run_case(self, case: EvalCase, generate: bool) -> CaseResult:
        result = CaseResult(case, retrieved_pages=[])
        try:
            # retrieve once, use the same passages for both retrieval and answer scoring
            history = ""
            if case.history:
                session = ChatSession(self._pipeline)
                for earlier in case.history:
                    session.ask(earlier)
                retrieved = session.retrieve(case.question, final_k=self._final_k)
                history, docs = retrieved.history, retrieved.documents
                result.standalone = retrieved.standalone
            else:
                docs = self._pipeline.retrieve(case.question, final_k=self._final_k)
            result.retrieved_pages = [d.metadata["page"] for d in docs]
            if not generate:
                return result
            answer = self._pipeline.generate(case.question, docs, history).text
        except RAGError as exc:
            logger.error("eval question failed", extra={"question": case.question})
            result.error = str(exc)
            if generate:
                result.answer = ""
                if self._judge is not None:
                    result.judgement = Judgement(False, False, "not graded: the question failed")
            return result

        normalized = self._normalize(answer)
        result.answer = answer
        result.matched_keywords = [
            k for k in case.expected_answer_contains if k.lower() in normalized
        ]
        if self._judge is not None:
            passages = prompts.format_passages(
                [(d.metadata["page"] + 1, d.page_content) for d in docs]
            )
            # a follow-up ("what was it in 2024?") only makes sense with its rewrite
            question = result.standalone or case.question
            result.judgement = self._grade(question, case, passages, answer)
        return result

    def _grade(self, question: str, case: EvalCase, passages: str, answer: str) -> Judgement:
        assert self._judge is not None
        reference = " / ".join(case.expected_answer_contains)
        try:
            reply = self._judge.complete(prompts.judge(question, reference, passages, answer))
        except RAGError as exc:
            return Judgement(False, False, f"judge call failed: {exc}")
        data = parse_json_object(reply)
        if data is None or "correct" not in data:
            logger.warning("judge reply was not valid JSON", extra={"reply": reply[:200]})
            return Judgement(False, False, f"unparseable judge reply: {reply[:100]}")
        return Judgement(
            correct=data.get("correct") is True,
            faithful=data.get("faithful") is True,
            reason=str(data.get("reason", "")),
        )

    def check_unanswerable(self, questions: list[str]) -> list[UnanswerableResult]:
        """Questions the document cannot answer: the pipeline should decline, not guess.
        A failed call is not a decline: it is recorded as an error and scored as a miss."""
        results = []
        for q in questions:
            try:
                answer = self._pipeline.ask(q, final_k=self._final_k)
            except RAGError as exc:
                results.append(UnanswerableResult(q, "", declined=False, error=str(exc)))
                continue
            results.append(UnanswerableResult(q, answer.text, declined=not answer.found))
        return results

    @staticmethod
    def print_unanswerable(results: list[UnanswerableResult]) -> None:
        declined = sum(r.declined for r in results)
        print(f"Correctly declined: {declined}/{len(results)}\n")
        for r in results:
            print(f"{'OK  ' if r.declined else 'MISS'} | {r.question}")
            if r.error:
                print(f"    ERROR: {r.error}")
            elif not r.declined:
                print(f"    answer: {r.answer}")
