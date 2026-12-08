"""Evaluation runs that hit a daily quota stop cleanly and can be resumed later."""

import json

import pytest

from rag_pdf import EvalCase, Evaluator, QuotaExceededError, RAGPipeline
from rag_pdf.cli import main
from rag_pdf.evaluator import CaseResult
from rag_pdf.retriever import Reranker

from .conftest import FakeLLM, HashEmbeddings, OverlapScorer, build_pdf

CASES = [
    EvalCase("total revenues 2025", ["42"], expected_pages=[2]),
    EvalCase("risk factors competition", ["42"], expected_pages=[3]),
    EvalCase("electric vehicles business", ["42"], expected_pages=[1]),
]


class QuotaAfter(FakeLLM):
    """Answers ``n`` questions, then reports a used-up daily quota."""

    def __init__(self, n: int):
        super().__init__()
        self.left = n

    def complete(self, prompt: str) -> str:
        if "numbered passages" in prompt:
            if self.left == 0:
                raise QuotaExceededError("The daily usage limit for m is used up.")
            self.left -= 1
        return super().complete(prompt)


def answered(llm: FakeLLM) -> int:
    return sum("numbered passages" in p for p in llm.prompts)


class TestQuotaStopsTheRun:
    def test_remaining_questions_are_not_run(self, make_pipeline):
        evaluator = Evaluator(make_pipeline(llm=QuotaAfter(1), expand_queries=False))
        report = evaluator.run(CASES)
        assert len(report.results) == 1 and report.results[0].error is None
        assert report.stopped and "daily usage limit" in report.stopped
        summary = report.summary()
        assert (summary["questions"], summary["scored"], summary["not_run"]) == (3, 1, 2)
        assert report.accuracy == 1.0  # scored over the question that ran

    def test_later_sets_and_unanswerable_checks_are_skipped(self, make_pipeline):
        llm = QuotaAfter(0)
        evaluator = Evaluator(make_pipeline(llm=llm, expand_queries=False))
        evaluator.run(CASES[:1])
        calls = len(llm.prompts)
        assert evaluator.run(CASES[1:]).results == []
        assert evaluator.check_unanswerable(["q1", "q2"]) == []
        assert len(llm.prompts) == calls  # nothing more was sent

    def test_a_set_with_nothing_scored_has_no_scores(self, make_pipeline, capsys):
        evaluator = Evaluator(make_pipeline(llm=QuotaAfter(0), expand_queries=False))
        report = evaluator.run(CASES)
        assert report.recall is None and report.mrr is None
        summary = report.summary()
        assert summary["recall@2"] is None and summary["mrr"] is None
        report.print()
        out = capsys.readouterr().out
        assert "No questions scored." in out and "0.00%" not in out

    def test_unanswerable_checks_stop_on_quota(self, make_pipeline):
        evaluator = Evaluator(make_pipeline(llm=QuotaAfter(1), expand_queries=False))
        results = evaluator.check_unanswerable(["q1", "q2", "q3"])
        assert len(results) == 1 and evaluator.stopped

    def test_report_says_it_stopped(self, make_pipeline, capsys):
        evaluator = Evaluator(make_pipeline(llm=QuotaAfter(1), expand_queries=False))
        evaluator.run(CASES).print()
        out = capsys.readouterr().out
        assert "Scored 1 of 3 questions: 0 failed with errors and 2 did not run" in out
        assert "STOPPED EARLY" in out


class TestResume:
    def _first_run(self, make_pipeline) -> list[CaseResult]:
        evaluator = Evaluator(make_pipeline(llm=QuotaAfter(2), expand_queries=False))
        report = evaluator.run(CASES)
        # round-trip through JSON, as --resume does
        return [
            CaseResult.from_dict(r) for r in json.loads(json.dumps(report.to_dict()))["results"]
        ]

    def test_completed_questions_are_reused(self, make_pipeline):
        previous = self._first_run(make_pipeline)
        llm = FakeLLM()
        report = Evaluator(make_pipeline(llm=llm, expand_queries=False)).run(
            CASES, previous=previous
        )
        assert answered(llm) == 1  # only the question that did not run before
        assert len(report.results) == 3 and report.stopped is None
        assert report.results[:2] == previous

    def test_failed_and_edited_questions_run_again(self, make_pipeline):
        previous = self._first_run(make_pipeline)
        previous[0].error = "rate limited"
        edited = [EvalCase(CASES[0].question, ["43"], [2]), CASES[1], CASES[2]]
        llm = FakeLLM()
        Evaluator(make_pipeline(llm=llm, expand_queries=False)).run(edited, previous=previous)
        assert answered(llm) == 2  # the edited case and the one that never ran

    def test_answers_are_not_reused_for_a_judged_run_without_judgements(self, make_pipeline):
        previous = self._first_run(make_pipeline)
        judge = FakeLLM(lambda p: '{"correct": true, "faithful": true, "reason": "ok"}')
        llm = FakeLLM()
        Evaluator(make_pipeline(llm=llm, expand_queries=False), judge=judge).run(
            CASES, previous=previous
        )
        assert answered(llm) == 3


@pytest.fixture
def cli_setup(tmp_path, monkeypatch):
    pdf = build_pdf(tmp_path / "doc.pdf", ["Headquarters in Austin Texas", "Total revenues 94,827"])
    case = {"question": "total revenues", "expected_answer_contains": ["42"], "expected_pages": [1]}
    data = tmp_path / "eval.json"
    data.write_text(json.dumps({"eval_set": [case, {**case, "question": "headquarters"}]}))
    llms: list[FakeLLM] = []

    def pipeline_with(llm_factory):
        def offline_pipeline(config):
            llm = llm_factory()
            llms.append(llm)
            return RAGPipeline(
                config,
                embeddings=HashEmbeddings(),
                reranker=Reranker("u", model=OverlapScorer()),
                llm=llm,
            )

        monkeypatch.setattr("rag_pdf.cli.RAGPipeline", offline_pipeline)

    args = ["eval", str(pdf), "--data", str(data), "--no-expand"]
    return args, tmp_path / "results.json", pipeline_with, llms


def test_cli_resume_finishes_a_stopped_run(cli_setup, capsys):
    args, out, pipeline_with, llms = cli_setup
    pipeline_with(lambda: QuotaAfter(1))
    assert main([*args, "--output", str(out)]) == 1  # incomplete run
    err = capsys.readouterr().err
    assert "stopped early" in err and f"--resume {out}" in err
    assert len(json.loads(out.read_text())["eval_set"]["results"]) == 1

    pipeline_with(FakeLLM)
    assert main([*args, "--resume", str(out)]) == 0
    assert answered(llms[-1]) == 1  # only the question the first run did not reach
    summary = json.loads(out.read_text())["eval_set"]["summary"]
    assert summary["scored"] == 2 and summary["not_run"] == 0


def test_cli_resume_refuses_results_from_other_settings(cli_setup, capsys):
    args, out, pipeline_with, _ = cli_setup
    pipeline_with(FakeLLM)
    assert main([*args, "--output", str(out)]) == 0
    assert main([*args, "--resume", str(out), "--final-k", "3"]) == 1
    assert "different settings (final_k)" in capsys.readouterr().err


def test_cli_resume_with_a_missing_file_starts_fresh(cli_setup):
    args, out, pipeline_with, _ = cli_setup
    pipeline_with(FakeLLM)
    assert main([*args, "--resume", str(out)]) == 0
    assert json.loads(out.read_text())["eval_set"]["summary"]["scored"] == 2
