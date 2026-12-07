import json

from rag_pdf import EvalCase, Evaluator, RAGPipeline
from rag_pdf.cli import main
from rag_pdf.retriever import Reranker

from .conftest import FakeLLM, HashEmbeddings, OverlapScorer, build_pdf

CASES = [
    EvalCase("total revenues 2025", ["94,827"], expected_pages=[2]),
    EvalCase("risk factors competition", ["supply chain"], expected_pages=[3]),
]


def judge_says(correct: bool, faithful: bool = True) -> FakeLLM:
    reply = json.dumps({"correct": correct, "faithful": faithful, "reason": "because"})
    return FakeLLM(lambda p: reply)


class TestJudge:
    def test_judge_scores_are_reported(self, make_pipeline):
        judge = judge_says(correct=True, faithful=False)
        report = Evaluator(make_pipeline(expand_queries=False), judge=judge).run(CASES)
        assert report.judge_accuracy == 1.0
        assert report.faithfulness == 0.0
        assert len(judge.prompts) == len(CASES)

    def test_judge_sees_question_reference_passages_and_answer(self, make_pipeline):
        judge = judge_says(correct=True)
        Evaluator(make_pipeline(expand_queries=False), judge=judge).run(CASES[:1])
        prompt = judge.prompts[0]
        assert "total revenues 2025" in prompt and "94,827" in prompt
        assert '<passage id="1"' in prompt
        assert "The answer is 42 [1]." in prompt

    def test_unparseable_judge_reply_counts_as_wrong(self, make_pipeline):
        judge = FakeLLM(lambda p: "I think it is fine")
        report = Evaluator(make_pipeline(expand_queries=False), judge=judge).run(CASES[:1])
        judgement = report.results[0].judgement
        assert judgement is not None and not judgement.correct
        assert "unparseable" in judgement.reason

    def test_no_judge_means_no_judgement(self, make_pipeline):
        report = Evaluator(make_pipeline(expand_queries=False)).run(CASES)
        assert report.judge_accuracy is None
        assert all(r.judgement is None for r in report.results)


class TestRetrievalMetrics:
    def test_retrieval_only_makes_no_llm_calls(self, make_pipeline):
        llm = FakeLLM()
        report = Evaluator(make_pipeline(llm=llm, expand_queries=False)).run(CASES, generate=False)
        assert llm.prompts == []
        assert report.accuracy is None
        assert all(r.answer is None for r in report.results)

    def test_mrr_uses_rank_of_first_expected_page(self, make_pipeline):
        report = Evaluator(make_pipeline(expand_queries=False)).run(CASES, generate=False)
        ranks = [r.first_hit_rank for r in report.results]
        expected = sum(1 / r for r in ranks if r) / len(ranks)
        assert report.mrr == expected
        assert report.results[0].first_hit_rank == 1  # the revenue page ranks first

    def test_report_is_json_serialisable(self, make_pipeline):
        report = Evaluator(make_pipeline(expand_queries=False), judge=judge_says(True)).run(CASES)
        data = json.loads(json.dumps(report.to_dict()))
        assert data["summary"]["questions"] == 2
        assert data["results"][0]["judgement"]["correct"] is True


class TestUnanswerable:
    def test_declined_answers_are_counted(self, make_pipeline, capsys):
        not_found = '{"found": false, "answer": ""}'
        found = '{"found": true, "answer": "Apple made $400 billion [1]."}'
        replies = iter([not_found, found])
        llm = FakeLLM(lambda p: next(replies) if "numbered passages" in p else "kw")
        evaluator = Evaluator(make_pipeline(llm=llm, expand_queries=False))
        results = evaluator.check_unanswerable(["Revenue in 2015?", "Apple revenue?"])
        assert [r.declined for r in results] == [True, False]
        Evaluator.print_unanswerable(results)
        out = capsys.readouterr().out
        assert "Correctly declined: 1/2" in out and "Apple made" in out


def test_cli_retrieval_only_run_needs_no_key_and_writes_json(tmp_path, monkeypatch, capsys):
    pdf = build_pdf(
        tmp_path / "doc.pdf",
        ["Headquarters in Austin Texas", "Total revenues 94,827", "Risk factors"],
    )
    data = tmp_path / "eval.json"
    data.write_text(
        json.dumps(
            {
                "eval_set": [
                    {
                        "question": "total revenues",
                        "expected_answer_contains": ["94,827"],
                        "expected_pages": [1],
                    }
                ],
                "unanswerable": ["q"],
            }
        )
    )
    out = tmp_path / "results.json"

    def offline_pipeline(config):
        return RAGPipeline(
            config,
            embeddings=HashEmbeddings(),
            reranker=Reranker("unused", model=OverlapScorer()),
        )

    monkeypatch.setattr("rag_pdf.cli.RAGPipeline", offline_pipeline)
    code = main(
        [
            "eval", str(pdf), "--data", str(data), "--retrieval-only", "--no-expand",
            "--unanswerable", "--output", str(out),
        ]
    )  # fmt: skip
    assert code == 0
    results = json.loads(out.read_text())
    assert results["eval_set"]["summary"]["recall@8"] == 1.0
    assert "groq_api_key" not in results["config"]
    assert "unanswerable" not in results  # skipped: needs generation
    assert "Recall@8: 100.00%" in capsys.readouterr().out
