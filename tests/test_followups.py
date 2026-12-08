"""Follow-up questions in the evaluation: asked after earlier turns of a conversation."""

import json

import pytest

from rag_pdf import EvalCase, Evaluator, RAGPipeline
from rag_pdf.chat import ChatSession
from rag_pdf.cli import main
from rag_pdf.retriever import Reranker

from .conftest import FakeLLM, HashEmbeddings, OverlapScorer, build_pdf

FOLLOW_UP = EvalCase("and in 2024?", ["42"], expected_pages=[2], history=["total revenues 2025"])


def test_session_retrieve_returns_history_rewrite_and_passages(make_pipeline):
    session = ChatSession(make_pipeline())
    session.ask("total revenues 2025")
    retrieved = session.retrieve("and in 2024?", final_k=1)
    assert "Previous question: total revenues 2025" in retrieved.history
    assert retrieved.standalone == "standalone question"  # from FakeLLM
    assert len(retrieved.documents) == 1


class TestFollowUpCases:
    def test_history_is_asked_first_and_the_follow_up_is_scored(self, make_pipeline):
        llm = FakeLLM()
        report = Evaluator(make_pipeline(llm=llm)).run([FOLLOW_UP])
        result = report.results[0]
        assert result.standalone == "standalone question"
        assert result.matched_keywords == ["42"]
        answer_prompts = [p for p in llm.prompts if "numbered passages" in p]
        assert len(answer_prompts) == 2  # the earlier turn, then the follow-up
        assert "Previous question: total revenues 2025" in answer_prompts[-1]

    def test_judge_grades_the_rewritten_question(self, make_pipeline):
        judge = FakeLLM(lambda p: '{"correct": true, "faithful": true, "reason": "ok"}')
        Evaluator(make_pipeline(), judge=judge).run([FOLLOW_UP])
        assert "standalone question" in judge.prompts[0]
        assert "and in 2024?" not in judge.prompts[0]

    def test_single_questions_have_no_rewrite(self, make_pipeline):
        case = EvalCase("total revenues 2025", ["42"], expected_pages=[2])
        report = Evaluator(make_pipeline(expand_queries=False)).run([case])
        assert report.results[0].standalone is None

    def test_cannot_run_retrieval_only(self, make_pipeline):
        with pytest.raises(ValueError, match="follow-up"):
            Evaluator(make_pipeline()).run([FOLLOW_UP], generate=False)

    def test_report_shows_the_conversation_and_rewrite(self, make_pipeline, capsys):
        Evaluator(make_pipeline()).run([FOLLOW_UP]).print()
        out = capsys.readouterr().out
        assert "after: total revenues 2025" in out
        assert "rewritten as: standalone question" in out


def test_cli_retrieval_only_skips_follow_ups(tmp_path, monkeypatch, capsys):
    pdf = build_pdf(tmp_path / "doc.pdf", ["Headquarters in Austin Texas", "Total revenues 94,827"])
    case = {"question": "total revenues", "expected_answer_contains": ["1"], "expected_pages": [1]}
    data = tmp_path / "eval.json"
    data.write_text(
        json.dumps(
            {
                "eval_set": [case],
                "test_set": [case],
                "followups": [{**case, "history": ["where is the headquarters"]}],
            }
        )
    )
    out = tmp_path / "results.json"

    def offline_pipeline(config):
        return RAGPipeline(
            config, embeddings=HashEmbeddings(), reranker=Reranker("u", model=OverlapScorer())
        )

    monkeypatch.setattr("rag_pdf.cli.RAGPipeline", offline_pipeline)
    code = main(
        [
            "eval", str(pdf), "--data", str(data), "--set", "all", "--retrieval-only",
            "--no-expand", "--output", str(out),
        ]
    )  # fmt: skip
    assert code == 0
    results = json.loads(out.read_text())
    assert set(results) == {"config", "eval_set", "test_set"}
    assert "skipped: follow-up questions" in capsys.readouterr().out
