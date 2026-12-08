import io
import json
import logging
from pathlib import Path

import pytest

from rag_pdf import ConfigurationError, EvalCase, Evaluator
from rag_pdf.cli import build_parser, config_from_args, main, safe_console
from rag_pdf.logging_utils import JsonFormatter, TextFormatter

from .conftest import FakeLLM

EVAL_DATA = Path(__file__).parent.parent / "eval_data.json"


class TestEvaluator:
    def test_scores_retrieval_and_keywords(self, make_pipeline):
        llm = FakeLLM(lambda p: "Revenue was 94\u202f827 million.")  # narrow no-break space
        evaluator = Evaluator(make_pipeline(llm=llm, expand_queries=False))
        report = evaluator.run(
            [
                EvalCase("total revenues 2025", ["94 827"], expected_pages=[2]),
                EvalCase("risk factors", ["not in answer"], expected_pages=[0]),
            ]
        )
        hit, miss = report.results
        assert hit.retrieval_hit and hit.answer_ok
        assert not miss.answer_ok
        assert report.accuracy == 0.5

    def test_report_prints_misses(self, make_pipeline, capsys):
        evaluator = Evaluator(make_pipeline(expand_queries=False), final_k=1)
        evaluator.run([EvalCase("risk factors", ["zzz"], expected_pages=[0])]).print()
        out = capsys.readouterr().out
        assert "Recall@1" in out and "keywords MISS" in out

    def test_load_cases(self, tmp_path):
        path = tmp_path / "eval.json"
        path.write_text(
            json.dumps(
                {
                    "dev": [
                        {"question": "q", "expected_answer_contains": ["a"], "expected_pages": [1]}
                    ]
                }
            )
        )
        assert Evaluator.load_cases(str(path), "dev") == [EvalCase("q", ["a"], [1])]

    def test_repo_eval_data_is_well_formed(self):
        questions = set()
        for name in ("eval_set", "test_set", "followups"):
            cases = Evaluator.load_cases(str(EVAL_DATA), name)
            assert cases and all(c.expected_answer_contains and c.expected_pages for c in cases)
            assert all(bool(c.history) == (name == "followups") for c in cases)
            if name != "followups":  # follow-ups like "What was it in 2024?" may repeat
                assert not questions & {c.question for c in cases}
                questions |= {c.question for c in cases}
        unanswerable = json.loads(EVAL_DATA.read_text(encoding="utf-8"))["unanswerable"]
        assert unanswerable and not questions & set(unanswerable)


class TestCli:
    def test_unset_options_do_not_override_environment(self, monkeypatch):
        monkeypatch.setenv("RAG_FINAL_K", "4")
        args = build_parser().parse_args(["chat", "doc.pdf"])
        cfg = config_from_args(args)
        assert cfg.final_k == 4 and cfg.expand_queries is True

    def test_options_override_environment(self, monkeypatch):
        monkeypatch.setenv("RAG_FINAL_K", "4")
        args = build_parser().parse_args(
            ["eval", "doc.pdf", "--final-k", "2", "--no-expand", "--set", "both"]
        )
        cfg = config_from_args(args)
        assert (cfg.final_k, cfg.expand_queries, args.eval_set) == (2, False, "both")

    def test_missing_api_key_exits_cleanly(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)  # no .env here

        def no_key(config):
            raise ConfigurationError("No Groq API key.")

        monkeypatch.setattr("rag_pdf.cli.RAGPipeline", no_key)
        assert main(["eval", "doc.pdf"]) == 1
        assert "No Groq API key" in capsys.readouterr().err


class TestSafeConsole:
    def test_unencodable_characters_do_not_crash_a_cp1252_console(self, monkeypatch):
        raw = io.BytesIO()
        console = io.TextIOWrapper(raw, encoding="cp1252")
        monkeypatch.setattr("sys.stdout", console)
        with pytest.raises(UnicodeEncodeError):  # the bug: what Windows users hit
            print("94.83\u202fbillion", flush=True)

        safe_console()
        print("94.83\u202fbillion", flush=True)
        assert raw.getvalue().endswith(b"94.83?billion\r\n") or raw.getvalue().endswith(
            b"94.83?billion\n"
        )


class TestLogging:
    def _record(self, **extra):
        record = logging.LogRecord("rag_pdf.x", logging.INFO, "", 0, "llm call", None, None)
        record.__dict__.update(extra)
        return record

    def test_json_includes_extra_fields(self):
        payload = json.loads(JsonFormatter().format(self._record(latency_ms=12.5)))
        assert payload["msg"] == "llm call" and payload["latency_ms"] == 12.5

    def test_text_appends_extra_fields(self):
        line = TextFormatter().format(self._record(latency_ms=12.5, tokens=None))
        assert line.endswith("llm call latency_ms=12.5")
