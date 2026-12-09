"""Group B: index cache, LLM retries and timeouts, streaming answers."""

import json
import random

import groq
import httpx
import numpy as np
import pytest
from langchain_core.documents import Document

from rag_pdf import (
    ChatSession,
    Config,
    EvalCase,
    Evaluator,
    LLMError,
    QuotaExceededError,
    RAGPipeline,
)
from rag_pdf.cli import ask_and_print
from rag_pdf.index_store import CachedIndex, IndexStore, cache_key
from rag_pdf.llm import LLMClient
from rag_pdf.prompts import NOT_FOUND
from rag_pdf.retriever import Reranker
from rag_pdf.streaming import AnswerFieldStream

from .conftest import FakeLLM, HashEmbeddings, OverlapScorer, build_pdf

NBSP, NARROW = chr(0xA0), chr(0x202F)


# ---------------------------------------------------------------- fakes


class CountingEmbeddings(HashEmbeddings):
    def __init__(self) -> None:
        self.documents_embedded = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents_embedded += len(texts)
        return super().embed_documents(texts)


class StreamingFakeLLM(FakeLLM):
    """FakeLLM that can also stream its reply, three characters at a time."""

    def stream(self, prompt: str):
        reply = self.complete(prompt)
        for i in range(0, len(reply), 3):
            yield reply[i : i + 3]


class FailingLLM:
    def __init__(self, fail_on: str = "") -> None:
        self.fail_on = fail_on

    def complete(self, prompt: str) -> str:
        if self.fail_on in prompt:
            raise LLMError("rate limited after 3 retries")
        return FakeLLM.default_response(prompt)


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _pipeline(config: Config, embeddings=None, llm=None) -> RAGPipeline:
    return RAGPipeline(
        config,
        embeddings=embeddings or HashEmbeddings(),
        reranker=Reranker("unused", model=OverlapScorer()),
        llm=llm or FakeLLM(),
    )


# ---------------------------------------------------------------- index cache


class TestIndexStore:
    def _index(self) -> CachedIndex:
        chunks = [
            Document(page_content="Revenue 94,827", metadata={"page": 2, "chunk_id": 0}),
            Document(
                page_content="[Note 16]\nUS 47,627",
                metadata={"page": 96, "chunk_id": 1, "section": "Note 16"},
            ),
        ]
        return CachedIndex(139, chunks, np.arange(8, dtype=np.float32).reshape(2, 4))

    def test_round_trip(self, tmp_path):
        store = IndexStore(tmp_path)
        store.save("k", self._index())
        loaded = store.load("k")
        assert loaded is not None
        assert loaded.n_pages == 139
        assert [c.page_content for c in loaded.chunks] == ["Revenue 94,827", "[Note 16]\nUS 47,627"]
        assert loaded.chunks[1].metadata == {"page": 96, "chunk_id": 1, "section": "Note 16"}
        np.testing.assert_array_equal(loaded.vectors, self._index().vectors)

    def test_missing_entry(self, tmp_path):
        assert IndexStore(tmp_path).load("nope") is None

    @pytest.mark.parametrize("damage", ["vectors", "chunks", "meta", "format"])
    def test_damaged_entry_is_ignored(self, tmp_path, damage):
        store = IndexStore(tmp_path)
        store.save("k", self._index())
        folder = store.path("k")
        if damage == "vectors":
            np.save(folder / "vectors.npy", np.zeros((5, 4), dtype=np.float32))
        elif damage == "chunks":
            (folder / "chunks.json").write_text("{not json")
        elif damage == "meta":
            (folder / "meta.json").unlink()
        else:
            (folder / "meta.json").write_text(json.dumps({"format": 999, "n_pages": 1}))
        assert store.load("k") is None

    def test_pickled_vectors_are_refused(self, tmp_path):
        store = IndexStore(tmp_path)
        store.save("k", self._index())
        np.save(store.path("k") / "vectors.npy", np.array([object()]), allow_pickle=True)
        assert store.load("k") is None

    def test_save_replaces_and_leaves_no_temp_folders(self, tmp_path):
        store = IndexStore(tmp_path)
        store.save("k", self._index())
        store.save("k", self._index())
        assert [p.name for p in tmp_path.iterdir()] == ["k"]


class TestCacheKey:
    def test_depends_on_pdf_bytes_and_index_settings_only(self, tmp_path):
        a = build_pdf(tmp_path / "a.pdf", ["first"])
        b = build_pdf(tmp_path / "b.pdf", ["second"])
        cfg = Config(_env_file=None)
        key = cache_key(a, cfg)
        assert key == cache_key(a, Config(_env_file=None))
        assert key != cache_key(b, cfg)
        assert key != cache_key(a, Config(_env_file=None, chunk_size=500))
        assert key != cache_key(a, Config(_env_file=None, embedding_model="other"))
        assert key == cache_key(a, Config(_env_file=None, final_k=3, llm_model="x"))
        assert key != cache_key(a, Config(_env_file=None, table_captions=False))

    def test_changes_when_the_chunking_code_changes(self, tmp_path, monkeypatch):
        pdf = build_pdf(tmp_path / "a.pdf", ["first"])
        cfg = Config(_env_file=None)
        before = cache_key(pdf, cfg)
        monkeypatch.setattr("rag_pdf.index_store.CHUNKER_VERSION", 999)
        assert cache_key(pdf, cfg) != before


class TestPipelineCache:
    def test_second_run_loads_from_cache_without_embedding(self, tmp_path, config):
        pdf = build_pdf(tmp_path / "doc.pdf", ["Headquarters Austin Texas", "Revenue 94,827"])
        first_emb, second_emb = CountingEmbeddings(), CountingEmbeddings()

        first = _pipeline(config, first_emb)
        assert first.index_pdf(str(pdf)) is False
        second = _pipeline(config, second_emb)
        assert second.index_pdf(str(pdf)) is True

        assert first_emb.documents_embedded > 0
        assert second_emb.documents_embedded == 0
        assert (second.n_pages, second.n_chunks) == (first.n_pages, first.n_chunks)
        q = "Austin headquarters"
        assert [d.page_content for d in second.retrieve(q, expand=False)] == [
            d.page_content for d in first.retrieve(q, expand=False)
        ]

    def test_changed_pdf_is_reindexed(self, tmp_path, config):
        pdf = tmp_path / "doc.pdf"
        build_pdf(pdf, ["version one"])
        assert _pipeline(config).index_pdf(str(pdf)) is False
        build_pdf(pdf, ["version two"])
        assert _pipeline(config).index_pdf(str(pdf)) is False

    def test_cache_can_be_disabled(self, tmp_path, config):
        pdf = build_pdf(tmp_path / "doc.pdf", ["text"])
        cfg = config.model_copy(update={"cache_index": False})
        assert _pipeline(cfg).index_pdf(str(pdf)) is False
        assert _pipeline(cfg).index_pdf(str(pdf)) is False
        assert not cfg.cache_dir.exists()

    def test_missing_pdf(self, tmp_path, config):
        with pytest.raises(FileNotFoundError):
            _pipeline(config).index_pdf(str(tmp_path / "nope.pdf"))


# ---------------------------------------------------------------- retries and timeouts


class TestLLMClientReliability:
    def test_timeout_and_retries_come_from_config(self, config):
        cfg = config.model_copy(update={"llm_timeout": 12.5, "llm_max_retries": 5})
        client = LLMClient(cfg, api_key="test-key")
        assert client._llm.request_timeout == 12.5
        assert client._llm.max_retries == 5

    @pytest.mark.parametrize(
        "error",
        [
            groq.APITimeoutError(request=_request()),
            groq.APIConnectionError(request=_request()),
        ],
    )
    def test_api_errors_become_llm_error(self, config, error):
        client = LLMClient(config, api_key="test-key")

        class Broken:
            def invoke(self, prompt):
                raise error

            def stream(self, prompt):
                yield from ()
                raise error

        client._llm = Broken()  # type: ignore[assignment]
        with pytest.raises(LLMError, match="failed after 3 retries"):
            client.complete("hi")
        with pytest.raises(LLMError):
            list(client.stream("hi"))

    def _client_raising(self, config, error):
        client = LLMClient(config, api_key="test-key")

        class Broken:
            def invoke(self, prompt):
                raise error

        client._llm = Broken()  # type: ignore[assignment]
        return client

    @staticmethod
    def _rate_limit(message: str) -> groq.RateLimitError:
        response = httpx.Response(429, request=_request())
        return groq.RateLimitError(message, response=response, body=None)

    def test_daily_limit_becomes_quota_error_with_a_clean_message(self, config):
        error = self._rate_limit(
            "Error code: 429 - Rate limit reached for model `m` in organization `org_secret` "
            "on tokens per day (TPD): Limit 200000, Used 199678. "
            "Please try again in 6m37.871999999s. Need more tokens?"
        )
        with pytest.raises(QuotaExceededError) as info:
            self._client_raising(config, error).complete("hi")
        message = str(info.value)
        assert "daily usage limit" in message and "try again in 6m37s" in message
        assert "org_secret" not in message  # the raw error names the Groq organization

    def test_per_minute_limit_stays_a_plain_llm_error(self, config):
        error = self._rate_limit("Rate limit reached on tokens per minute (TPM). Try again.")
        with pytest.raises(LLMError) as info:
            self._client_raising(config, error).complete("hi")
        assert not isinstance(info.value, QuotaExceededError)

    def test_stream_yields_text_pieces(self, config):
        client = LLMClient(config, api_key="test-key")

        class Chunk:
            def __init__(self, content):
                self.content = content

        class Streaming:
            def stream(self, prompt):
                return iter([Chunk("Hel"), Chunk(""), Chunk("lo "), Chunk([{"text": "you"}])])

        client._llm = Streaming()  # type: ignore[assignment]
        assert list(client.stream("hi")) == ["Hel", "lo ", "you"]


class TestEvaluatorSurvivesFailures:
    CASES = (
        EvalCase("total revenues 2025", ["42"], expected_pages=[2]),
        EvalCase("risk factors competition", ["42"], expected_pages=[3]),
    )

    def test_failed_question_is_recorded_and_the_run_continues(self, make_pipeline):
        class FailOnce(FakeLLM):
            calls = 0

            def complete(self, prompt):
                if "numbered passages" in prompt:
                    FailOnce.calls += 1
                    if FailOnce.calls == 1:
                        raise LLMError("rate limited after 3 retries")
                return super().complete(prompt)

        judge = FakeLLM(lambda p: '{"correct": true, "faithful": true, "reason": "ok"}')
        evaluator = Evaluator(make_pipeline(llm=FailOnce(), expand_queries=False), judge=judge)
        report = evaluator.run(self.CASES)
        failed, ok = report.results
        assert failed.error and failed.answer is None and failed.judgement is None
        assert ok.error is None and ok.answer_ok and ok.judgement.correct
        summary = report.summary()
        assert (summary["questions"], summary["scored"], summary["errors"]) == (2, 1, 1)
        # a failed call says nothing about answer quality: it is not scored as wrong
        assert report.judge_accuracy == 1.0 and report.faithfulness == 1.0

    def test_failed_judge_is_an_error_not_a_wrong_answer(self, make_pipeline):
        judge = FailingLLM()
        report = Evaluator(make_pipeline(expand_queries=False), judge=judge).run(self.CASES[:1])
        result = report.results[0]
        assert "judge call failed" in result.error and result.judgement is None
        assert report.judge_accuracy is None

    def test_report_says_how_many_questions_were_scored(self, make_pipeline, capsys):
        evaluator = Evaluator(make_pipeline(llm=FailingLLM("numbered passages")))
        evaluator.run(self.CASES).print()
        out = capsys.readouterr().out
        assert "Scored 0 of 2 questions: 2 failed with errors" in out
        assert "ERROR | total revenues 2025" in out

    def test_failed_unanswerable_question_is_not_counted(self, make_pipeline, capsys):
        evaluator = Evaluator(
            make_pipeline(llm=FailingLLM("numbered passages"), expand_queries=False)
        )
        results = evaluator.check_unanswerable(["What was revenue in 2015?"])
        assert results[0].declined is False and "rate limited" in results[0].error
        Evaluator.print_unanswerable(results)
        out = capsys.readouterr().out
        assert "Correctly declined: 0/0" in out and "1 failed with errors" in out
        assert "ERROR | What was revenue in 2015?" in out


# ---------------------------------------------------------------- streaming


def _feed_in_pieces(reply: str, sizes: list[int]) -> str:
    parser, out, i = AnswerFieldStream(), [], 0
    for size in sizes:
        out.append(parser.feed(reply[i : i + size]))
        i += size
    out.append(parser.feed(reply[i:]))
    return "".join(out)


class TestAnswerFieldStream:
    SAMPLES = (
        "Revenue was $94,827 million [1].",
        'He said "hello"\nthen left\\ [2]',
        "Caf" + chr(0xE9) + " in M" + chr(0xFC) + "nchen " + chr(0x1F600),
        "",
    )

    @pytest.mark.parametrize("answer", SAMPLES)
    def test_one_character_at_a_time(self, answer):
        reply = json.dumps({"found": True, "answer": answer})  # escapes non-ASCII as \uXXXX
        assert _feed_in_pieces(reply, [1] * len(reply)) == answer

    @pytest.mark.parametrize("seed", range(20))
    def test_random_chunk_boundaries(self, seed):
        rng = random.Random(seed)
        answer = rng.choice(self.SAMPLES[:3]) * rng.randint(1, 3)
        reply = json.dumps({"found": True, "answer": answer})
        sizes = [rng.randint(1, 7) for _ in range(len(reply))]
        assert _feed_in_pieces(reply, sizes) == answer

    def test_ignores_fences_other_keys_and_what_follows(self):
        reply = '```json\n{"found": true,\n "answer": "Austin [1]", "extra": "x"}\n```'
        assert _feed_in_pieces(reply, [4] * 20) == "Austin [1]"

    def test_answer_key_may_come_first(self):
        reply = '{"answer": "Austin", "found": true}'
        assert _feed_in_pieces(reply, [2] * 20) == "Austin"

    def test_odd_spaces_become_normal_spaces(self):
        reply = '{"found": true, "answer": "94.83' + NARROW + "billion and 1" + NBSP + '000"}'
        assert _feed_in_pieces(reply, [3] * 20) == "94.83 billion and 1 000"

    def test_invalid_unicode_escape_is_shown_as_written(self):
        reply = '{"answer": "bad \\uZZZZ escape"}'
        assert _feed_in_pieces(reply, [1] * len(reply)) == "bad \\uZZZZ escape"

    def test_no_answer_field_yields_nothing(self):
        parser = AnswerFieldStream()
        assert parser.feed("plain text reply") == "" and not parser.done


class TestStreamingPipeline:
    def test_streamed_text_matches_the_final_answer(self, make_pipeline):
        llm = StreamingFakeLLM()
        pieces: list[str] = []
        answer = make_pipeline(llm=llm, expand_queries=False).ask(
            "total revenues", on_token=pieces.append
        )
        assert len(pieces) > 1
        assert "".join(pieces) == answer.text == "The answer is 42 [1]."
        assert [s.ref for s in answer.sources] == [1]

    def test_without_a_callback_the_reply_is_not_streamed(self, make_pipeline):
        class NoStreamAllowed(StreamingFakeLLM):
            def stream(self, prompt):
                raise AssertionError("stream() should not be called")

        answer = make_pipeline(llm=NoStreamAllowed(), expand_queries=False).ask("revenue")
        assert answer.found

    def test_model_without_stream_falls_back_to_complete(self, make_pipeline):
        pieces: list[str] = []
        answer = make_pipeline(expand_queries=False).ask("revenue", on_token=pieces.append)
        assert pieces == [] and answer.found


class TestChatOutput:
    def _session(self, make_pipeline, llm) -> ChatSession:
        return ChatSession(make_pipeline(llm=llm, expand_queries=False))

    def test_streams_answer_then_sources(self, make_pipeline, capsys):
        ask_and_print(self._session(make_pipeline, StreamingFakeLLM()), "total revenues")
        out = capsys.readouterr().out
        assert out.count("Answer: ") == 1
        assert "Answer: The answer is 42 [1]." in out
        assert "Sources: [1] page 3" in out

    def test_not_found_is_printed(self, make_pipeline, capsys):
        llm = StreamingFakeLLM(lambda p: '{"found": false, "answer": ""}')
        ask_and_print(self._session(make_pipeline, llm), "colour?")
        assert f"Answer: {NOT_FOUND}" in capsys.readouterr().out

    def test_no_stream_option(self, make_pipeline, capsys):
        ask_and_print(self._session(make_pipeline, StreamingFakeLLM()), "revenue", stream=False)
        assert "Answer: The answer is 42 [1]." in capsys.readouterr().out

    def test_llm_failure_keeps_the_chat_alive(self, make_pipeline, capsys):
        ask_and_print(self._session(make_pipeline, FailingLLM("numbered passages")), "q")
        assert "Request failed: rate limited" in capsys.readouterr().out
