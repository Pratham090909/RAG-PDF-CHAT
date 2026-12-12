"""Web app: API behaviour, upload safety, streaming answers. Offline, with fake models."""

import io
import json
import logging
from concurrent.futures import Future

import pytest

from rag_pdf import LLMError, RAGPipeline
from rag_pdf.retriever import Reranker
from rag_pdf.web import create_app
from rag_pdf.web.app import MAX_SESSIONS
from rag_pdf.web.settings import WebSettings

from .conftest import FakeLLM, HashEmbeddings, OverlapScorer, build_pdf

HEADERS = {"X-Requested-With": "rag-pdf"}


class ImmediateExecutor:
    """Runs submitted work at once, so indexing finishes inside the request."""

    def submit(self, fn, *args, **kwargs):
        future: Future = Future()
        future.set_result(fn(*args, **kwargs))
        return future


class StreamingFakeLLM(FakeLLM):
    def stream(self, prompt):
        reply = self.complete(prompt)
        for i in range(0, len(reply), 4):
            yield reply[i : i + 4]


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    build_pdf(folder / "report.pdf", ["Headquarters are in Austin Texas", "Total revenues 94,827"])
    return folder


@pytest.fixture
def llm():
    return StreamingFakeLLM()


@pytest.fixture
def make_app(config, data_dir, llm):
    """A new app on the same data folder: calling it again is a server restart."""

    def _make():
        def factory():
            return RAGPipeline(
                config.model_copy(update={"expand_queries": False}),
                embeddings=HashEmbeddings(),
                reranker=Reranker("unused", model=OverlapScorer()),
                llm=llm,
            )

        settings = WebSettings(_env_file=None, data_dir=data_dir, max_upload_mb=1)
        application = create_app(
            config, settings, pipeline_factory=factory, executor=ImmediateExecutor()
        )
        application.testing = True
        return application

    return _make


@pytest.fixture
def app(make_app):
    return make_app()


@pytest.fixture
def client(app):
    return app.test_client()


def post(client, url, **kwargs):
    return client.post(url, headers=HEADERS, **kwargs)


def ready_document(client) -> dict:
    doc = client.get("/api/documents").get_json()["documents"][0]
    return post(client, f"/api/documents/{doc['id']}/index").get_json()


def new_session(client) -> str:
    doc = ready_document(client)
    return post(client, "/api/sessions", json={"document_id": doc["id"]}).get_json()["session_id"]


def events(response) -> list[tuple[str, dict]]:
    out = []
    for block in response.get_data(as_text=True).strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


# ---------------------------------------------------------------- page and safety


def test_page_loads_with_security_headers(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"app.js" in response.data and b"RAG PDF Chat" in response.data
    csp = response.headers["Content-Security-Policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp
    assert response.headers["X-Frame-Options"] == "DENY"


def test_static_files_are_served(client):
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_health(client):
    assert client.get("/api/health").get_json()["status"] == "ok"


def test_post_without_csrf_header_is_refused(client):
    doc = client.get("/api/documents").get_json()["documents"][0]
    response = client.post(f"/api/documents/{doc['id']}/index")
    assert response.status_code == 403
    assert "X-Requested-With" in response.get_json()["error"]


def test_unknown_routes_return_json_errors(client):
    response = client.get("/api/documents/does-not-exist")
    assert response.status_code == 404
    assert response.get_json()["error"] == "No such document."


# ---------------------------------------------------------------- documents


def test_lists_pdfs_in_the_data_folder(client, data_dir):
    (data_dir / "notes.txt").write_text("not a pdf")
    (data_dir / ".upload-partial.pdf").write_bytes(b"%PDF-")
    docs = client.get("/api/documents").get_json()["documents"]
    assert [(d["name"], d["status"]) for d in docs] == [("report.pdf", "new")]


def test_indexing_makes_a_document_ready(client):
    doc = ready_document(client)
    assert doc["status"] == "ready"
    assert (doc["pages"], doc["chunks"]) == (2, 2)


def test_indexing_failure_is_reported(client, data_dir):
    (data_dir / "broken.pdf").write_bytes(b"%PDF-1.4 this is not really a pdf")
    docs = {d["name"]: d for d in client.get("/api/documents").get_json()["documents"]}
    result = post(client, f"/api/documents/{docs['broken.pdf']['id']}/index").get_json()
    assert result["status"] == "error" and result["error"]


class TestUpload:
    def upload(self, client, data: bytes, name: str):
        return post(
            client, "/api/documents",
            data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data",
        )  # fmt: skip

    def test_upload_indexes_the_pdf(self, client, tmp_path, data_dir):
        pdf = build_pdf(tmp_path / "new.pdf", ["Uploaded document text"]).read_bytes()
        response = self.upload(client, pdf, "Annual Report.pdf")
        assert response.status_code == 201
        doc = response.get_json()
        assert doc["status"] == "ready" and doc["name"] == "Annual_Report.pdf"
        assert (data_dir / "Annual_Report.pdf").read_bytes() == pdf

    def test_upload_works_with_info_logging(self, client, tmp_path, caplog):
        # regression: the upload log line passed extra={"name": ...}, a reserved
        # LogRecord attribute, so every fresh upload failed with a 500 at INFO level
        caplog.set_level(logging.INFO, logger="rag_pdf")
        pdf = build_pdf(tmp_path / "new.pdf", ["Logged upload"]).read_bytes()
        assert self.upload(client, pdf, "logged.pdf").status_code == 201
        record = next(r for r in caplog.records if r.getMessage() == "pdf uploaded")
        assert record.file_name == "logged.pdf"  # type: ignore[attr-defined]

    def test_same_file_twice_is_one_document(self, client, tmp_path):
        pdf = build_pdf(tmp_path / "new.pdf", ["Same text"]).read_bytes()
        first = self.upload(client, pdf, "a.pdf").get_json()
        second = self.upload(client, pdf, "b.pdf").get_json()
        assert first["id"] == second["id"]

    def test_name_clash_with_different_content_gets_a_suffix(self, client, tmp_path, data_dir):
        pdf = build_pdf(tmp_path / "other.pdf", ["Different content"]).read_bytes()
        doc = self.upload(client, pdf, "report.pdf").get_json()
        assert doc["name"].startswith("report-") and doc["name"].endswith(".pdf")
        assert len(list(data_dir.glob("*.pdf"))) == 2

    def test_path_traversal_names_are_neutralised(self, client, tmp_path, data_dir):
        pdf = build_pdf(tmp_path / "x.pdf", ["Escape attempt"]).read_bytes()
        doc = self.upload(client, pdf, "../../evil.pdf").get_json()
        assert doc["name"] == "evil.pdf"
        assert (data_dir / "evil.pdf").exists()
        assert not (tmp_path / "evil.pdf").exists()

    @pytest.mark.parametrize(
        ("data", "name", "message"),
        [
            (b"%PDF-1.4", "notes.txt", "Only PDF files"),
            (b"MZ\x90\x00 not a pdf", "fake.pdf", "not a PDF"),
            (b"", "empty.pdf", "not a PDF"),
        ],
    )
    def test_rejected_uploads_leave_nothing_behind(self, client, data_dir, data, name, message):
        before = sorted(p.name for p in data_dir.iterdir())
        response = self.upload(client, data, name)
        assert response.status_code == 400 and message in response.get_json()["error"]
        assert sorted(p.name for p in data_dir.iterdir()) == before

    def test_too_large_upload(self, client):
        response = self.upload(client, b"%PDF-" + b"0" * (2 * 1024 * 1024), "big.pdf")
        assert response.status_code == 413
        assert "larger than 1 MB" in response.get_json()["error"]

    def test_missing_file(self, client):
        response = post(client, "/api/documents", data={}, content_type="multipart/form-data")
        assert response.status_code == 400


# ---------------------------------------------------------------- conversations


def test_session_needs_an_indexed_document(client):
    doc = client.get("/api/documents").get_json()["documents"][0]
    response = post(client, "/api/sessions", json={"document_id": doc["id"]})
    assert response.status_code == 409


def test_answer_streams_then_completes_with_sources(client):
    session = new_session(client)
    response = post(client, f"/api/sessions/{session}/ask", json={"question": "total revenues"})
    assert response.mimetype == "text/event-stream"
    stream = events(response)
    tokens = [data["text"] for name, data in stream if name == "token"]
    name, done = stream[-1]
    assert name == "done" and len(tokens) > 1
    assert "".join(tokens) == done["text"] == "The answer is 42 [1]."
    source = done["sources"][0]
    assert (source["ref"], source["page"]) == (1, 2)
    assert source["text"] == "Total revenues 94,827"


def test_follow_up_uses_conversation_memory_and_reset_clears_it(client, llm):
    session = new_session(client)
    url = f"/api/sessions/{session}/ask"
    post(client, url, json={"question": "total revenues"}).get_data()
    post(client, url, json={"question": "and the year before?"}).get_data()
    assert "total revenues" in llm.prompts[-1]  # history reached the answer prompt

    assert post(client, f"/api/sessions/{session}/reset").status_code == 200
    post(client, url, json={"question": "fresh question"}).get_data()
    assert "total revenues" not in llm.prompts[-1]


@pytest.mark.parametrize(
    ("question", "message"), [("   ", "Ask a question"), ("x" * 2001, "limited to 2000")]
)
def test_invalid_questions(client, question, message):
    session = new_session(client)
    response = post(client, f"/api/sessions/{session}/ask", json={"question": question})
    assert response.status_code == 400 and message in response.get_json()["error"]


def test_unknown_session(client):
    response = post(client, "/api/sessions/nope/ask", json={"question": "q"})
    assert response.status_code == 404


def test_llm_failure_becomes_an_error_event(client, llm):
    session = new_session(client)

    def fail(prompt):
        raise LLMError("rate limited after 3 retries")

    llm.complete = fail
    response = post(client, f"/api/sessions/{session}/ask", json={"question": "q"})
    assert events(response) == [("error", {"message": "rate limited after 3 retries"})]


def test_unexpected_errors_do_not_leak_details(client, llm):
    session = new_session(client)

    def crash(prompt):
        raise RuntimeError("secret internal detail")

    llm.complete = crash
    response = post(client, f"/api/sessions/{session}/ask", json={"question": "q"})
    [(name, data)] = events(response)
    assert name == "error" and "secret" not in data["message"]


def test_old_sessions_are_dropped_beyond_the_cap(client, app):
    first = new_session(client)
    doc_id = client.get("/api/documents").get_json()["documents"][0]["id"]
    for _ in range(MAX_SESSIONS):
        post(client, "/api/sessions", json={"document_id": doc_id})
    assert len(app.extensions["rag_pdf"]["sessions"]) == MAX_SESSIONS
    assert post(client, f"/api/sessions/{first}/reset").status_code == 404


# ---------------------------------------------------------------- saved conversations


def saved(client, doc_id: str | None = None) -> list[dict]:
    query = f"?document_id={doc_id}" if doc_id else ""
    return client.get(f"/api/conversations{query}").get_json()["conversations"]


def ask_and_wait(client, session: str, question: str) -> None:
    response = post(client, f"/api/sessions/{session}/ask", json={"question": question})
    assert events(response)[-1][0] == "done"


def test_answered_questions_are_saved(client):
    session = new_session(client)
    assert saved(client) == []  # opening a document saves nothing
    ask_and_wait(client, session, "total revenues")
    ask_and_wait(client, session, "and the year before?")
    [conversation] = saved(client)
    assert (conversation["id"], conversation["title"], conversation["messages"]) == (
        session,
        "total revenues",
        2,
    )


def test_failed_questions_are_not_saved(client, llm):
    session = new_session(client)
    llm.complete = lambda prompt: (_ for _ in ()).throw(LLMError("rate limited"))
    post(client, f"/api/sessions/{session}/ask", json={"question": "q"}).get_data()
    assert saved(client) == []


def test_conversations_are_listed_per_document(client, tmp_path, data_dir):
    first = new_session(client)
    ask_and_wait(client, first, "total revenues")
    build_pdf(data_dir / "other.pdf", ["Another document"])
    other = next(
        d for d in client.get("/api/documents").get_json()["documents"] if d["name"] == "other.pdf"
    )
    report = next(
        d for d in client.get("/api/documents").get_json()["documents"] if d["name"] == "report.pdf"
    )
    assert saved(client, other["id"]) == []
    assert len(saved(client, report["id"])) == 1


def test_reopening_restores_messages_and_memory(client, llm):
    session = new_session(client)
    ask_and_wait(client, session, "total revenues")
    doc_id = saved(client)[0]["document_id"]

    post(client, "/api/sessions", json={"document_id": doc_id})  # a new chat meanwhile
    reply = post(client, "/api/sessions", json={"document_id": doc_id, "conversation_id": session})
    assert reply.status_code == 201
    body = reply.get_json()
    assert body["session_id"] == session
    [message] = body["messages"]
    assert message["question"] == "total revenues"
    assert message["answer"]["text"] == "The answer is 42 [1]."
    assert message["answer"]["sources"][0]["page"] == 2

    ask_and_wait(client, session, "and the year before?")
    assert "total revenues" in llm.prompts[-1]  # the restored memory reached the prompt
    assert saved(client)[0]["messages"] == 2


def test_conversations_survive_a_restart(make_app, client):
    session = new_session(client)
    ask_and_wait(client, session, "total revenues")

    restarted = make_app().test_client()
    doc = ready_document(restarted)  # indexes have to be rebuilt (or loaded from cache)
    [conversation] = saved(restarted)
    assert conversation["id"] == session
    reply = post(
        restarted, "/api/sessions", json={"document_id": doc["id"], "conversation_id": session}
    )
    assert [m["question"] for m in reply.get_json()["messages"]] == ["total revenues"]


def test_asking_in_a_saved_conversation_after_a_restart_reopens_it(make_app, client, llm):
    session = new_session(client)
    ask_and_wait(client, session, "total revenues")
    restarted = make_app().test_client()
    ready_document(restarted)
    ask_and_wait(restarted, session, "and the year before?")  # no POST /api/sessions first
    assert "total revenues" in llm.prompts[-1]


def test_reopening_needs_a_matching_document(client, data_dir):
    session = new_session(client)
    ask_and_wait(client, session, "total revenues")
    build_pdf(data_dir / "other.pdf", ["Another document"])
    other = next(
        d for d in client.get("/api/documents").get_json()["documents"] if d["name"] == "other.pdf"
    )
    post(client, f"/api/documents/{other['id']}/index")
    for body in (
        {"document_id": other["id"], "conversation_id": session},
        {"document_id": other["id"], "conversation_id": "no-such-id"},
    ):
        assert post(client, "/api/sessions", json=body).status_code == 404


def test_delete_a_saved_conversation(client):
    session = new_session(client)
    ask_and_wait(client, session, "total revenues")
    assert post(client, f"/api/conversations/{session}/delete").status_code == 200
    assert saved(client) == []
    reply = post(client, f"/api/sessions/{session}/ask", json={"question": "still there?"})
    assert reply.status_code == 404  # closed as well
    assert post(client, f"/api/conversations/{session}/delete").status_code == 404


def test_delete_needs_the_csrf_header(client):
    session = new_session(client)
    ask_and_wait(client, session, "total revenues")
    assert client.post(f"/api/conversations/{session}/delete").status_code == 403
    assert len(saved(client)) == 1


def test_reset_deletes_the_saved_conversation(client):
    session = new_session(client)
    ask_and_wait(client, session, "total revenues")
    assert post(client, f"/api/sessions/{session}/reset").status_code == 200
    assert saved(client) == []
