"""Flask app: a local web UI and a small JSON API around RAGPipeline.

    GET  /                                  the chat page
    GET  /api/health                        liveness and version
    GET  /api/documents                     PDFs in the data folder and their status
    POST /api/documents                     upload a PDF (multipart field "file")
    GET  /api/documents/<id>                one document's status
    POST /api/documents/<id>/index          start indexing (runs in the background)
    POST /api/sessions                      start a conversation about a ready document
    POST /api/sessions/<id>/ask             ask a question; the answer streams back as
                                            Server-Sent Events: token*, then done | error
    POST /api/sessions/<id>/reset           clear the conversation memory

Meant to run on 127.0.0.1. Every POST must carry ``X-Requested-With: rag-pdf``: a
browser only lets a page add that header to requests to its own origin, so another
website cannot drive this API through the user's browser.
"""

import json
import logging
import queue
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flask import Flask, Response, abort, jsonify, render_template, request, stream_with_context
from werkzeug.exceptions import HTTPException

from .. import __version__
from ..chat import ChatSession
from ..config import Config
from ..errors import RAGError
from ..pipeline import Answer, RAGPipeline
from ..retriever import Reranker
from .documents import DocumentEntry, DocumentRegistry, UploadError

logger = logging.getLogger(__name__)

CSRF_HEADER, CSRF_VALUE = "X-Requested-With", "rag-pdf"
MAX_SESSIONS = 100
MAX_QUESTION_CHARS = 2000


@dataclass
class _Session:
    document: DocumentEntry
    chat: ChatSession


def shared_pipeline_factory(config: Config) -> Callable[[], RAGPipeline]:
    """Pipelines that share one embedding model, reranker and LLM client, loaded on first
    use: each document gets its own index without loading the models again."""
    lock = threading.Lock()
    shared: dict[str, Any] = {}

    def factory() -> RAGPipeline:
        with lock:
            if not shared:
                from langchain_huggingface import HuggingFaceEmbeddings  # loads torch

                shared["embeddings"] = HuggingFaceEmbeddings(model_name=config.embedding_model)
                shared["reranker"] = Reranker(
                    config.reranker_model, fusion_c=config.rerank_fusion_c
                )
        return RAGPipeline(config, embeddings=shared["embeddings"], reranker=shared["reranker"])

    return factory


def create_app(
    config: Config | None = None,
    data_dir: str | Path = "data",
    pipeline_factory: Callable[[], RAGPipeline] | None = None,
    executor: Executor | None = None,
    max_upload_mb: int = 50,
) -> Flask:
    config = config or Config()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024
    registry = DocumentRegistry(
        data_dir,
        pipeline_factory or shared_pipeline_factory(config),
        executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="indexer"),
    )
    sessions: OrderedDict[str, _Session] = OrderedDict()
    sessions_lock = threading.Lock()
    app.extensions["rag_pdf"] = {"registry": registry, "sessions": sessions}

    # ---- cross-cutting
    @app.before_request
    def require_csrf_header() -> Response | None:
        if request.method == "POST" and request.headers.get(CSRF_HEADER) != CSRF_VALUE:
            return _error(403, f"Missing {CSRF_HEADER} header.")
        return None

    @app.after_request
    def security_headers(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:"
        )
        return response

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException) -> Response:
        if request.path.startswith("/api/"):
            messages = {413: f"The file is larger than {max_upload_mb} MB."}
            return _error(exc.code or 500, messages.get(exc.code or 0, exc.description or ""))
        return exc  # type: ignore[return-value]

    # ---- pages
    @app.get("/")
    def index() -> str:
        return render_template("index.html", version=__version__)

    @app.get("/api/health")
    def health() -> Response:
        return jsonify(status="ok", version=__version__)

    # ---- documents
    @app.get("/api/documents")
    def list_documents() -> Response:
        return jsonify(documents=[d.to_json() for d in registry.scan()])

    @app.post("/api/documents")
    def upload_document() -> tuple[Response, int]:
        file = request.files.get("file")
        if file is None or not file.filename:
            return _error(400, "Choose a PDF file to upload."), 400
        try:
            entry = registry.add_upload(file.filename, file.stream)
        except UploadError as exc:
            return _error(400, str(exc)), 400
        registry.start_indexing(entry)
        return jsonify(entry.to_json()), 201

    @app.get("/api/documents/<doc_id>")
    def get_document(doc_id: str) -> Response:
        return jsonify(_document(doc_id).to_json())

    @app.post("/api/documents/<doc_id>/index")
    def index_document(doc_id: str) -> tuple[Response, int]:
        entry = _document(doc_id)
        registry.start_indexing(entry)
        return jsonify(entry.to_json()), 202

    # ---- conversations
    @app.post("/api/sessions")
    def create_session() -> tuple[Response, int]:
        body = request.get_json(silent=True) or {}
        entry = _document(str(body.get("document_id", "")))
        if entry.status != "ready" or entry.pipeline is None:
            return _error(409, "The document is not indexed yet."), 409
        session_id = uuid.uuid4().hex
        with sessions_lock:
            sessions[session_id] = _Session(entry, ChatSession(entry.pipeline))
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)  # forget the least recently created
        return jsonify(session_id=session_id, document=entry.to_json()), 201

    @app.post("/api/sessions/<session_id>/reset")
    def reset_session(session_id: str) -> Response:
        _session(session_id).chat.reset()
        return jsonify(status="ok")

    @app.post("/api/sessions/<session_id>/ask")
    def ask(session_id: str) -> Response:
        session = _session(session_id)
        body = request.get_json(silent=True) or {}
        question = str(body.get("question", "")).strip()
        if not question:
            return _error(400, "Ask a question.")
        if len(question) > MAX_QUESTION_CHARS:
            return _error(400, f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
        events = _answer_events(session, question)
        return Response(
            stream_with_context(events),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ---- helpers
    def _document(doc_id: str) -> DocumentEntry:
        entry = registry.get(doc_id)
        if entry is None:
            abort(404, "No such document.")
        return entry

    def _session(session_id: str) -> _Session:
        with sessions_lock:
            session = sessions.get(session_id)
        if session is None:
            abort(404, "No such conversation. Start a new one.")
        return session

    return app


def _error(status: int, message: str) -> Response:
    response = jsonify(error=message)
    response.status_code = status
    return response


def answer_json(answer: Answer) -> dict[str, Any]:
    return {
        "text": answer.text,
        "found": answer.found,
        "sources": [
            {"ref": s.ref, "page": s.page, "snippet": s.snippet, "text": s.text}
            for s in answer.sources
        ],
    }


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _answer_events(session: _Session, question: str) -> Iterator[str]:
    """Run the question in a worker thread and relay its tokens as they arrive.

    ``ChatSession.ask`` reports tokens through a callback; the queue turns that into the
    generator Flask streams from.
    """
    events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

    def work() -> None:
        try:
            with session.document.lock:
                answer = session.chat.ask(
                    question, on_token=lambda text: events.put(("token", {"text": text}))
                )
            events.put(("done", answer_json(answer)))
        except RAGError as exc:
            events.put(("error", {"message": str(exc)}))
        except Exception:
            logger.exception("question failed")
            events.put(("error", {"message": "Something went wrong. See the server log."}))
        finally:
            events.put(None)

    threading.Thread(target=work, name="answer", daemon=True).start()
    while (item := events.get()) is not None:
        yield _sse(*item)
