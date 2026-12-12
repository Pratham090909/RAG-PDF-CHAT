"""Flask app: the web UI and a small JSON API around RAGPipeline.

    GET  /                                  the chat page
    GET  /login, POST /login                sign in (accounts only)
    POST /logout                            sign out (accounts only)
    GET  /api/health                        liveness and version
    GET  /api/documents                     the user's PDFs and their status
    POST /api/documents                     upload a PDF (multipart field "file")
    GET  /api/documents/<id>                one document's status
    POST /api/documents/<id>/index          start indexing (runs in the background)
    POST /api/sessions                      start a conversation about a ready document,
                                            or reopen a saved one ("conversation_id")
    POST /api/sessions/<id>/ask             ask a question; the answer streams back as
                                            Server-Sent Events: token*, then done | error
    POST /api/sessions/<id>/reset           clear the conversation and its saved messages
    GET  /api/conversations                 saved conversations (?document_id= to filter)
    POST /api/conversations/<id>/delete     delete a saved conversation

Conversations are saved (see conversations.py) once their first question is answered, so
they survive a restart: reopening one restores its messages and its memory for follow-ups.

Two modes (see WebSettings):

- local (default): one user on 127.0.0.1, no login, PDFs straight from the data folder;
- accounts (``auth``): every page and API call needs a signed-in user, and each user has
  their own folder of PDFs and their own conversations. Another user's document or
  conversation id answers 404, as if it did not exist.

Every API POST must carry ``X-Requested-With: rag-pdf``: a browser only lets a page add
that header to requests to its own origin, so another website cannot drive this API
through the user's browser. The login form, a plain form POST, carries a CSRF token.
"""

import hmac
import json
import logging
import queue
import secrets
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from flask import (
    Flask,
    Response,
    abort,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    stream_with_context,
    url_for,
)
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.wrappers.response import Response as BaseResponse

from .. import __version__
from ..chat import ChatSession, Turn
from ..config import Config
from ..errors import RAGError
from ..pipeline import Answer, RAGPipeline, strip_citations
from ..retriever import Reranker
from .accounts import User, UserStore
from .conversations import Conversation, ConversationStore, Message
from .documents import DocumentEntry, DocumentRegistry, UploadError
from .limits import SlidingWindow
from .settings import WebSettings

logger = logging.getLogger(__name__)

CSRF_HEADER, CSRF_VALUE = "X-Requested-With", "rag-pdf"
MAX_SESSIONS = 100
MAX_QUESTION_CHARS = 2000
LOGIN_WINDOW_SECONDS = 15 * 60
PUBLIC_ENDPOINTS = {"login", "login_submit", "health", "static"}


@dataclass
class _Session:
    document: DocumentEntry
    chat: ChatSession
    owner: int | None  # user id; None in local mode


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
    settings: WebSettings | None = None,
    *,
    pipeline_factory: Callable[[], RAGPipeline] | None = None,
    executor: Executor | None = None,
    users: UserStore | None = None,
    conversations: ConversationStore | None = None,
) -> Flask:
    config = config or Config()
    settings = settings or WebSettings()
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=settings.max_upload_mb * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=settings.secure_cookies,
        PERMANENT_SESSION_LIFETIME=timedelta(days=settings.session_days),
    )
    if settings.auth:
        assert settings.secret_key is not None  # WebSettings checks this
        app.secret_key = settings.secret_key.get_secret_value()
        users = users or UserStore(settings.users_db)
    if settings.trust_proxy:
        # client address and scheme from the proxy's X-Forwarded-* headers (one proxy)
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # type: ignore[method-assign]

    factory = pipeline_factory or shared_pipeline_factory(config)
    saved = conversations or ConversationStore(settings.conversations_path)
    indexer = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="indexer")
    registries: dict[int | None, DocumentRegistry] = {}
    registries_lock = threading.Lock()
    sessions: OrderedDict[str, _Session] = OrderedDict()
    sessions_lock = threading.Lock()
    # Failed sign-ins are limited per username and, more loosely, per client address:
    # many people can share one address (an office, or a proxy without trust_proxy).
    failed_by_user = SlidingWindow(settings.login_attempts, LOGIN_WINDOW_SECONDS)
    failed_by_addr = SlidingWindow(settings.login_attempts * 4, LOGIN_WINDOW_SECONDS)
    questions = SlidingWindow(settings.questions_per_hour, 3600)
    app.extensions["rag_pdf"] = {
        "registries": registries,
        "sessions": sessions,
        "users": users,
        "questions": questions,
        "conversations": saved,
    }

    def current_user() -> User | None:
        return g.get("user")

    def owner() -> int | None:
        user = current_user()
        return user.id if user else None

    def registry() -> DocumentRegistry:
        key = owner()
        with registries_lock:
            if key not in registries:
                folder = settings.data_dir if key is None else settings.user_dir(key)
                registries[key] = DocumentRegistry(folder, factory, indexer)
            return registries[key]

    # ---- cross-cutting
    @app.before_request
    def require_csrf_header() -> Response | None:
        if (
            request.method == "POST"
            and request.endpoint != "login_submit"  # a form: checked by its token
            and request.headers.get(CSRF_HEADER) != CSRF_VALUE
        ):
            return _error(403, f"Missing {CSRF_HEADER} header.")
        return None

    @app.before_request
    def require_login() -> BaseResponse | None:
        if not settings.auth or users is None:
            return None
        user_id, token = session.get("user_id"), session.get("token")
        user = users.get(user_id) if isinstance(user_id, int) else None
        if user is not None and hmac.compare_digest(user.session_token, str(token)):
            g.user = user
            return None
        if user_id is not None:
            session.clear()  # deleted account or changed password: sign out
        if request.endpoint in PUBLIC_ENDPOINTS:
            return None
        if request.path.startswith("/api/"):
            return _error(401, "Please sign in.")
        return redirect(url_for("login"))

    @app.after_request
    def security_headers(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "form-action 'self'; frame-ancestors 'none'"
        )
        if request.is_secure:
            response.headers["Strict-Transport-Security"] = "max-age=31536000"
        if settings.auth:
            response.headers["Cache-Control"] = "no-store"  # pages show a user's data
        return response

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException) -> Response:
        if request.path.startswith("/api/"):
            messages = {413: f"The file is larger than {settings.max_upload_mb} MB."}
            return _error(exc.code or 500, messages.get(exc.code or 0, exc.description or ""))
        return exc  # type: ignore[return-value]

    # ---- pages
    @app.get("/")
    def index() -> str:
        return render_template("index.html", version=__version__, user=current_user())

    @app.get("/api/health")
    def health() -> Response:
        return jsonify(status="ok", version=__version__)

    # ---- accounts
    @app.get("/login")
    def login() -> BaseResponse | str:
        if not settings.auth:
            return redirect(url_for("index"))
        if current_user() is not None:
            return redirect(url_for("index"))
        return _login_page()

    @app.post("/login")
    def login_submit() -> BaseResponse | tuple[str, int]:
        if not settings.auth or users is None:
            abort(404)
        expected = session.pop("login_csrf", None)
        if not expected or not hmac.compare_digest(expected, request.form.get("csrf", "")):
            return _login_page("The form expired. Please try again."), 400
        username = request.form.get("username", "").strip().lower()[:64]
        password = request.form.get("password", "")
        user_key, addr_key = [username], [str(request.remote_addr)]
        wait = max(failed_by_user.retry_after(user_key), failed_by_addr.retry_after(addr_key))
        if wait:
            minutes = max(1, round(wait / 60))
            message = f"Too many failed sign-ins. Try again in {minutes} minute(s)."
            return _login_page(message, username), 429
        user = users.authenticate(username, password)
        if user is None:
            failed_by_user.record(user_key)
            failed_by_addr.record(addr_key)
            logger.warning(
                "sign-in failed", extra={"username": username, "address": request.remote_addr}
            )
            return _login_page("Wrong username or password.", username), 401
        failed_by_user.clear(user_key)
        session.clear()  # a fresh session: nothing carries over from before sign-in
        session.permanent = True
        session["user_id"], session["token"] = user.id, user.session_token
        logger.info("signed in", extra={"username": user.username})
        return redirect(url_for("index"))

    @app.post("/logout")
    def logout() -> Response:
        if not settings.auth:
            abort(404)  # local mode has no sessions (and no secret key to sign them)
        session.clear()
        return jsonify(status="ok", login=url_for("login"))

    def _login_page(error: str | None = None, username: str = "") -> str:
        session["login_csrf"] = secrets.token_urlsafe(32)
        return render_template(
            "login.html",
            version=__version__,
            csrf=session["login_csrf"],
            error=error,
            username=username,
        )

    # ---- documents
    @app.get("/api/documents")
    def list_documents() -> Response:
        return jsonify(documents=[d.to_json() for d in registry().scan()])

    @app.post("/api/documents")
    def upload_document() -> tuple[Response, int]:
        file = request.files.get("file")
        if file is None or not file.filename:
            return _error(400, "Choose a PDF file to upload."), 400
        docs = registry()
        limit = settings.max_documents_per_user
        if settings.auth and len(docs.scan()) >= limit:
            return _error(400, f"You can keep up to {limit} documents."), 400
        try:
            entry = docs.add_upload(file.filename, file.stream)
        except UploadError as exc:
            return _error(400, str(exc)), 400
        docs.start_indexing(entry)
        return jsonify(entry.to_json()), 201

    @app.get("/api/documents/<doc_id>")
    def get_document(doc_id: str) -> Response:
        return jsonify(_document(doc_id).to_json())

    @app.post("/api/documents/<doc_id>/index")
    def index_document(doc_id: str) -> tuple[Response, int]:
        entry = _document(doc_id)
        registry().start_indexing(entry)
        return jsonify(entry.to_json()), 202

    # ---- conversations
    @app.post("/api/sessions")
    def create_session() -> tuple[Response, int]:
        body = request.get_json(silent=True) or {}
        entry = _document(str(body.get("document_id", "")))
        if entry.status != "ready" or entry.pipeline is None:
            return _error(409, "The document is not indexed yet."), 409
        conversation = None
        if body.get("conversation_id"):
            conversation = saved.get(str(body["conversation_id"]), owner())
            if conversation is None or conversation.document_id != entry.id:
                abort(404, "No such conversation.")
        session_id, messages = _open(entry, conversation)
        return jsonify(session_id=session_id, document=entry.to_json(), messages=messages), 201

    @app.post("/api/sessions/<session_id>/reset")
    def reset_session(session_id: str) -> Response:
        _session(session_id).chat.reset()
        saved.delete(session_id, owner())
        return jsonify(status="ok")

    @app.post("/api/sessions/<session_id>/ask")
    def ask(session_id: str) -> Response:
        chat = _session(session_id)
        body = request.get_json(silent=True) or {}
        question = str(body.get("question", "")).strip()
        if not question:
            return _error(400, "Ask a question.")
        if len(question) > MAX_QUESTION_CHARS:
            return _error(400, f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
        if settings.auth:
            wait = questions.attempt(f"user:{owner()}")
            if wait:
                minutes = max(1, round(wait / 60))
                return _error(
                    429,
                    f"You have asked {settings.questions_per_hour} questions in the last "
                    f"hour. Try again in {minutes} minute(s).",
                )
        user_id = owner()  # the worker thread has no request context

        def save(answer: dict[str, Any]) -> None:
            saved.add_message(session_id, user_id, chat.document.id, question, answer)

        events = _answer_events(chat, question, save)
        return Response(
            stream_with_context(events),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/conversations")
    def list_conversations() -> Response:
        document_id = request.args.get("document_id") or None
        found = saved.for_owner(owner(), document_id)
        return jsonify(conversations=[c.to_json() for c in found])

    @app.post("/api/conversations/<conversation_id>/delete")
    def delete_conversation(conversation_id: str) -> Response:
        if not saved.delete(conversation_id, owner()):
            abort(404, "No such conversation.")
        with sessions_lock:
            open_session = sessions.get(conversation_id)
            if open_session is not None and open_session.owner == owner():
                del sessions[conversation_id]
        return jsonify(status="ok")

    # ---- helpers
    def _open(
        entry: DocumentEntry, conversation: Conversation | None
    ) -> tuple[str, list[dict[str, Any]]]:
        """Start a session for ``entry``: a new conversation, or a saved one with its
        memory restored. Returns the session id and the saved messages."""
        assert entry.pipeline is not None
        chat = ChatSession(entry.pipeline)
        messages: list[Message] = []
        if conversation is None:
            session_id = uuid.uuid4().hex
        else:
            session_id = conversation.id
            messages = saved.messages(conversation.id, owner())
            chat.turns = [Turn(m.question, strip_citations(m.answer["text"])) for m in messages]
        with sessions_lock:
            sessions[session_id] = _Session(entry, chat, owner())
            sessions.move_to_end(session_id)
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)  # least recently opened; reopened from disk
        return session_id, [{"question": m.question, "answer": m.answer} for m in messages]

    def _document(doc_id: str) -> DocumentEntry:
        entry = registry().get(doc_id)
        if entry is None:
            abort(404, "No such document.")
        return entry

    def _session(session_id: str) -> _Session:
        with sessions_lock:
            found = sessions.get(session_id)
        if found is None:
            # not open in memory (restart, or dropped beyond the cap): reopen it from disk
            conversation = saved.get(session_id, owner())
            entry = registry().get(conversation.document_id) if conversation else None
            if entry is not None and entry.status == "ready" and entry.pipeline is not None:
                _open(entry, conversation)
                with sessions_lock:
                    found = sessions.get(session_id)
        if found is None or found.owner != owner():
            abort(404, "No such conversation. Start a new one.")
        return found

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


def _answer_events(
    session: _Session, question: str, save: Callable[[dict[str, Any]], None]
) -> Iterator[str]:
    """Run the question in a worker thread and relay its tokens as they arrive.

    ``ChatSession.ask`` reports tokens through a callback; the queue turns that into the
    generator Flask streams from. An answered question is passed to ``save``; a failure
    to save is logged and doesn't cost the user the answer.
    """
    events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

    def work() -> None:
        try:
            with session.document.lock:
                answer = session.chat.ask(
                    question, on_token=lambda text: events.put(("token", {"text": text}))
                )
            result = answer_json(answer)
            try:
                save(result)
            except Exception:
                logger.exception("saving the conversation failed")
            events.put(("done", result))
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
