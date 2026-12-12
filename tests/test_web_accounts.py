"""Accounts mode of the web app: sign-in, per-user data, limits. Offline, fake models."""

import io
import re
import sqlite3
import sys

import pytest
from pydantic import ValidationError

from rag_pdf import RAGPipeline
from rag_pdf.cli import main
from rag_pdf.retriever import Reranker
from rag_pdf.web import create_app
from rag_pdf.web.accounts import AccountError, UserStore
from rag_pdf.web.conversations import ConversationStore
from rag_pdf.web.limits import SlidingWindow
from rag_pdf.web.settings import WebSettings

from .conftest import FakeLLM, HashEmbeddings, OverlapScorer, build_pdf
from .test_web import ImmediateExecutor

HEADERS = {"X-Requested-With": "rag-pdf"}
SECRET = "s" * 64
PASSWORD = "correct horse battery"


# ---------------------------------------------------------------- account store


@pytest.fixture
def store(tmp_path):
    return UserStore(tmp_path / "users.db")


class TestUserStore:
    def test_add_and_authenticate(self, store):
        user = store.add("Alice", PASSWORD)
        assert user.username == "alice"  # usernames are case-insensitive
        assert store.authenticate("ALICE", PASSWORD) == user
        assert store.authenticate("alice", "wrong password!") is None
        assert store.authenticate("nobody", PASSWORD) is None

    def test_passwords_are_stored_hashed(self, store, tmp_path):
        store.add("alice", PASSWORD)
        with sqlite3.connect(tmp_path / "users.db") as db:
            (stored,) = db.execute("SELECT password_hash FROM users").fetchone()
        assert PASSWORD not in stored and stored.startswith("scrypt:")

    @pytest.mark.parametrize("name", ["ab", "has space", "../etc", "-dash", "x" * 33])
    def test_bad_usernames_are_refused(self, store, name):
        with pytest.raises(AccountError, match="Usernames"):
            store.add(name, PASSWORD)

    def test_short_password_is_refused(self, store):
        with pytest.raises(AccountError, match="at least 10"):
            store.add("alice", "short")

    def test_duplicate_is_refused(self, store):
        store.add("alice", PASSWORD)
        with pytest.raises(AccountError, match="already exists"):
            store.add("ALICE", PASSWORD)

    def test_new_password_changes_the_session_token(self, store):
        before = store.add("alice", PASSWORD)
        store.set_password("alice", "another long password")
        after = store.find("alice")
        assert after is not None and after.session_token != before.session_token
        assert store.authenticate("alice", PASSWORD) is None

    def test_ids_of_deleted_users_are_not_reused(self, store):
        first = store.add("alice", PASSWORD)
        store.delete("alice")
        assert store.add("bob", PASSWORD).id != first.id  # bob must not get alice's folder

    def test_list_and_errors_for_unknown_users(self, store):
        store.add("bob", PASSWORD)
        store.add("alice", PASSWORD)
        assert [name for name, _ in store.list()] == ["alice", "bob"]
        with pytest.raises(AccountError):
            store.delete("carol")
        with pytest.raises(AccountError):
            store.set_password("carol", PASSWORD)


class TestSettings:
    def test_accounts_need_a_long_secret(self):
        with pytest.raises(ValidationError, match="RAG_WEB_SECRET_KEY"):
            WebSettings(_env_file=None, auth=True)
        with pytest.raises(ValidationError, match="RAG_WEB_SECRET_KEY"):
            WebSettings(_env_file=None, auth=True, secret_key="too short")
        assert WebSettings(_env_file=None, auth=True, secret_key=SECRET).auth


class TestSlidingWindow:
    def test_limit_and_expiry(self):
        now = [1000.0]
        window = SlidingWindow(2, 60, clock=lambda: now[0])
        assert window.attempt("k") == 0 and window.attempt("k") == 0
        assert window.attempt("k") == 60  # full: wait for the oldest to expire
        now[0] += 30
        assert window.retry_after(["k"]) == 30
        now[0] += 31
        assert window.attempt("k") == 0

    def test_record_and_clear(self):
        window = SlidingWindow(1, 60, clock=lambda: 0.0)
        window.record(["a", "b"])
        assert window.retry_after(["a"]) == 60 and window.retry_after(["c"]) == 0
        window.clear(["a"])
        assert window.retry_after(["a"]) == 0 and window.retry_after(["b"]) == 60


# ---------------------------------------------------------------- the app with accounts


@pytest.fixture
def make_app(tmp_path, config):
    def _make(**overrides):
        settings = WebSettings(
            _env_file=None,
            auth=True,
            secret_key=SECRET,
            data_dir=tmp_path / "data",
            users_db=tmp_path / "users.db",
            max_upload_mb=1,
            **overrides,
        )

        def factory():
            return RAGPipeline(
                config.model_copy(update={"expand_queries": False}),
                embeddings=HashEmbeddings(),
                reranker=Reranker("unused", model=OverlapScorer()),
                llm=FakeLLM(),
            )

        app = create_app(config, settings, pipeline_factory=factory, executor=ImmediateExecutor())
        app.testing = True
        users = app.extensions["rag_pdf"]["users"]
        users.add("alice", PASSWORD)
        users.add("bob", PASSWORD)
        return app

    return _make


@pytest.fixture
def app(make_app):
    return make_app()


def csrf_token(client) -> str:
    page = client.get("/login").get_data(as_text=True)
    match = re.search(r'name="csrf" value="([^"]+)"', page)
    assert match, page
    return match.group(1)


def sign_in(client, username="alice", password=PASSWORD):
    return client.post(
        "/login", data={"csrf": csrf_token(client), "username": username, "password": password}
    )


def signed_in(app, username="alice"):
    client = app.test_client()
    assert sign_in(client, username).status_code == 302
    return client


@pytest.fixture
def pdf_bytes(tmp_path) -> bytes:
    return build_pdf(tmp_path / "r.pdf", ["Total revenues 94,827", "Austin Texas"]).read_bytes()


def upload(client, data: bytes, name="report.pdf"):
    return client.post(
        "/api/documents",
        headers=HEADERS,
        data={"file": (io.BytesIO(data), name)},
        content_type="multipart/form-data",
    )


def start_session(client, pdf_bytes) -> str:
    doc = upload(client, pdf_bytes).get_json()
    reply = client.post("/api/sessions", headers=HEADERS, json={"document_id": doc["id"]})
    assert reply.status_code == 201, reply.get_json()
    return reply.get_json()["session_id"]


def ask(client, session_id, question="total revenues?"):
    return client.post(
        f"/api/sessions/{session_id}/ask", headers=HEADERS, json={"question": question}
    )


class TestSignIn:
    def test_pages_redirect_and_api_answers_401_when_signed_out(self, app):
        client = app.test_client()
        page = client.get("/")
        assert page.status_code == 302 and page.headers["Location"].endswith("/login")
        api = client.get("/api/documents")
        assert api.status_code == 401 and api.get_json()["error"] == "Please sign in."
        assert client.get("/api/health").status_code == 200
        assert client.get("/static/app.js").status_code == 200

    def test_sign_in_and_out(self, app):
        client = app.test_client()
        reply = sign_in(client)
        assert reply.status_code == 302 and reply.headers["Location"].endswith("/")
        page = client.get("/").get_data(as_text=True)
        assert "Signed in as" in page and "alice" in page
        assert client.get("/api/documents").status_code == 200
        assert client.post("/logout").status_code == 403  # needs the API header
        assert client.post("/logout", headers=HEADERS).status_code == 200
        assert client.get("/api/documents").status_code == 401

    def test_wrong_password(self, app):
        client = app.test_client()
        reply = sign_in(client, password="not the password")
        assert reply.status_code == 401
        assert "Wrong username or password." in reply.get_data(as_text=True)
        assert client.get("/api/documents").status_code == 401

    def test_unknown_user_gets_the_same_message(self, app):
        reply = sign_in(app.test_client(), username="mallory")
        assert reply.status_code == 401
        assert "Wrong username or password." in reply.get_data(as_text=True)

    def test_form_needs_its_csrf_token(self, app):
        client = app.test_client()
        client.get("/login")
        reply = client.post("/login", data={"username": "alice", "password": PASSWORD})
        assert reply.status_code == 400
        assert client.get("/api/documents").status_code == 401

    def test_repeated_failures_pause_sign_in(self, make_app):
        app = make_app(login_attempts=3)
        client = app.test_client()
        for _ in range(3):
            assert sign_in(client, password="wrong password!").status_code == 401
        reply = sign_in(client)  # even the right password waits
        assert reply.status_code == 429
        assert "Too many failed sign-ins" in reply.get_data(as_text=True)
        assert sign_in(app.test_client(), "bob").status_code == 302  # others unaffected

    def test_new_password_signs_out_existing_sessions(self, app):
        client = signed_in(app)
        app.extensions["rag_pdf"]["users"].set_password("alice", "a brand new password")
        assert client.get("/api/documents").status_code == 401

    def test_deleted_account_is_signed_out(self, app):
        client = signed_in(app)
        app.extensions["rag_pdf"]["users"].delete("alice")
        assert client.get("/api/documents").status_code == 401

    def test_signed_in_user_is_sent_from_login_to_the_app(self, app):
        reply = signed_in(app).get("/login")
        assert reply.status_code == 302 and reply.headers["Location"].endswith("/")

    def test_cookie_and_cache_headers(self, make_app):
        client = make_app(secure_cookies=True).test_client()
        cookie = sign_in(client).headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "Secure" in cookie and "SameSite=Lax" in cookie
        assert client.get("/").headers["Cache-Control"] == "no-store"


class TestPerUserData:
    def test_documents_are_private(self, app, pdf_bytes, tmp_path):
        alice, bob = signed_in(app, "alice"), signed_in(app, "bob")
        doc = upload(alice, pdf_bytes).get_json()
        alice_id = app.extensions["rag_pdf"]["users"].find("alice").id
        assert (tmp_path / "data" / "users" / str(alice_id) / "report.pdf").is_file()
        assert [d["id"] for d in alice.get("/api/documents").get_json()["documents"]] == [doc["id"]]
        assert bob.get("/api/documents").get_json()["documents"] == []
        assert bob.get(f"/api/documents/{doc['id']}").status_code == 404
        reply = bob.post("/api/sessions", headers=HEADERS, json={"document_id": doc["id"]})
        assert reply.status_code == 404

    def test_conversations_are_private(self, app, pdf_bytes):
        alice, bob = signed_in(app, "alice"), signed_in(app, "bob")
        session_id = start_session(alice, pdf_bytes)
        assert ask(bob, session_id).status_code == 404
        reset = bob.post(f"/api/sessions/{session_id}/reset", headers=HEADERS)
        assert reset.status_code == 404
        assert ask(alice, session_id).status_code == 200

    def test_saved_conversations_are_private(self, app, pdf_bytes):
        alice, bob = signed_in(app, "alice"), signed_in(app, "bob")
        session_id = start_session(alice, pdf_bytes)
        ask(alice, session_id).get_data()
        [conversation] = alice.get("/api/conversations").get_json()["conversations"]

        assert bob.get("/api/conversations").get_json()["conversations"] == []
        doc = upload(bob, pdf_bytes).get_json()  # the same PDF, so the same document id
        reopen = {"document_id": doc["id"], "conversation_id": conversation["id"]}
        assert bob.post("/api/sessions", headers=HEADERS, json=reopen).status_code == 404
        delete = bob.post(f"/api/conversations/{conversation['id']}/delete", headers=HEADERS)
        assert delete.status_code == 404
        assert len(alice.get("/api/conversations").get_json()["conversations"]) == 1

    def test_same_pdf_for_two_users(self, app, pdf_bytes):
        alice, bob = signed_in(app, "alice"), signed_in(app, "bob")
        assert upload(alice, pdf_bytes).status_code == 201
        assert upload(bob, pdf_bytes).status_code == 201
        assert len(bob.get("/api/documents").get_json()["documents"]) == 1


class TestLimits:
    def test_questions_per_hour(self, make_app, pdf_bytes):
        app = make_app(questions_per_hour=2)
        alice = signed_in(app)
        session_id = start_session(alice, pdf_bytes)
        assert ask(alice, session_id).status_code == 200
        assert ask(alice, session_id).status_code == 200
        third = ask(alice, session_id)
        assert third.status_code == 429 and "2 questions" in third.get_json()["error"]
        bob = signed_in(app, "bob")
        assert ask(bob, start_session(bob, pdf_bytes)).status_code == 200

    def test_documents_per_user(self, make_app, pdf_bytes, tmp_path):
        alice = signed_in(make_app(max_documents_per_user=1))
        assert upload(alice, pdf_bytes).status_code == 201
        other = build_pdf(tmp_path / "o.pdf", ["Another document"]).read_bytes()
        reply = upload(alice, other, "other.pdf")
        assert reply.status_code == 400 and "up to 1 documents" in reply.get_json()["error"]


class TestLocalMode:
    def test_login_and_logout_are_not_available(self, config, tmp_path):
        app = create_app(
            config,
            WebSettings(_env_file=None, data_dir=tmp_path),
            pipeline_factory=lambda: None,  # type: ignore[arg-type,return-value]
            executor=ImmediateExecutor(),
        )
        client = app.test_client()
        assert client.get("/login").status_code == 302
        assert client.post("/logout", headers=HEADERS).status_code == 404
        assert client.get("/api/documents").status_code == 200  # no sign-in needed
        assert "runs locally" in client.get("/").get_data(as_text=True)


# ---------------------------------------------------------------- command line


class TestUsersCommand:
    def _run(self, monkeypatch, tmp_path, *args, password=None):
        if password is not None:
            monkeypatch.setattr(sys, "stdin", io.StringIO(password + "\n"))
        monkeypatch.setenv("RAG_WEB_USERS_DB", str(tmp_path / "users.db"))
        monkeypatch.setenv("RAG_WEB_DATA_DIR", str(tmp_path / "data"))
        return main(["users", *args])

    def test_add_list_set_password_delete(self, monkeypatch, tmp_path, capsys):
        assert self._run(monkeypatch, tmp_path, "add", "alice", "--password-stdin",
                         password=PASSWORD) == 0  # fmt: skip
        assert "Created alice." in capsys.readouterr().out
        store = UserStore(tmp_path / "users.db")
        assert store.authenticate("alice", PASSWORD) is not None

        assert self._run(monkeypatch, tmp_path, "list") == 0
        assert "alice" in capsys.readouterr().out

        new = "a different password"
        assert self._run(monkeypatch, tmp_path, "set-password", "alice", "--password-stdin",
                         password=new) == 0  # fmt: skip
        assert store.authenticate("alice", new) is not None

        alice_id = store.find("alice").id
        folder = tmp_path / "data" / "users" / str(alice_id)
        folder.mkdir(parents=True)
        (folder / "x.pdf").write_bytes(b"%PDF-")
        chats = ConversationStore(tmp_path / "data" / "conversations.db")
        chats.add_message("c1", alice_id, "doc", "q", {"text": "a"})
        chats.add_message("c2", 999, "doc", "q", {"text": "a"})  # someone else's
        assert self._run(monkeypatch, tmp_path, "delete", "alice") == 0
        assert store.find("alice") is None and not folder.exists()
        assert chats.for_owner(alice_id) == [] and len(chats.for_owner(999)) == 1

    def test_errors_exit_with_a_message(self, monkeypatch, tmp_path, capsys):
        assert self._run(monkeypatch, tmp_path, "add", "alice", "--password-stdin",
                         password="short") == 1  # fmt: skip
        assert "at least 10" in capsys.readouterr().err
        assert self._run(monkeypatch, tmp_path, "delete") == 1
        assert "needs a username" in capsys.readouterr().err

    def test_works_even_when_the_server_secret_is_missing(self, monkeypatch, tmp_path):
        monkeypatch.setenv("RAG_WEB_AUTH", "true")  # but no RAG_WEB_SECRET_KEY
        assert self._run(monkeypatch, tmp_path, "list") == 0


class TestServeCommand:
    def test_refuses_a_network_address_without_sign_in(self, monkeypatch, capsys):
        started = []
        monkeypatch.setattr("flask.Flask.run", lambda *a, **k: started.append(1))
        assert main(["serve", "--host", "0.0.0.0"]) == 1
        assert "Refusing to listen on 0.0.0.0 without sign-in" in capsys.readouterr().err
        assert started == []

    def test_auth_needs_a_secret(self, monkeypatch, capsys):
        monkeypatch.setattr("flask.Flask.run", lambda *a, **k: None)
        assert main(["serve", "--auth"]) == 1
        assert "RAG_WEB_SECRET_KEY" in capsys.readouterr().err

    def test_auth_on_a_network_address_starts(self, monkeypatch, tmp_path, capsys):
        started = []
        monkeypatch.setattr("flask.Flask.run", lambda *a, **k: started.append(k["host"]))
        monkeypatch.setenv("RAG_WEB_SECRET_KEY", SECRET)
        monkeypatch.setenv("RAG_WEB_USERS_DB", str(tmp_path / "users.db"))
        assert main(["serve", "--auth", "--host", "0.0.0.0"]) == 0
        assert started == ["0.0.0.0"]
        assert "sign-in required" in capsys.readouterr().out


def test_wsgi_module_builds_the_app_from_the_environment(monkeypatch, tmp_path):
    import importlib

    monkeypatch.setenv("RAG_WEB_AUTH", "true")
    monkeypatch.setenv("RAG_WEB_SECRET_KEY", SECRET)
    monkeypatch.setenv("RAG_WEB_USERS_DB", str(tmp_path / "users.db"))
    monkeypatch.setenv("RAG_WEB_DATA_DIR", str(tmp_path / "data"))
    import rag_pdf.web.wsgi as wsgi

    wsgi = importlib.reload(wsgi)
    client = wsgi.app.test_client()
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/documents").status_code == 401  # sign-in is on
