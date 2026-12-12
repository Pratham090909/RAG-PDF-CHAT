"""User accounts in a small SQLite database.

Passwords are stored as Werkzeug scrypt hashes, never in plain text. Accounts are
created by the administrator from the command line (``rag-pdf users add``); there is no
public sign-up, so nobody else can create an account and spend the Groq quota.
"""

import hashlib
import re
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")
MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 200


class AccountError(ValueError):
    """An account operation was refused (bad username, weak password, duplicate...)."""


@dataclass(frozen=True)
class User:
    id: int
    username: str
    # Changes whenever the password changes. Sessions remember it, so a new password
    # (or a deleted account) signs the user out everywhere.
    session_token: str


def _session_token(password_hash: str) -> str:
    return hashlib.sha256(password_hash.encode()).hexdigest()[:24]


def normalize_username(username: str) -> str:
    return username.strip().lower()


def check_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AccountError(f"Passwords need at least {MIN_PASSWORD_LENGTH} characters.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise AccountError(f"Passwords can have at most {MAX_PASSWORD_LENGTH} characters.")


class UserStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._dummy_hash: str | None = None
        self._dummy_lock = threading.Lock()
        with self._db() as db:
            # AUTOINCREMENT: ids are never reused, so a new account can't inherit the
            # folder of a deleted one
            db.execute(
                "CREATE TABLE IF NOT EXISTS users ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " username TEXT NOT NULL UNIQUE,"
                " password_hash TEXT NOT NULL,"
                " created_at TEXT NOT NULL)"
            )

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """One short-lived connection per operation: safe across request threads."""
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:  # commit on success, roll back on error
                yield db

    # ---- administration (command line)
    def add(self, username: str, password: str) -> User:
        username = normalize_username(username)
        if not USERNAME_RE.match(username):
            raise AccountError(
                "Usernames are 3 to 32 characters: lowercase letters, digits, '.', '_' "
                "or '-', starting with a letter or digit."
            )
        check_password(password)
        password_hash = generate_password_hash(password)
        try:
            with self._db() as db:
                cursor = db.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (username, password_hash, datetime.now(UTC).isoformat(timespec="seconds")),
                )
        except sqlite3.IntegrityError:
            raise AccountError(f"The user {username!r} already exists.") from None
        assert cursor.lastrowid is not None
        return User(cursor.lastrowid, username, _session_token(password_hash))

    def set_password(self, username: str, password: str) -> None:
        check_password(password)
        with self._db() as db:
            cursor = db.execute(
                "UPDATE users SET password_hash = ? WHERE username = ?",
                (generate_password_hash(password), normalize_username(username)),
            )
        if cursor.rowcount == 0:
            raise AccountError(f"No user called {username!r}.")

    def delete(self, username: str) -> User:
        user = self.find(username)
        if user is None:
            raise AccountError(f"No user called {username!r}.")
        with self._db() as db:
            db.execute("DELETE FROM users WHERE id = ?", (user.id,))
        return user

    def list(self) -> list[tuple[str, str]]:
        """(username, created_at) for every account."""
        with self._db() as db:
            rows = db.execute("SELECT username, created_at FROM users ORDER BY username")
            return [(row["username"], row["created_at"]) for row in rows]

    # ---- lookups (web app)
    def find(self, username: str) -> User | None:
        with self._db() as db:
            row = db.execute(
                "SELECT id, username, password_hash FROM users WHERE username = ?",
                (normalize_username(username),),
            ).fetchone()
        return self._user(row)

    def get(self, user_id: int) -> User | None:
        with self._db() as db:
            row = db.execute(
                "SELECT id, username, password_hash FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return self._user(row)

    def authenticate(self, username: str, password: str) -> User | None:
        if len(password) > MAX_PASSWORD_LENGTH:
            return None
        with self._db() as db:
            row = db.execute(
                "SELECT id, username, password_hash FROM users WHERE username = ?",
                (normalize_username(username),),
            ).fetchone()
        if row is None:
            # check a hash anyway, so an unknown username takes as long to reject as a
            # wrong password and the response time doesn't reveal which accounts exist
            check_password_hash(self._dummy(), password)
            return None
        if not check_password_hash(row["password_hash"], password):
            return None
        return self._user(row)

    def _dummy(self) -> str:
        with self._dummy_lock:
            if self._dummy_hash is None:
                self._dummy_hash = generate_password_hash("not a real password")
            return self._dummy_hash

    @staticmethod
    def _user(row: sqlite3.Row | None) -> User | None:
        if row is None:
            return None
        return User(row["id"], row["username"], _session_token(row["password_hash"]))
