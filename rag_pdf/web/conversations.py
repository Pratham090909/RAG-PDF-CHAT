"""Saved conversations: each answered question, kept in SQLite so chats survive a restart.

A conversation belongs to one owner (a user id, or ``None`` in the local single-user app)
and one document. It is saved when its first question is answered, so opening a document
without asking anything leaves nothing behind. Every read and write is scoped by owner:
asking for another owner's conversation finds nothing.
"""

import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_TITLE_CHARS = 80
# per owner; the least recently used conversations beyond this are deleted
MAX_CONVERSATIONS = 200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    owner INTEGER,
    document_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS conversations_by_owner ON conversations (owner, updated);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages (conversation_id, id);
"""


@dataclass(frozen=True)
class Conversation:
    id: str
    document_id: str
    title: str
    created: float
    updated: float
    messages: int

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "title": self.title,
            "created": self.created,
            "updated": self.updated,
            "messages": self.messages,
        }


@dataclass(frozen=True)
class Message:
    question: str
    answer: dict[str, Any]  # as sent to the browser: text, found, sources


class ConversationStore:
    def __init__(self, path: str | Path, clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.Lock()  # one writer at a time; SQLite serialises anyway
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:  # commit, or roll back on error
                yield db
        finally:
            db.close()

    def add_message(
        self,
        conversation_id: str,
        owner: int | None,
        document_id: str,
        question: str,
        answer: dict[str, Any],
    ) -> None:
        """Save an answered question; the first one creates the conversation, titled
        after the question."""
        now = self._clock()
        with self._lock, self._db() as db:
            row = db.execute(
                "SELECT owner, document_id FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if row is None:
                title = " ".join(question.split())
                if len(title) > MAX_TITLE_CHARS:
                    title = title[: MAX_TITLE_CHARS - 1].rstrip() + "…"
                db.execute(
                    "INSERT INTO conversations (id, owner, document_id, title, created, updated)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (conversation_id, owner, document_id, title, now, now),
                )
            elif row["owner"] != owner or row["document_id"] != document_id:
                raise ValueError("conversation belongs to another owner or document")
            else:
                db.execute(
                    "UPDATE conversations SET updated = ? WHERE id = ?", (now, conversation_id)
                )
            db.execute(
                "INSERT INTO messages (conversation_id, question, answer, created)"
                " VALUES (?, ?, ?, ?)",
                (conversation_id, question, json.dumps(answer, ensure_ascii=False), now),
            )
            self._prune(db, owner)

    def for_owner(self, owner: int | None, document_id: str | None = None) -> list[Conversation]:
        """The owner's conversations, most recently used first."""
        query = (
            "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id)"
            " AS n FROM conversations c WHERE c.owner IS ?"
        )
        params: list[Any] = [owner]
        if document_id is not None:
            query += " AND c.document_id = ?"
            params.append(document_id)
        with self._db() as db:
            rows = db.execute(query + " ORDER BY c.updated DESC, c.rowid DESC", params)
            return [self._conversation(row) for row in rows.fetchall()]

    def get(self, conversation_id: str, owner: int | None) -> Conversation | None:
        with self._db() as db:
            row = db.execute(
                "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id)"
                " AS n FROM conversations c WHERE c.id = ? AND c.owner IS ?",
                (conversation_id, owner),
            ).fetchone()
        return self._conversation(row) if row else None

    def messages(self, conversation_id: str, owner: int | None) -> list[Message]:
        with self._db() as db:
            rows = db.execute(
                "SELECT m.question, m.answer FROM messages m"
                " JOIN conversations c ON c.id = m.conversation_id"
                " WHERE c.id = ? AND c.owner IS ? ORDER BY m.id",
                (conversation_id, owner),
            ).fetchall()
        return [Message(row["question"], json.loads(row["answer"])) for row in rows]

    def delete(self, conversation_id: str, owner: int | None) -> bool:
        with self._lock, self._db() as db:
            cursor = db.execute(
                "DELETE FROM conversations WHERE id = ? AND owner IS ?", (conversation_id, owner)
            )
            return cursor.rowcount > 0

    def delete_owner(self, owner: int) -> int:
        """Delete all of a user's conversations (when the account is deleted)."""
        with self._lock, self._db() as db:
            return db.execute("DELETE FROM conversations WHERE owner = ?", (owner,)).rowcount

    @staticmethod
    def _prune(db: sqlite3.Connection, owner: int | None) -> None:
        db.execute(
            "DELETE FROM conversations WHERE owner IS ? AND id NOT IN ("
            " SELECT id FROM conversations WHERE owner IS ?"
            " ORDER BY updated DESC, rowid DESC LIMIT ?)",
            (owner, owner, MAX_CONVERSATIONS),
        )

    @staticmethod
    def _conversation(row: sqlite3.Row) -> Conversation:
        return Conversation(
            id=row["id"],
            document_id=row["document_id"],
            title=row["title"],
            created=row["created"],
            updated=row["updated"],
            messages=row["n"],
        )
