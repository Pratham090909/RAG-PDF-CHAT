"""ConversationStore: saved chats in SQLite, scoped by owner."""

import itertools

import pytest

from rag_pdf.web import conversations as conversations_module
from rag_pdf.web.conversations import ConversationStore

ANSWER = {"text": "It is 42 [1].", "found": True, "sources": [{"ref": 1, "page": 2}]}


@pytest.fixture
def store(tmp_path):
    ticks = itertools.count(1000)
    return ConversationStore(tmp_path / "chats.db", clock=lambda: float(next(ticks)))


def test_first_answer_creates_the_conversation(store):
    assert store.for_owner(1) == []
    store.add_message("c1", 1, "doc", "What is the answer?", ANSWER)
    store.add_message("c1", 1, "doc", "And why?", ANSWER)
    [conversation] = store.for_owner(1)
    assert (conversation.id, conversation.title, conversation.messages) == (
        "c1",
        "What is the answer?",
        2,
    )
    assert [m.question for m in store.messages("c1", 1)] == ["What is the answer?", "And why?"]
    assert store.messages("c1", 1)[0].answer == ANSWER


def test_most_recently_used_first_and_filter_by_document(store):
    store.add_message("a", 1, "doc1", "first", ANSWER)
    store.add_message("b", 1, "doc2", "second", ANSWER)
    store.add_message("a", 1, "doc1", "first again", ANSWER)
    assert [c.id for c in store.for_owner(1)] == ["a", "b"]
    assert [c.id for c in store.for_owner(1, "doc2")] == ["b"]


def test_owners_only_see_their_own(store):
    store.add_message("alice-chat", 1, "doc", "q", ANSWER)
    store.add_message("local-chat", None, "doc", "q", ANSWER)
    assert [c.id for c in store.for_owner(2)] == []
    assert [c.id for c in store.for_owner(None)] == ["local-chat"]
    assert store.get("alice-chat", 2) is None
    assert store.messages("alice-chat", 2) == []
    assert store.delete("alice-chat", 2) is False
    assert store.get("alice-chat", 1) is not None


def test_cannot_write_into_another_owners_conversation(store):
    store.add_message("c1", 1, "doc", "q", ANSWER)
    with pytest.raises(ValueError):
        store.add_message("c1", 2, "doc", "q", ANSWER)
    with pytest.raises(ValueError):
        store.add_message("c1", 1, "other-doc", "q", ANSWER)


def test_long_questions_make_short_titles(store):
    store.add_message("c1", 1, "doc", "word " * 40 + "\n\nend", ANSWER)
    title = store.get("c1", 1).title
    assert len(title) <= conversations_module.MAX_TITLE_CHARS
    assert title.endswith("…") and "\n" not in title


def test_delete_and_delete_owner(store):
    store.add_message("a", 1, "doc", "q", ANSWER)
    store.add_message("b", 1, "doc", "q", ANSWER)
    store.add_message("c", 2, "doc", "q", ANSWER)
    assert store.delete("a", 1) is True
    assert store.messages("a", 1) == []
    assert store.delete_owner(1) == 1
    assert store.for_owner(1) == [] and len(store.for_owner(2)) == 1


def test_oldest_conversations_beyond_the_cap_are_dropped(store, monkeypatch):
    monkeypatch.setattr(conversations_module, "MAX_CONVERSATIONS", 2)
    for name in ("old", "middle", "new"):
        store.add_message(name, 1, "doc", "q", ANSWER)
    store.add_message("other-owner", 2, "doc", "q", ANSWER)
    assert [c.id for c in store.for_owner(1)] == ["new", "middle"]
    assert store.messages("old", 1) == []
    assert len(store.for_owner(2)) == 1


def test_survives_reopening_the_database(tmp_path):
    ConversationStore(tmp_path / "chats.db").add_message("c1", None, "doc", "q", ANSWER)
    assert [c.id for c in ConversationStore(tmp_path / "chats.db").for_owner(None)] == ["c1"]
