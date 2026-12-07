import pytest
from pydantic import ValidationError

from rag_pdf import Config


def test_defaults():
    cfg = Config(_env_file=None)
    assert cfg.final_k == 8
    assert cfg.expand_queries is True
    assert cfg.api_key() is None


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("RAG_FINAL_K", "5")
    monkeypatch.setenv("RAG_EXPAND_QUERIES", "false")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    cfg = Config(_env_file=None)
    assert cfg.final_k == 5
    assert cfg.expand_queries is False
    assert cfg.api_key() == "gsk_test"


def test_keyword_arguments_beat_environment(monkeypatch):
    monkeypatch.setenv("RAG_FINAL_K", "5")
    assert Config(_env_file=None, final_k=3).final_k == 3


def test_reads_dotenv_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=from_file\nRAG_CHUNK_SIZE=500\nUNRELATED=1\n")
    cfg = Config(_env_file=env)
    assert cfg.api_key() == "from_file"
    assert cfg.chunk_size == 500


def test_api_key_is_hidden_in_repr():
    cfg = Config(_env_file=None, groq_api_key="secret-value")
    assert "secret-value" not in repr(cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"final_k": 0},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"bm25_weight": 0, "vector_weight": 0},
        {"temperature": -1},
        {"log_level": "LOUD"},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        Config(_env_file=None, **kwargs)
