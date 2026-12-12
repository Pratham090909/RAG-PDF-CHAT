"""Settings for the web app, read from ``RAG_WEB_*`` environment variables or ``.env``.

Kept apart from ``Config`` on purpose: ``Config`` is saved next to evaluation results,
and the session secret must never end up in a results file.
"""

from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

GENERATE_SECRET = 'python -c "import secrets; print(secrets.token_hex(32))"'


class WebSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_WEB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        validate_assignment=True,
    )

    data_dir: Path = Path("data")  # PDFs; with accounts, one folder per user below it
    max_upload_mb: int = Field(default=50, gt=0)

    # accounts: off for the single-user local app, on for a deployment
    auth: bool = False
    users_db: Path = Path("data/users.db")
    # saved chats, in both modes; default: conversations.db in data_dir
    conversations_db: Path | None = None
    secret_key: SecretStr | None = None  # signs the session cookie
    session_days: int = Field(default=7, gt=0)
    secure_cookies: bool = False  # send the session cookie over HTTPS only
    trust_proxy: bool = False  # behind a reverse proxy that sets X-Forwarded-For/-Proto

    # limits per user, which protect the disk and the Groq quota
    max_documents_per_user: int = Field(default=20, gt=0)
    questions_per_hour: int = Field(default=60, gt=0)
    login_attempts: int = Field(default=5, gt=0)  # failures per 15 minutes before a pause

    @model_validator(mode="after")
    def _check_secret(self) -> "WebSettings":
        if self.auth:
            secret = self.secret_key.get_secret_value() if self.secret_key else ""
            if len(secret) < 32:
                raise ValueError(
                    "RAG_WEB_SECRET_KEY must be set to a random value of at least 32 "
                    f"characters when accounts are on. Generate one with: {GENERATE_SECRET}"
                )
        return self

    @property
    def conversations_path(self) -> Path:
        return self.conversations_db or self.data_dir / "conversations.db"

    def user_dir(self, user_id: int) -> Path:
        return self.data_dir / "users" / str(user_id)
