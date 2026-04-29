"""Application settings loaded from environment variables via pydantic-settings."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration for sec-brain, sourced from .env or environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------
    # OpenAI
    # ------------------------------------------------------------------
    openai_api_key: str = Field(..., description="OpenAI API key")
    openai_model: str = Field(
        "gpt-4o", description="Model to use for completions (e.g. gpt-4o, gpt-4-turbo)"
    )
    openai_embedding_model: str = Field(
        "text-embedding-3-small",
        description="Model to use for embeddings (text-embedding-3-small or text-embedding-3-large)",
    )

    # ------------------------------------------------------------------
    # Microsoft Graph API (for Outlook + Teams)
    # ------------------------------------------------------------------
    graph_client_id: str = Field("", description="Azure AD app registration client ID")
    graph_client_secret: str = Field("", description="Azure AD app registration client secret")
    graph_tenant_id: str = Field("", description="Azure AD tenant ID")

    # ------------------------------------------------------------------
    # Obsidian vault
    # ------------------------------------------------------------------
    obsidian_vault_path: Path = Field(
        Path.home() / "Documents" / "Obsidian" / "SecBrain",
        description="Absolute path to the local Obsidian vault",
    )

    # ------------------------------------------------------------------
    # Behaviour tuning
    # ------------------------------------------------------------------
    max_summary_tokens: int = Field(500, description="Max tokens for AI-generated summaries")
    sync_email_interval_minutes: int = Field(
        15, description="How often to poll Outlook for new emails"
    )
    sync_teams_interval_minutes: int = Field(
        30, description="How often to poll Teams for new messages"
    )
    log_level: str = Field("INFO", description="Logging level (DEBUG, INFO, WARNING, ERROR)")


def get_settings() -> "Settings":
    """Return the singleton Settings instance, loaded lazily on first call."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


_settings: "Settings | None" = None


class _SettingsProxy:
    """Proxy that defers Settings instantiation until an attribute is accessed.

    This allows ``from sec_brain.config import settings`` to work at import
    time even when the .env file does not yet exist, without raising a
    ValidationError on startup (e.g. when running ``sec-brain --help``).
    """

    def __getattr__(self, name: str) -> object:
        return getattr(get_settings(), name)


# Module-level singleton — import this everywhere
settings: Settings = _SettingsProxy()  # type: ignore[assignment]
