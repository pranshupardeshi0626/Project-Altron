from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    PROJECT_NAME: str = "Adaptive AI Interview Platform"
    BOT_NAME: str = "Altron"
    VERSION: str = "1.0.0"
    ENVIRONMENT: Literal["development", "staging", "production", "test"] = "development"
    DEBUG: bool = False

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: Literal["console", "json"] = "console"

    # Database
    DATABASE_URL: str = (
        "postgresql+psycopg2://postgres:postgres@localhost:5432/adaptive_ai_interview_platform"
    )
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    AUTO_CREATE_TABLES: bool = True

    # LLM Provider ("auto", "bedrock", "gemini")
    LLM_PROVIDER: Literal["auto", "bedrock", "gemini"] = "auto"

    # Google Gemini LLM
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.6-flash"
    GEMINI_FALLBACK_MODEL: str = ""
    GEMINI_FALLBACK_MODELS: list[str] = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]

    # Amazon Bedrock LLM
    AWS_REGION: str = "us-east-1"
    BEDROCK_MODEL_ID: str = "us.amazon.nova-pro-v1:0"
    BEDROCK_FALLBACK_MODELS: list[str] = [
        "us.amazon.nova-lite-v1:0",
        "us.anthropic.claude-3-5-haiku-20241022-v1:0",
        "us.meta.llama3-3-70b-instruct-v1:0",
    ]
    BEDROCK_MAX_TOKENS: int = 2048
    BEDROCK_TEMPERATURE: float = 0.3
    BEDROCK_CONNECT_TIMEOUT: int = 10
    BEDROCK_READ_TIMEOUT: int = 60
    BEDROCK_ENDPOINT_URL: str = ""

    LLM_MAX_RETRIES: int = 2
    LLM_MODEL_COOLDOWN_SECONDS: int = 60

    # RAG & Storage
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    CHROMA_PATH: Path = Path("vector_store")
    UPLOAD_DIR: Path = Path("documents")
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_UPLOAD_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt")
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # HTTP / CORS
    CORS_ORIGINS: list[str] = ["http://localhost:8501", "http://127.0.0.1:8501"]

    @staticmethod
    def _parse_list_value(value: object, default: list[str]) -> list[str]:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                import json

                return [str(v).strip() for v in json.loads(stripped) if str(v).strip()]
            return [item.strip() for item in stripped.split(",") if item.strip()]
        if isinstance(value, (list, tuple)):
            return [str(v).strip() for v in value if str(v).strip()]
        return list(default)

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        return cls._parse_list_value(
            value, ["http://localhost:8501", "http://127.0.0.1:8501"]
        )

    @field_validator("GEMINI_FALLBACK_MODELS", mode="before")
    @classmethod
    def _parse_fallback_models(cls, value: object) -> list[str]:
        return cls._parse_list_value(
            value, ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
        )

    @field_validator("BEDROCK_FALLBACK_MODELS", mode="before")
    @classmethod
    def _parse_bedrock_fallback_models(cls, value: object) -> list[str]:
        return cls._parse_list_value(
            value,
            [
                "us.amazon.nova-lite-v1:0",
                "us.anthropic.claude-3-5-haiku-20241022-v1:0",
                "us.meta.llama3-3-70b-instruct-v1:0",
            ],
        )

    @staticmethod
    def _dedupe_models(candidates: list[str]) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for name in candidates:
            cleaned = (name or "").strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)
        return ordered

    def get_gemini_models(self) -> list[str]:
        """Return ordered, deduplicated Gemini models to try."""
        return self._dedupe_models(
            [self.GEMINI_MODEL, self.GEMINI_FALLBACK_MODEL, *self.GEMINI_FALLBACK_MODELS]
        )

    def get_bedrock_models(self) -> list[str]:
        """Return ordered, deduplicated Amazon Bedrock model IDs to try."""
        return self._dedupe_models([self.BEDROCK_MODEL_ID, *self.BEDROCK_FALLBACK_MODELS])

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


settings = get_settings()
