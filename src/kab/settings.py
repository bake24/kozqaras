"""Секреты из .env. Значения ключей никогда не печатаются и не пишутся в результаты."""

from __future__ import annotations

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from kab.paths import ROOT

KNOWN_SECRETS = (
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
    "HF_TOKEN",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    openrouter_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    hf_token: SecretStr | None = None
    vllm_base_url: str | None = None
    vllm_api_key: SecretStr | None = None

    def get(self, env_name: str) -> str | None:
        """Значение по имени переменной (OPENAI_API_KEY и т. п.); пустая строка = None."""
        value = getattr(self, env_name.lower(), None)
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        return value or None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
