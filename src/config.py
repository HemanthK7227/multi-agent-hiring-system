"""Centralized, validated configuration."""
import os
from dataclasses import dataclass


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Config:
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"

    @classmethod
    def load(cls) -> "Config":
        if not os.environ.get("OPENAI_API_KEY"):
            raise ConfigError(
                "Missing required environment variable: OPENAI_API_KEY. "
                "Copy .env.example to .env and fill it in."
            )
        return cls(
            openai_api_key=os.environ["OPENAI_API_KEY"],
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        )
