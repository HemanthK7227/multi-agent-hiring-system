import pytest

from src.config import Config, ConfigError


def test_config_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        Config.load()


def test_config_success(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    config = Config.load()
    assert config.openai_model == "gpt-4o-mini"
