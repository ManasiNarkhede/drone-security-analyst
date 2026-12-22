import pytest


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """Tests never call the real API."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
