import pytest

from drone_agent import analyst


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """Tests never call the real API."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    analyst._replies.clear()
