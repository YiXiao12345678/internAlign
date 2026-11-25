"""
Shared test setup for the web app (backend/).

pytest imports this file before any test module, so the environment is pointed at
throwaway paths *before* `backend.config` is first imported. That keeps tests away
from the real database, the real uploads folder and anything in your .env (values
already in the environment win over .env, so a real OPENAI_API_KEY is never read).
"""
import json
import os
import tempfile
import uuid
from pathlib import Path

import pytest

from tests.helpers import PASSWORD, POSTINGS, RESUME

TMP = Path(tempfile.mkdtemp(prefix="internalign-tests-"))
os.environ["DATABASE_URL"] = f"sqlite:///{TMP / 'test.db'}"
os.environ["UPLOAD_DIR"] = str(TMP / "uploads")
os.environ["POSTINGS_PATH"] = str(TMP / "postings.jsonl")
os.environ["INTERNALIGN_SECRET_KEY"] = "test-secret-key-only-used-by-pytest-0123456789"
# Pin the other settings a teammate might override in .env, so tests behave the same everywhere.
os.environ["CORS_ORIGINS"] = "http://localhost:5173"
os.environ["MAX_RESUME_BYTES"] = str(5 * 1024 * 1024)
os.environ["TOKEN_EXPIRE_MINUTES"] = "480"

(TMP / "postings.jsonl").write_text("\n".join(json.dumps(p) for p in POSTINGS) + "\n", encoding="utf-8")


@pytest.fixture(scope="session")
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from backend.api import app

    return TestClient(app)


@pytest.fixture()
def make_user(client):
    """Factory: sign up + log in a brand-new user and return {"email", "headers"}."""

    def _make(prefix="user"):
        email = f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
        created = client.post("/signup", json={"name": prefix.title(), "email": email, "password": PASSWORD})
        assert created.status_code == 201, created.text
        token = client.post("/login", json={"email": email, "password": PASSWORD}).json()["access_token"]
        return {"email": email, "headers": {"Authorization": f"Bearer {token}"}}

    return _make


@pytest.fixture()
def auth(make_user):
    """Auth headers for a fresh user who has not uploaded a resume."""
    return make_user()["headers"]


@pytest.fixture()
def auth_with_resume(client, auth):
    """Auth headers for a fresh user whose active resume is RESUME."""
    response = client.post("/resume", headers=auth, files={"file": ("resume.txt", RESUME.encode(), "text/plain")})
    assert response.status_code == 201, response.text
    return auth
