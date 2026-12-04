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
os.environ["CORS_ORIGINS"] = "http://localhost:5173"
os.environ["MAX_RESUME_BYTES"] = str(5 * 1024 * 1024)
os.environ["TOKEN_EXPIRE_MINUTES"] = "480"

(TMP / "postings.jsonl").write_text("\n".join(json.dumps(p) for p in POSTINGS) + "\n", encoding="utf-8")


# Provides a test client with a temporary database
@pytest.fixture(scope="session")
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from backend.api import app

    return TestClient(app)


# Factory: sign up + log in a brand-new user and return {"email", "headers"}
@pytest.fixture()
def make_user(client):
    # Creates and signs in a new user
    def _make(prefix="user"):
        email = f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
        created = client.post("/signup", json={"name": prefix.title(), "email": email, "password": PASSWORD})
        assert created.status_code == 201, created.text
        token = client.post("/login", json={"email": email, "password": PASSWORD}).json()["access_token"]
        return {"email": email, "headers": {"Authorization": f"Bearer {token}"}}

    return _make


# Auth headers for a fresh user who has not uploaded a resume
@pytest.fixture()
def auth(make_user):
    return make_user()["headers"]


# Auth headers for a fresh user whose active resume is RESUME
@pytest.fixture()
def auth_with_resume(client, auth):
    response = client.post("/resume", headers=auth, files={"file": ("resume.txt", RESUME.encode(), "text/plain")})
    assert response.status_code == 201, response.text
    return auth
