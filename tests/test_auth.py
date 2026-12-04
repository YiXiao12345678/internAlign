from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.helpers import PASSWORD, POSTINGS, RESUME

PROTECTED_ROUTES = ["/me", "/postings", "/postings/t:1", "/resume", "/matches", "/analysis/t:1"]


# Tests that protected routes require login
@pytest.mark.parametrize("path", PROTECTED_ROUTES)
def test_protected_routes_require_login(client, path):
    response = client.get(path)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


# Tests that public routes need no login
def test_public_routes_need_no_login(client):
    assert client.get("/").status_code == 200
    health = client.get("/health").json()
    assert health == {"status": "ok", "postings_loaded": len(POSTINGS)}


# Tests that signup returns only public fields
def test_signup_returns_only_public_fields(client):
    response = client.post("/signup", json={"name": "Sam", "email": "public-fields@example.com", "password": PASSWORD})
    assert response.status_code == 201
    user = response.json()["user"]
    assert set(user) == {"id", "name", "email"}
    assert "password" not in response.text.lower()


# Tests that signup cleans name and email
def test_signup_cleans_name_and_email(client):
    response = client.post(
        "/signup", json={"name": "  Sam  ", "email": "  Mixed.Case@Example.COM ", "password": PASSWORD}
    )
    assert response.status_code == 201
    assert response.json()["user"]["name"] == "Sam"
    assert response.json()["user"]["email"] == "mixed.case@example.com"

    assert client.post("/login", json={"email": "MIXED.case@example.com", "password": PASSWORD}).status_code == 200
    again = client.post("/signup", json={"name": "Sam", "email": "mixed.CASE@example.com", "password": PASSWORD})
    assert again.status_code == 400


# Tests that signup rejects invalid emails
@pytest.mark.parametrize("email", ["nope", "a@b", "a b@c.co", "@example.com", ""])
def test_signup_rejects_invalid_emails(client, email):
    response = client.post("/signup", json={"name": "Sam", "email": email, "password": PASSWORD})
    assert response.status_code == 422


# Tests that signup rejects blank names
@pytest.mark.parametrize("name", ["", "   "])
def test_signup_rejects_blank_names(client, name):
    response = client.post("/signup", json={"name": name, "email": "blank-name@example.com", "password": PASSWORD})
    assert response.status_code == 422


# Tests that signup password length rules
def test_signup_password_length_rules(client):
    short = client.post("/signup", json={"name": "A", "email": "short-pw@example.com", "password": "short"})
    assert short.status_code == 400
    assert "8 characters" in short.json()["detail"]

    ok = client.post("/signup", json={"name": "A", "email": "pw72@example.com", "password": "a" * 72})
    assert ok.status_code == 201
    too_long = client.post("/signup", json={"name": "A", "email": "pw73@example.com", "password": "a" * 73})
    assert too_long.status_code == 400
    multibyte = client.post("/signup", json={"name": "A", "email": "pwmb@example.com", "password": "é" * 37})
    assert multibyte.status_code == 400
    assert "72 bytes" in multibyte.json()["detail"]


# Tests that signup rejects duplicate email
def test_signup_rejects_duplicate_email(client, make_user):
    existing = make_user("dup")
    response = client.post("/signup", json={"name": "Other", "email": existing["email"], "password": PASSWORD})
    assert response.status_code == 400
    assert "already exists" in response.json()["detail"]


# Tests that signup requires all fields
def test_signup_requires_all_fields(client):
    assert client.post("/signup", json={"email": "x@example.com", "password": PASSWORD}).status_code == 422
    assert client.post("/signup", json={}).status_code == 422


# Tests that login returns token and user
def test_login_returns_token_and_user(client, make_user):
    user = make_user("login")
    response = client.post("/login", json={"email": user["email"], "password": PASSWORD})
    body = response.json()
    assert response.status_code == 200
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == user["email"]
    assert body["access_token"]


# Tests that login failures do not reveal which part was wrong
def test_login_failures_do_not_reveal_which_part_was_wrong(client, make_user):
    user = make_user("wrongpw")
    wrong_password = client.post("/login", json={"email": user["email"], "password": "not-the-password"})
    unknown_email = client.post("/login", json={"email": "nobody@example.com", "password": PASSWORD})
    assert wrong_password.status_code == unknown_email.status_code == 401
    assert wrong_password.json()["detail"] == unknown_email.json()["detail"]


# Tests that login with overlong password is a plain 401 not a crash
def test_login_with_overlong_password_is_a_plain_401_not_a_crash(client, make_user):
    user = make_user("longlogin")
    response = client.post("/login", json={"email": user["email"], "password": "x" * 200})
    assert response.status_code == 401


# Tests that me returns the logged in user
def test_me_returns_the_logged_in_user(client, make_user):
    user = make_user("me")
    body = client.get("/me", headers=user["headers"]).json()
    assert body["email"] == user["email"]
    assert set(body) == {"id", "name", "email"}


# Tests that delete account removes user data and resume file
def test_delete_account_removes_user_data_and_resume_file(client, make_user):
    account = make_user("delete-me")
    uploaded = client.post(
        "/resume",
        headers=account["headers"],
        files={"file": ("resume.txt", RESUME.encode(), "text/plain")},
    )
    assert uploaded.status_code == 201

    from backend.database import SessionLocal
    from backend.models import ClarificationAnswer, Resume, TailoringEdit, User

    with SessionLocal() as db:
        user = db.query(User).filter(User.email == account["email"]).one()
        account_id = user.id
        resume = db.query(Resume).filter(Resume.user_id == user.id).one()
        resume_path = Path(resume.stored_path)
        db.add(ClarificationAnswer(user_id=user.id, posting_id="t:1", requirement="rust", answer="course project"))
        db.add(TailoringEdit(user_id=user.id, posting_id="t:1", requirement="rust", text="Built a parser", accepted=1))
        db.commit()

    response = client.delete("/account", headers=account["headers"])
    assert response.status_code == 200
    assert not resume_path.exists()
    assert client.get("/me", headers=account["headers"]).status_code == 401

    with SessionLocal() as db:
        assert db.query(User).filter(User.email == account["email"]).first() is None
        assert db.query(Resume).filter(Resume.stored_path == str(resume_path)).first() is None
        assert db.query(ClarificationAnswer).filter(
            ClarificationAnswer.user_id == account_id,
        ).first() is None
        assert db.query(TailoringEdit).filter(TailoringEdit.user_id == account_id).first() is None


# Tests that delete account requires authentication
def test_delete_account_requires_authentication(client):
    response = client.delete("/account")
    assert response.status_code == 401


# Creates a signed token for tests
def _token(payload, secret=None):
    from jose import jwt

    from backend import config

    return jwt.encode(payload, secret or config.SECRET_KEY, algorithm=config.ALGORITHM)


# Builds the authorization header
def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


# Returns a time a number of minutes from now
def _in(minutes):
    return datetime.now(timezone.utc) + timedelta(minutes=minutes)


# Tests that valid hand made token is accepted
def test_valid_hand_made_token_is_accepted(client, make_user):
    user = make_user("tokenok")
    user_id = client.get("/me", headers=user["headers"]).json()["id"]
    token = _token({"sub": str(user_id), "exp": _in(5)})
    assert client.get("/me", headers=_bearer(token)).status_code == 200


# Tests that bad tokens are rejected
def test_bad_tokens_are_rejected(client, make_user):
    user = make_user("tokenbad")
    user_id = client.get("/me", headers=user["headers"]).json()["id"]
    bad_tokens = {
        "garbage": "not-a-token",
        "expired": _token({"sub": str(user_id), "exp": _in(-5)}),
        "signed with another secret": _token({"sub": str(user_id), "exp": _in(5)}, secret="some-other-secret"),
        "user does not exist": _token({"sub": "999999", "exp": _in(5)}),
        "subject is not a number": _token({"sub": "abc", "exp": _in(5)}),
        "no subject": _token({"exp": _in(5)}),
    }
    for reason, token in bad_tokens.items():
        response = client.get("/me", headers=_bearer(token))
        assert response.status_code == 401, reason


# Tests that authorization header must be bearer
def test_authorization_header_must_be_bearer(client, make_user):
    user = make_user("scheme")
    token = user["headers"]["Authorization"].split(" ", 1)[1]
    assert client.get("/me", headers={"Authorization": token}).status_code == 401
    assert client.get("/me", headers={"Authorization": f"Basic {token}"}).status_code == 401


# Tests that cors allows only configured origins
def test_cors_allows_only_configured_origins(client):
    headers = {"Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": "authorization"}
    allowed = client.options("/matches", headers={**headers, "Origin": "http://localhost:5173"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    blocked = client.options("/matches", headers={**headers, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in blocked.headers
