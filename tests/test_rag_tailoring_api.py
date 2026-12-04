import pytest

from tests.helpers import RESUME

POSTING_TEXT = "Required: Python scripting. Preferred: exposure to Docker and CI/CD tools."


# Replace the model call; record what the route passed in
@pytest.fixture()
def tailor_spy(client, monkeypatch):
    pytest.importorskip("faiss")
    from internalign_rag import tailoring

    calls = []

    # Fake tailoring call that records its arguments
    def fake(resume_text, posting_id, answers, model=None):
        calls.append({"resume_text": resume_text, "posting_id": posting_id, "answers": answers})
        return {"engine": "rag", "posting_id": posting_id, "suggestions": [], "suggested_count": 0, "note": None}

    monkeypatch.setattr(tailoring, "tailor", fake)
    return calls


# Returns the ID of a user's resume
def _resume_id(email):
    from backend.database import SessionLocal
    from backend.models import Resume, User

    with SessionLocal() as db:
        user = db.query(User).filter(User.email == email).first()
        return db.query(Resume).filter(Resume.user_id == user.id).order_by(Resume.id.desc()).first().id


# Uploads a resume for a user
def _upload(client, user, text=RESUME):
    response = client.post("/resume", headers=user["headers"], files={"file": ("r.txt", text.encode(), "text/plain")})
    assert response.status_code == 201, response.text


# Tests that saved answers and active resume are the defaults
def test_saved_answers_and_active_resume_are_the_defaults(client, make_user, tailor_spy):
    user = make_user("tailor")
    _upload(client, user)
    saved = client.post("/clarifications/t:1", headers=user["headers"],
                        json={"requirement": "python", "answer": "I built a Python log validator."})
    assert saved.status_code == 200
    response = client.post("/rag/tailoring/t:1", headers=user["headers"])
    assert response.status_code == 200, response.text
    assert tailor_spy[0]["answers"] == [{"requirement": "python", "answer": "I built a Python log validator."}]
    assert tailor_spy[0]["resume_text"].startswith("Sam Student")


# Tests that answers in the body win
def test_answers_in_the_body_win(client, make_user, tailor_spy):
    user = make_user("tailor")
    _upload(client, user)
    body = {"answers": [{"requirement": "Docker", "answer": "I used Docker."}]}
    assert client.post("/rag/tailoring/t:1", headers=user["headers"], json=body).status_code == 200
    assert tailor_spy[0]["answers"] == body["answers"]


# Tests that resume id must belong to the user
def test_resume_id_must_belong_to_the_user(client, make_user, tailor_spy):
    owner = make_user("owner")
    other = make_user("other")
    _upload(client, owner, "Owner Person\nSKILLS\nRust, Go\nEXPERIENCE\n- Built a Rust command line tool for parsing logs at a lab\n")
    _upload(client, other)
    owner_resume = _resume_id(owner["email"])
    stolen = client.post("/rag/tailoring/t:1", headers=other["headers"], json={"resume_id": owner_resume, "answers": []})
    assert stolen.status_code == 404
    assert tailor_spy == []
    mine = client.post("/rag/tailoring/t:1", headers=owner["headers"], json={"resume_id": owner_resume, "answers": []})
    assert mine.status_code == 200
    assert tailor_spy[0]["resume_text"].startswith("Owner Person")


# Tests that route needs login and resume
def test_route_needs_login_and_resume(client, make_user, tailor_spy):
    assert client.post("/rag/tailoring/t:1").status_code == 401
    assert client.post("/rag/tailoring/t:1", headers=make_user("noresume")["headers"]).status_code == 404


# The parsed postings have no full text, so the text comes from the RAG index (faked here)
def test_rag_style_requirement_names_can_be_saved(client, make_user, monkeypatch):
    pytest.importorskip("faiss")
    from internalign_rag import knowledge_base

    monkeypatch.setattr(knowledge_base, "posting_text", lambda pid: POSTING_TEXT if pid == "t:1" else "")
    user = make_user("ragnames")
    _upload(client, user)
    for name in ("Python scripting", "CI/CD tools", "Docker"):
        saved = client.post("/clarifications/t:1", headers=user["headers"],
                            json={"requirement": name, "answer": f"I used {name} in a class project."})
        assert saved.status_code == 200, (name, saved.text)
    refused = client.post("/clarifications/t:1", headers=user["headers"],
                          json={"requirement": "Kubernetes", "answer": "I used Kubernetes."})
    assert refused.status_code == 400
    ok = client.post("/clarifications/t:1", headers=user["headers"], json={"requirement": "Python", "answer": "Yes."})
    assert ok.status_code == 200


# Tests that requirement names are refused when the index is missing
def test_requirement_names_are_refused_when_the_index_is_missing(client, make_user, monkeypatch):
    pytest.importorskip("faiss")
    from internalign_rag import knowledge_base

    # Simulates a missing index
    def broken(pid):
        raise knowledge_base.IndexNotBuilt("no index")

    monkeypatch.setattr(knowledge_base, "posting_text", broken)
    user = make_user("noindex")
    _upload(client, user)
    saved = client.post("/clarifications/t:1", headers=user["headers"],
                        json={"requirement": "Docker", "answer": "I used Docker."})
    assert saved.status_code == 400
