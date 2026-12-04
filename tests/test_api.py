from pathlib import Path

from tests.helpers import RESUME


# Tests that full flow
def test_full_flow(client, auth):
    assert client.get("/matches", headers=auth).status_code == 404

    upload = client.post("/resume", headers=auth, files={"file": ("resume.txt", RESUME.encode(), "text/plain")})
    assert upload.status_code == 201
    assert {"python", "java"} <= {s["name"] for s in upload.json()["skills"]}

    assert client.get("/postings", headers=auth).json()["total"] == 3

    matches = client.get("/matches", headers=auth).json()
    assert [m["posting_id"] for m in matches["matches"]][:2] == ["t:2", "t:1"]

    detail = client.get("/analysis/t:1", headers=auth).json()
    assert detail["engine"] == "rules"
    statuses = {r["requirement"]: r["status"] for r in detail["requirements"]}
    assert statuses == {"python": "Supported", "rust": "Not found"}
    assert client.get("/analysis/nope", headers=auth).status_code == 404


# Tests that clarification answers are saved and isolated
def test_clarification_answers_are_saved_and_isolated(client, make_user):
    first = make_user("first")
    second = make_user("second")
    resume = client.post(
        "/resume",
        headers=first["headers"],
        files={"file": ("resume.txt", RESUME.encode(), "text/plain")},
    )
    assert resume.status_code == 201

    assert client.get("/clarifications/t:1", headers=first["headers"]).json() == {
        "posting_id": "t:1",
        "answers": [],
    }
    saved = client.post(
        "/clarifications/t:1",
        headers=first["headers"],
        json={"requirement": "rust", "answer": "I used Rust in a systems programming project."},
    )
    assert saved.status_code == 200
    assert saved.json()["answer"] == "I used Rust in a systems programming project."

    updated = client.post(
        "/clarifications/t:1",
        headers=first["headers"],
        json={"requirement": "rust", "answer": "I used Rust in a course project and wrote the parser."},
    )
    assert updated.status_code == 200
    answers = client.get("/clarifications/t:1", headers=first["headers"]).json()["answers"]
    assert len(answers) == 1
    assert answers[0]["answer"].startswith("I used Rust in a course project")

    assert client.get("/clarifications/t:1", headers=second["headers"]).json()["answers"] == []


# Tests that clarification answers reject empty or unknown requirements
def test_clarification_answers_reject_empty_or_unknown_requirements(client, auth_with_resume):
    empty = client.post(
        "/clarifications/t:1",
        headers=auth_with_resume,
        json={"requirement": "rust", "answer": "   "},
    )
    assert empty.status_code == 422
    unknown = client.post(
        "/clarifications/t:1",
        headers=auth_with_resume,
        json={"requirement": "not-a-real-requirement", "answer": "Some answer"},
    )
    assert unknown.status_code == 400


# Tests that tailoring draft uses only saved answers and persists review
def test_tailoring_draft_uses_only_saved_answers_and_persists_review(client, auth_with_resume):
    saved = client.post(
        "/clarifications/t:1",
        headers=auth_with_resume,
        json={"requirement": "rust", "answer": "I built a Rust parser in a course project."},
    )
    assert saved.status_code == 200

    draft = client.get("/tailoring/t:1", headers=auth_with_resume)
    assert draft.status_code == 200
    assert draft.json()["suggestions"] == [{
        "requirement": "rust",
        "answer": "I built a Rust parser in a course project.",
        "suggested_text": "- Built a Rust parser in a course project",
        "safe": True,
        "accepted": False,
        "updated_at": None,
    }]

    edited = client.post(
        "/tailoring/t:1",
        headers=auth_with_resume,
        json={"requirement": "rust", "text": "Built a Rust parser for a course project.", "accepted": True},
    )
    assert edited.status_code == 200
    assert edited.json()["accepted"] is True
    refreshed = client.get("/tailoring/t:1", headers=auth_with_resume).json()["suggestions"][0]
    assert refreshed["suggested_text"] == "Built a Rust parser for a course project."
    assert refreshed["accepted"] is True


# Tests that tailoring rejects unconfirmed facts
def test_tailoring_rejects_unconfirmed_facts(client, auth_with_resume):
    response = client.post(
        "/tailoring/t:1",
        headers=auth_with_resume,
        json={"requirement": "rust", "text": "I know Rust.", "accepted": True},
    )
    assert response.status_code == 400


# Tests that tailoring does not generate or accept negative answers
def test_tailoring_does_not_generate_or_accept_negative_answers(client, auth_with_resume):
    saved = client.post(
        "/clarifications/t:1",
        headers=auth_with_resume,
        json={"requirement": "rust", "answer": "I have not used Rust in a major project."},
    )
    assert saved.status_code == 200

    suggestion = client.get("/tailoring/t:1", headers=auth_with_resume).json()["suggestions"][0]
    assert suggestion["safe"] is False
    assert suggestion["suggested_text"] == (
        "No safe resume suggestion generated because this answer does not confirm substantial experience."
    )
    assert suggestion["accepted"] is False


# Tests that tailoring docx exports original and only accepted safe edits
def test_tailoring_docx_exports_original_and_only_accepted_safe_edits(client, auth_with_resume):
    for requirement, answer in {
        "python": "I built a Python validation tool for a lab project.",
        "java": "I have not used Java in a major project.",
    }.items():
        saved = client.post(
            "/clarifications/t:2",
            headers=auth_with_resume,
            json={"requirement": requirement, "answer": answer},
        )
        assert saved.status_code == 200

    accepted = client.post(
        "/tailoring/t:2",
        headers=auth_with_resume,
        json={"requirement": "python", "text": "- Built a Python validation tool for a lab project", "accepted": True},
    )
    assert accepted.status_code == 200

    from backend.database import SessionLocal
    from backend.models import Resume
    from docx import Document
    from io import BytesIO

    with SessionLocal() as db:
        resume_path = db.query(Resume).order_by(Resume.id.desc()).first().stored_path
        original_bytes = Path(resume_path).read_bytes()

    response = client.get("/tailoring/t:2/export.docx", headers=auth_with_resume)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    document_text = "\n".join(paragraph.text for paragraph in Document(BytesIO(response.content)).paragraphs)
    assert "Sam Student" in document_text
    assert "- Built a Python validation tool for a lab project" in document_text
    assert "not used Java" not in document_text
    assert Path(resume_path).read_bytes() == original_bytes


# Tests that tailoring docx requires an accepted suggestion
def test_tailoring_docx_requires_an_accepted_suggestion(client, auth_with_resume):
    saved = client.post(
        "/clarifications/t:1",
        headers=auth_with_resume,
        json={"requirement": "rust", "answer": "I built a Rust parser in a course project."},
    )
    assert saved.status_code == 200
    response = client.get("/tailoring/t:1/export.docx", headers=auth_with_resume)
    assert response.status_code == 400
    assert response.json()["detail"] == "No accepted tailoring suggestions are available for this posting."
