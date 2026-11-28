"""One end-to-end pass through the whole API, the way the dashboard uses it."""
from tests.helpers import RESUME


def test_full_flow(client, auth):
    assert client.get("/matches", headers=auth).status_code == 404  # no resume yet

    upload = client.post("/resume", headers=auth, files={"file": ("resume.txt", RESUME.encode(), "text/plain")})
    assert upload.status_code == 201
    assert {"python", "java"} <= {s["name"] for s in upload.json()["skills"]}

    assert client.get("/postings", headers=auth).json()["total"] == 3

    matches = client.get("/matches", headers=auth).json()
    assert [m["posting_id"] for m in matches["matches"]][:2] == ["t:2", "t:1"]

    detail = client.get("/analysis/t:1", headers=auth).json()
    statuses = {r["requirement"]: r["status"] for r in detail["requirements"]}
    assert statuses == {"python": "Supported", "rust": "Not found"}
    assert client.get("/analysis/nope", headers=auth).status_code == 404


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

    # A different user cannot see the first user's answer.
    assert client.get("/clarifications/t:1", headers=second["headers"]).json()["answers"] == []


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
        "suggested_text": "I built a Rust parser in a course project.",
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


def test_tailoring_rejects_unconfirmed_facts(client, auth_with_resume):
    response = client.post(
        "/tailoring/t:1",
        headers=auth_with_resume,
        json={"requirement": "rust", "text": "I know Rust.", "accepted": True},
    )
    assert response.status_code == 400
