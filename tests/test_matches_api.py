"""Postings, ranking and gap analysis through the HTTP API."""
import pytest

from tests.helpers import POSTINGS, RESUME


# --------------------------------------------------------------------------
# Postings
# --------------------------------------------------------------------------
def test_list_postings_returns_lightweight_summaries(client, auth):
    body = client.get("/postings", headers=auth).json()
    assert body["total"] == len(POSTINGS)
    first = next(p for p in body["postings"] if p["id"] == "t:1")
    assert set(first) == {"id", "company", "title", "location", "url", "required_skills", "preferred_skills"}
    assert first["required_skills"] == ["python", "rust"]


@pytest.mark.parametrize(
    "query, expected_ids",
    [
        ("acme", ["t:1"]),            # company, any capitalisation
        ("ACME", ["t:1"]),
        ("data intern", ["t:2"]),     # title
        ("san jose", ["t:2"]),        # location
        ("rust", ["t:1"]),            # a required skill
        ("java", ["t:2"]),            # a preferred skill
        ("  acme  ", ["t:1"]),        # surrounding spaces are ignored
        ("no-such-thing", []),
    ],
)
def test_search_postings(client, auth, query, expected_ids):
    body = client.get("/postings", headers=auth, params={"q": query}).json()
    assert sorted(p["id"] for p in body["postings"]) == expected_ids
    assert body["total"] == len(expected_ids)


def test_posting_limit_trims_the_list_but_not_the_total(client, auth):
    body = client.get("/postings", headers=auth, params={"limit": 1}).json()
    assert len(body["postings"]) == 1
    assert body["total"] == len(POSTINGS)


@pytest.mark.parametrize("limit", [0, -1, 201])
def test_posting_limit_is_validated(client, auth, limit):
    assert client.get("/postings", headers=auth, params={"limit": limit}).status_code == 422


def test_read_one_posting(client, auth):
    assert client.get("/postings/t:1", headers=auth).json()["company"] == "Acme"
    missing = client.get("/postings/does-not-exist", headers=auth)
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Posting not found"


# --------------------------------------------------------------------------
# Matches
# --------------------------------------------------------------------------
def test_matches_are_ranked_best_first_with_unscored_last(client, auth_with_resume):
    body = client.get("/matches", headers=auth_with_resume).json()
    assert [m["posting_id"] for m in body["matches"]] == ["t:2", "t:1", "t:3"]
    assert [m["score"] for m in body["matches"]] == [100, 50, None]
    assert [m["score_label"] for m in body["matches"]] == ["Excellent match", "Partial match", "Not enough detail"]
    assert body["total"] == len(POSTINGS)
    assert body["average_score"] == 75  # unscored postings are left out of the average


def test_match_entries_have_everything_the_job_card_needs(client, auth_with_resume):
    match = client.get("/matches", headers=auth_with_resume).json()["matches"][0]
    assert {"posting_id", "company", "title", "location", "job_url", "score", "score_label", "summary"} <= set(match)
    assert set(match["summary"]) == {"Supported", "Partially supported", "Not found"}


def test_match_limit(client, auth_with_resume):
    body = client.get("/matches", headers=auth_with_resume, params={"limit": 2}).json()
    assert len(body["matches"]) == 2
    assert body["total"] == len(POSTINGS)
    assert client.get("/matches", headers=auth_with_resume, params={"limit": 0}).status_code == 422


# --------------------------------------------------------------------------
# Gap analysis
# --------------------------------------------------------------------------
def test_analysis_marks_each_requirement_and_asks_about_gaps(client, auth_with_resume):
    body = client.get("/analysis/t:1", headers=auth_with_resume).json()
    assert {r["requirement"]: r["status"] for r in body["requirements"]} == {
        "python": "Supported",
        "rust": "Not found",
    }
    assert body["score"] == 50
    assert body["summary"] == {"Supported": 1, "Partially supported": 0, "Not found": 1}
    # Python is shown in use, so only the gap (Rust) gets a question.
    assert [q["requirement"] for q in body["clarification_questions"]] == ["rust"]


def test_analysis_evidence_is_quoted_from_the_resume(client, auth_with_resume):
    body = client.get("/analysis/t:1", headers=auth_with_resume).json()
    for requirement in body["requirements"]:
        for line in requirement["resume_evidence"]:
            assert line in RESUME


def test_analysis_of_a_posting_without_skills_has_no_score(client, auth_with_resume):
    body = client.get("/analysis/t:3", headers=auth_with_resume).json()
    assert body["score"] is None
    assert body["requirements"] == []
    assert body["note"]


def test_analysis_errors(client, make_user, auth_with_resume):
    assert client.get("/analysis/nope", headers=auth_with_resume).status_code == 404

    no_resume = client.get(
        "/analysis/t:1",
        headers=make_user("no-resume")["headers"],
    )

    assert no_resume.status_code == 404
    assert "Upload a resume" in no_resume.json()["detail"]