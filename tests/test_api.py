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
