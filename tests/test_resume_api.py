import io
import re

import pytest

from tests.helpers import RESUME


# Uploads a resume file
def _upload(client, headers, name="resume.txt", data=RESUME.encode(), mime="text/plain"):
    return client.post("/resume", headers=headers, files={"file": (name, data, mime)})


# Returns the current user's ID
def _user_id(client, headers):
    return client.get("/me", headers=headers).json()["id"]


# Lists the files stored for a user
def _stored_files(user_id):
    from backend import config

    folder = config.UPLOAD_DIR / str(user_id)
    return sorted(folder.glob("*")) if folder.exists() else []


# Tests that no resume yet returns 404
def test_no_resume_yet_returns_404(client, auth):
    response = client.get("/resume", headers=auth)
    assert response.status_code == 404
    assert "Upload a resume" in response.json()["detail"]


# Tests that upload returns what the dashboard shows
def test_upload_returns_what_the_dashboard_shows(client, auth):
    response = _upload(client, auth)
    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "resume.txt"
    assert body["characters"] == len(RESUME.strip())
    assert body["sections"] == ["experience", "skills"]
    assert {s["name"]: s["label"] for s in body["skills"]} == {"java": "Java", "python": "Python"}
    assert client.get("/resume", headers=auth).json() == body


# Tests that original file is stored untouched under a generated name
def test_original_file_is_stored_untouched_under_a_generated_name(client, auth):
    _upload(client, auth, name="My Resume (final).txt")
    files = _stored_files(_user_id(client, auth))
    assert len(files) == 1
    assert files[0].read_bytes() == RESUME.encode()
    assert re.fullmatch(r"[0-9a-f]{32}\.txt", files[0].name)


# Tests that hostile filename cannot escape the upload folder
def test_hostile_filename_cannot_escape_the_upload_folder(client, auth):
    from backend import config

    response = _upload(client, auth, name="../../evil.txt")
    assert response.status_code == 201
    files = _stored_files(_user_id(client, auth))
    assert len(files) == 1
    assert files[0].resolve().is_relative_to(config.UPLOAD_DIR.resolve())


# Tests that very long filenames are shortened for the database
def test_very_long_filenames_are_shortened_for_the_database(client, auth):
    response = _upload(client, auth, name="a" * 300 + ".txt")
    assert response.status_code == 201
    assert len(response.json()["filename"]) == 255


# Tests that new upload replaces the active resume but keeps the old file
def test_new_upload_replaces_the_active_resume_but_keeps_the_old_file(client, auth):
    first = _upload(client, auth, name="first.txt").json()
    second = _upload(client, auth, name="second.txt", data=RESUME.replace("Java", "Rust").encode()).json()
    assert second["id"] != first["id"]

    active = client.get("/resume", headers=auth).json()
    assert active["filename"] == "second.txt"
    assert "rust" in {s["name"] for s in active["skills"]}
    assert client.get("/matches", headers=auth).json()["resume_id"] == second["id"]
    assert len(_stored_files(_user_id(client, auth))) == 2


# Tests that unreadable uploads get a clear 422 and leave nothing behind
@pytest.mark.parametrize(
    "name, data",
    [
        ("resume.exe", b"x" * 100),
        ("resume", RESUME.encode()),
        ("resume.txt", b""),
        ("resume.txt", b"too short"),
        ("resume.pdf", b"%PDF-1.4\nthis is not a real pdf"),
        ("resume.docx", b"this is not a zip file"),
    ],
)
def test_unreadable_uploads_get_a_clear_422_and_leave_nothing_behind(client, auth, name, data):
    response = _upload(client, auth, name=name, data=data)
    assert response.status_code == 422
    assert response.json()["detail"]
    assert _stored_files(_user_id(client, auth)) == []
    assert client.get("/resume", headers=auth).status_code == 404


# Tests that oversized upload is rejected with 413
def test_oversized_upload_is_rejected_with_413(client, auth, monkeypatch):
    from backend import config

    monkeypatch.setattr(config, "MAX_RESUME_BYTES", 1024 * 1024)
    response = _upload(client, auth, data=b"a" * (1024 * 1024 + 1))
    assert response.status_code == 413
    assert "1 MB" in response.json()["detail"]
    assert _stored_files(_user_id(client, auth)) == []


# Tests that docx upload reads paragraphs and tables
def test_docx_upload_reads_paragraphs_and_tables(client, auth):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Sam Student")
    document.add_paragraph("EXPERIENCE")
    document.add_paragraph("Built a Python tool that validates RF test logs at a lab.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Languages"
    table.cell(0, 1).text = "Java, SQL"
    buffer = io.BytesIO()
    document.save(buffer)

    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    response = _upload(client, auth, name="resume.docx", data=buffer.getvalue(), mime=mime)
    assert response.status_code == 201
    assert {"python", "java", "sql"} <= {s["name"] for s in response.json()["skills"]}


# Tests that resumes are private to their owner
def test_resumes_are_private_to_their_owner(client, make_user):
    alice = make_user("alice")["headers"]
    bob = make_user("bob")["headers"]
    _upload(client, alice, name="alice.txt")

    assert client.get("/resume", headers=bob).status_code == 404
    assert client.get("/matches", headers=bob).status_code == 404
    assert client.get("/analysis/t:1", headers=bob).status_code == 404
    assert client.get("/resume", headers=alice).json()["filename"] == "alice.txt"
    assert _stored_files(_user_id(client, bob)) == []


# Tests that upload requires login and a file
def test_upload_requires_login_and_a_file(client, auth):
    assert client.post("/resume", files={"file": ("r.txt", RESUME.encode(), "text/plain")}).status_code == 401
    assert client.post("/resume", headers=auth).status_code == 422
