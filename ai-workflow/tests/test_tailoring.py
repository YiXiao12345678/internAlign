"""
Offline tests for RAG resume tailoring (fake embeddings, fake language model).

Run from the project root:  pytest ai-workflow/tests/test_tailoring.py
"""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("faiss")
pytest.importorskip("langchain_community")
pytest.importorskip("fastapi")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402

from internalign_rag import analysis, config, knowledge_base, llm, tailoring  # noqa: E402
from internalign_rag.router import build_router  # noqa: E402

RESUME = """Jane Student
Skills
Python, Java, SQL

Projects
Built a Flask web app that tracks club events and deployed it on Heroku.
Wrote unit tests with pytest for the scheduling module.
"""

POSTINGS = [
    {
        "id": "greenhouse:acme:1", "company": "Acme", "title": "Backend Intern",
        "location": "San Jose, CA", "url": "https://example.com/1",
        "text": "Required: Python and SQL. Preferred: Docker and AWS. You will build REST APIs.",
    },
]
POSTING = "greenhouse:acme:1"
DOCKER_ANSWER = "Yes, I containerized the Flask app with Docker for my class project."


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.reply


def reply_for(**fields):
    item = {"item": 1, "original": "", "suggested": "", "reason": "Because."}
    item.update(fields)
    return json.dumps({"suggestions": [item]})


@pytest.fixture()
def index(tmp_path, monkeypatch):
    postings_file = tmp_path / "postings.jsonl"
    postings_file.write_text("\n".join(json.dumps(p) for p in POSTINGS), encoding="utf-8")
    monkeypatch.setattr(config, "VECTOR_DB_PATH", tmp_path / "faiss")
    monkeypatch.setattr(config, "POSTINGS_PATH", postings_file)
    monkeypatch.setattr(config, "STRUCTURED_DB_PATH", tmp_path / "faiss_structured")
    monkeypatch.setattr(config, "STRUCTURED_PATH", tmp_path / "structured.jsonl")
    knowledge_base.reset()
    knowledge_base.set_embeddings(DeterministicFakeEmbedding(size=32))
    knowledge_base.build_index()
    yield
    knowledge_base.reset()
    knowledge_base.set_embeddings(None)


def run(answers, reply, resume=RESUME):
    model = FakeLLM(reply)
    result = tailoring.tailor(resume, POSTING, answers, model=model)
    return result, model


# ---- safety rules
def test_safe_answer_detection():
    assert tailoring.is_safe_answer(DOCKER_ANSWER)
    assert not tailoring.is_safe_answer("I have basic exposure to Docker.")
    assert not tailoring.is_safe_answer("I have no experience with Docker")
    assert not tailoring.is_safe_answer("I have not used Docker.")


def test_unsupported_facts_flags_new_numbers_and_names():
    sources = (RESUME, DOCKER_ANSWER)
    assert tailoring.unsupported_facts("Containerized the Flask app with Docker", *sources) == []
    assert tailoring.unsupported_facts("Cut latency by 40% using Kubernetes", *sources) == ["40%", "Kubernetes", "latency"]
    assert tailoring.unsupported_facts("Deployed a Flask app on Heroku", *sources) == []
    assert tailoring.unsupported_facts("Built it with TensorFlow", *sources) == ["TensorFlow"]
    # praise or outcomes the student never claimed
    assert tailoring.unsupported_facts("Containerized the Flask app with Docker to enhance efficiency",
                                       *sources) == ["enhance", "efficiency"]
    assert tailoring.unsupported_facts("Wrote unit tests, demonstrating strong skills", *sources) == [
        "demonstrating", "strong"]
    # facts that are neither numbers, names nor praise: a collaboration claim the answer never made
    assert tailoring.unsupported_facts(
        "Utilized Docker in a course project, collaborating closely with team members", *sources
    ) == ["collaborating", "closely", "team", "members"]


def test_find_resume_line_returns_the_real_line():
    line = tailoring.find_resume_line("built a flask web app that tracks club events", RESUME)
    assert line == "Built a Flask web app that tracks club events and deployed it on Heroku."
    assert tailoring.find_resume_line("Led a team of ten engineers", RESUME) is None


# ---- tailor()
def test_good_suggestion_is_returned_with_original_and_reason(index):
    reply = reply_for(
        original="Built a Flask web app that tracks club events and deployed it on Heroku.",
        suggested="Containerized a Flask web app with Docker and deployed it on Heroku",
        reason="The posting asks for Docker and your answer says you containerized your app.",
    )
    result, model = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], reply)
    entry = result["suggestions"][0]
    assert result["engine"] == "rag" and result["suggested_count"] == 1
    assert entry["status"] == "suggested" and entry["safe"] is True and entry["source"] == "rag"
    assert entry["original"] == "Built a Flask web app that tracks club events and deployed it on Heroku."
    assert entry["suggested"].startswith("Containerized a Flask web app with Docker")
    assert "Docker" in entry["reason"]
    assert "Docker" in model.prompts[0] and "ANSWER" in model.prompts[0]


def test_invented_facts_fall_back_to_the_students_own_answer(index):
    reply = reply_for(suggested="Containerized the Flask app with Docker, cutting deploy time by 60%")
    entry = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], reply)[0]["suggestions"][0]
    assert entry["source"] == "answer"
    assert "60%" not in entry["suggested"]
    assert entry["suggested"].startswith("Containerized the Flask app with Docker")


def test_made_up_collaboration_claim_falls_back_to_the_answer(index):
    answer = "Yes, I used it in a university course project to build and test a small service."
    reply = reply_for(suggested="Built and tested a small service, collaborating effectively with team members")
    entry = run([{"requirement": "Docker", "answer": answer}], reply)[0]["suggestions"][0]
    assert entry["source"] == "answer"
    assert "collaborating" not in entry["suggested"] and "team" not in entry["suggested"]


def test_fake_original_is_dropped(index):
    reply = reply_for(original="Led a team of ten engineers", suggested="Containerized a Flask app with Docker")
    entry = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], reply)[0]["suggestions"][0]
    assert entry["original"] is None and entry["status"] == "suggested"


def test_negative_answer_gets_no_suggestion_and_no_model_call(index):
    result, model = run([{"requirement": "Docker", "answer": "I have basic exposure to Docker."}], reply_for())
    entry = result["suggestions"][0]
    assert entry["status"] == "no_safe_suggestion" and entry["safe"] is False
    assert entry["suggested"] is None and entry["original"] is None
    assert entry["reason"] == tailoring.UNSAFE_MESSAGE
    assert model.prompts == []  # nothing safe to ask about
    assert result["suggested_count"] == 0 and result["note"]


def test_requirement_not_in_posting_is_refused(index):
    result, _ = run([{"requirement": "Kubernetes", "answer": "Yes, I ran Kubernetes clusters."}], reply_for())
    entry = result["suggestions"][0]
    assert entry["status"] == "no_safe_suggestion"
    assert entry["reason"] == tailoring.NOT_IN_POSTING_MESSAGE


def test_model_skipping_an_answer_uses_the_answer_itself(index):
    result, _ = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], json.dumps({"suggestions": []}))
    entry = result["suggestions"][0]
    assert entry["source"] == "answer" and entry["suggested"].startswith("Containerized")


def test_item_number_wins_over_a_wrong_requirement_name(index):
    reply = reply_for(requirement="Have exposure to Docker, Kubernetes, CI/CD tools.",
                      suggested="Containerized a Flask app with Docker")
    entry = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], reply)[0]["suggestions"][0]
    assert entry["source"] == "rag" and entry["suggested"] == "Containerized a Flask app with Docker"


def test_unusable_model_reply_raises(index):
    with pytest.raises(analysis.AnalysisError):
        run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], "not json at all")


def test_unknown_posting_raises(index):
    with pytest.raises(KeyError):
        tailoring.tailor(RESUME, "nope", [], model=FakeLLM("{}"))


# ---- route
def _client(resume_text=RESUME, saved=None):
    def fake_auth():
        return "user"

    def fake_db():
        return "db"

    def load_resume(user, db, resume_id=None):
        if resume_text is None or resume_id == 999:
            raise HTTPException(status_code=404, detail="Resume not found")
        return resume_text

    def load_saved(user, db, posting_id):
        return saved or []

    app = FastAPI()
    app.include_router(build_router(fake_auth, fake_db, load_resume, load_saved))
    return TestClient(app)


def test_route_returns_503_when_index_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VECTOR_DB_PATH", tmp_path / "missing")
    knowledge_base.reset()
    response = _client().post(
        f"/rag/tailoring/{POSTING}", json={"answers": [{"requirement": "Docker", "answer": DOCKER_ANSWER}]}
    )
    assert response.status_code == 503
    assert "index" in response.json()["detail"].lower()


def test_route_returns_503_when_key_missing(index, monkeypatch):
    def not_configured(prompt, llm=None):
        raise llm_module.LLMNotConfigured("OPENAI_API_KEY is not set.")

    llm_module = llm
    monkeypatch.setattr(llm, "ask", not_configured)
    response = _client().post(
        f"/rag/tailoring/{POSTING}", json={"answers": [{"requirement": "Docker", "answer": DOCKER_ANSWER}]}
    )
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]


def test_route_returns_502_for_unusable_reply(index, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda prompt, llm=None: "sorry, no")
    response = _client().post(
        f"/rag/tailoring/{POSTING}", json={"answers": [{"requirement": "Docker", "answer": DOCKER_ANSWER}]}
    )
    assert response.status_code == 502


def test_route_success_and_saved_answers_default(index, monkeypatch):
    reply = reply_for(
        original="Built a Flask web app that tracks club events and deployed it on Heroku.",
        suggested="Containerized a Flask web app with Docker and deployed it on Heroku",
        reason="The posting asks for Docker.",
    )
    monkeypatch.setattr(llm, "ask", lambda prompt, llm=None: reply)
    saved = [{"requirement": "Docker", "answer": DOCKER_ANSWER}]
    client = _client(saved=saved)
    # no body at all: uses the saved answers
    body = client.post(f"/rag/tailoring/{POSTING}").json()
    assert body["suggested_count"] == 1
    assert set(body["suggestions"][0]) == {
        "requirement", "answer", "original", "suggested", "reason", "safe", "status", "source"}
    # answers in the body win over the saved ones
    own = client.post(
        f"/rag/tailoring/{POSTING}", json={"answers": [{"requirement": "SQL", "answer": "I wrote SQL reports."}]}
    ).json()
    assert [item["requirement"] for item in own["suggestions"]] == ["SQL"]


def test_route_validation_and_errors(index):
    client = _client()
    assert client.post(f"/rag/tailoring/{POSTING}", json={"answers": [{"requirement": "", "answer": "x"}]}
                       ).status_code == 422
    assert client.post("/rag/tailoring/not-a-posting",
                       json={"answers": [{"requirement": "Docker", "answer": DOCKER_ANSWER}]}).status_code == 404
    assert client.post(f"/rag/tailoring/{POSTING}", json={"resume_id": 999, "answers": []}).status_code == 404
    assert _client(resume_text=None).post(f"/rag/tailoring/{POSTING}").status_code == 404
    empty = client.post(f"/rag/tailoring/{POSTING}", json={"answers": []}).json()
    assert empty["suggestions"] == [] and empty["note"]
