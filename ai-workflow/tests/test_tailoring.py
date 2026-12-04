import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("faiss")
pytest.importorskip("langchain_community")
pytest.importorskip("fastapi")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from internalign_rag import analysis, config, knowledge_base, llm, tailoring
from internalign_rag.router import build_router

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
    # Stores the fake reply and records prompts
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    # Records the prompt and returns the fake reply
    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.reply


# Builds a fake model reply with one suggestion
def reply_for(**fields):
    item = {"item": 1, "original": "", "suggested": "", "reason": "Because."}
    item.update(fields)
    return json.dumps({"suggestions": [item]})


# Builds a temporary index from a sample posting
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


# Runs tailoring with a fake model
def run(answers, reply, resume=RESUME):
    model = FakeLLM(reply)
    result = tailoring.tailor(resume, POSTING, answers, model=model)
    return result, model


# Tests that safe answer detection
def test_safe_answer_detection():
    assert tailoring.is_safe_answer(DOCKER_ANSWER)
    assert not tailoring.is_safe_answer("I have basic exposure to Docker.")
    assert not tailoring.is_safe_answer("I have no experience with Docker")
    assert not tailoring.is_safe_answer("I have not used Docker.")


# Tests that unsupported facts flags new numbers and names
def test_unsupported_facts_flags_new_numbers_and_names():
    sources = (RESUME, DOCKER_ANSWER)
    assert tailoring.unsupported_facts("Containerized the Flask app with Docker", *sources) == []
    assert tailoring.unsupported_facts("Cut latency by 40% using Kubernetes", *sources) == ["40%", "Kubernetes", "latency"]
    assert tailoring.unsupported_facts("Deployed a Flask app on Heroku", *sources) == []
    assert tailoring.unsupported_facts("Built it with TensorFlow", *sources) == ["TensorFlow"]
    assert tailoring.unsupported_facts("Containerized the Flask app with Docker to enhance efficiency",
                                       *sources) == ["enhance", "efficiency"]
    assert tailoring.unsupported_facts("Wrote unit tests, demonstrating strong skills", *sources) == [
        "demonstrating", "strong"]
    assert tailoring.unsupported_facts(
        "Utilized Docker in a course project, collaborating closely with team members", *sources
    ) == ["collaborating", "closely", "team", "members"]


# Tests that find resume line returns the real line
def test_find_resume_line_returns_the_real_line():
    line = tailoring.find_resume_line("built a flask web app that tracks club events", RESUME)
    assert line == "Built a Flask web app that tracks club events and deployed it on Heroku."
    assert tailoring.find_resume_line("Led a team of ten engineers", RESUME) is None


# Tests that good suggestion is returned with original and reason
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


# Tests that invented facts fall back to the students own answer
def test_invented_facts_fall_back_to_the_students_own_answer(index):
    reply = reply_for(suggested="Containerized the Flask app with Docker, cutting deploy time by 60%")
    entry = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], reply)[0]["suggestions"][0]
    assert entry["source"] == "answer"
    assert "60%" not in entry["suggested"]
    assert entry["suggested"].startswith("Containerized the Flask app with Docker")


# Tests that made up collaboration claim falls back to the answer
def test_made_up_collaboration_claim_falls_back_to_the_answer(index):
    answer = "Yes, I used it in a university course project to build and test a small service."
    reply = reply_for(suggested="Built and tested a small service, collaborating effectively with team members")
    entry = run([{"requirement": "Docker", "answer": answer}], reply)[0]["suggestions"][0]
    assert entry["source"] == "answer"
    assert "collaborating" not in entry["suggested"] and "team" not in entry["suggested"]


# Tests that fake original is dropped
def test_fake_original_is_dropped(index):
    reply = reply_for(original="Led a team of ten engineers", suggested="Containerized a Flask app with Docker")
    entry = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], reply)[0]["suggestions"][0]
    assert entry["original"] is None and entry["status"] == "suggested"


# Tests that negative answer gets no suggestion and no model call
def test_negative_answer_gets_no_suggestion_and_no_model_call(index):
    result, model = run([{"requirement": "Docker", "answer": "I have basic exposure to Docker."}], reply_for())
    entry = result["suggestions"][0]
    assert entry["status"] == "no_safe_suggestion" and entry["safe"] is False
    assert entry["suggested"] is None and entry["original"] is None
    assert entry["reason"] == tailoring.UNSAFE_MESSAGE
    assert model.prompts == []
    assert result["suggested_count"] == 0 and result["note"]


# Tests that requirement not in posting is refused
def test_requirement_not_in_posting_is_refused(index):
    result, _ = run([{"requirement": "Kubernetes", "answer": "Yes, I ran Kubernetes clusters."}], reply_for())
    entry = result["suggestions"][0]
    assert entry["status"] == "no_safe_suggestion"
    assert entry["reason"] == tailoring.NOT_IN_POSTING_MESSAGE


# Tests that model skipping an answer uses the answer itself
def test_model_skipping_an_answer_uses_the_answer_itself(index):
    result, _ = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], json.dumps({"suggestions": []}))
    entry = result["suggestions"][0]
    assert entry["source"] == "answer" and entry["suggested"].startswith("Containerized")


# Tests that item number wins over a wrong requirement name
def test_item_number_wins_over_a_wrong_requirement_name(index):
    reply = reply_for(requirement="Have exposure to Docker, Kubernetes, CI/CD tools.",
                      suggested="Containerized a Flask app with Docker")
    entry = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], reply)[0]["suggestions"][0]
    assert entry["source"] == "rag" and entry["suggested"] == "Containerized a Flask app with Docker"


# Tests that unusable model reply raises
def test_unusable_model_reply_raises(index):
    with pytest.raises(analysis.AnalysisError):
        run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], "not json at all")


# Tests that unknown posting raises
def test_unknown_posting_raises(index):
    with pytest.raises(KeyError):
        tailoring.tailor(RESUME, "nope", [], model=FakeLLM("{}"))


# Builds a test client for the tailoring route
def _client(resume_text=RESUME, saved=None):
    # Fake signed-in user
    def fake_auth():
        return "user"

    # Fake database session
    def fake_db():
        return "db"

    # Fake resume loader that can report a missing resume
    def load_resume(user, db, resume_id=None):
        if resume_text is None or resume_id == 999:
            raise HTTPException(status_code=404, detail="Resume not found")
        return resume_text

    # Returns the saved answers
    def load_saved(user, db, posting_id):
        return saved or []

    app = FastAPI()
    app.include_router(build_router(fake_auth, fake_db, load_resume, load_saved))
    return TestClient(app)


# Tests that route returns 503 when index missing
def test_route_returns_503_when_index_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VECTOR_DB_PATH", tmp_path / "missing")
    knowledge_base.reset()
    response = _client().post(
        f"/rag/tailoring/{POSTING}", json={"answers": [{"requirement": "Docker", "answer": DOCKER_ANSWER}]}
    )
    assert response.status_code == 503
    assert "index" in response.json()["detail"].lower()


# Tests that route returns 503 when key missing
def test_route_returns_503_when_key_missing(index, monkeypatch):
    # Simulates a missing API key
    def not_configured(prompt, llm=None):
        raise llm_module.LLMNotConfigured("OPENAI_API_KEY is not set.")

    llm_module = llm
    monkeypatch.setattr(llm, "ask", not_configured)
    response = _client().post(
        f"/rag/tailoring/{POSTING}", json={"answers": [{"requirement": "Docker", "answer": DOCKER_ANSWER}]}
    )
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]


# Tests that route returns 502 for unusable reply
def test_route_returns_502_for_unusable_reply(index, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda prompt, llm=None: "sorry, no")
    response = _client().post(
        f"/rag/tailoring/{POSTING}", json={"answers": [{"requirement": "Docker", "answer": DOCKER_ANSWER}]}
    )
    assert response.status_code == 502


# Tests that route success and saved answers default
def test_route_success_and_saved_answers_default(index, monkeypatch):
    reply = reply_for(
        original="Built a Flask web app that tracks club events and deployed it on Heroku.",
        suggested="Containerized a Flask web app with Docker and deployed it on Heroku",
        reason="The posting asks for Docker.",
    )
    monkeypatch.setattr(llm, "ask", lambda prompt, llm=None: reply)
    saved = [{"requirement": "Docker", "answer": DOCKER_ANSWER}]
    client = _client(saved=saved)
    body = client.post(f"/rag/tailoring/{POSTING}").json()
    assert body["suggested_count"] == 1
    assert set(body["suggestions"][0]) == {
        "requirement", "answer", "original", "suggested", "reason", "safe", "status", "source"}
    own = client.post(
        f"/rag/tailoring/{POSTING}", json={"answers": [{"requirement": "SQL", "answer": "I wrote SQL reports."}]}
    ).json()
    assert [item["requirement"] for item in own["suggestions"]] == ["SQL"]


# Tests that route validation and errors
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


# Tests that negative answers are blocked by both workflows
@pytest.mark.parametrize("answer", [
    "No", "no, never", "Nope.", "Never used it", "I haven't used Docker.", "No, I haven\u2019t",
    "I don't have any Docker experience", "I do not know Docker", "I have never used Docker",
    "I didn't use it", "I'm not familiar with it", "Not yet, but I want to learn", "No professional experience",
])
def test_negative_answers_are_blocked_by_both_workflows(answer):
    from backend import tailoring as rules
    assert not tailoring.is_safe_answer(answer)
    assert not rules.is_safe_answer(answer)


# Tests that positive answers stay allowed
@pytest.mark.parametrize("answer", [
    "Yes, I containerized my Flask app with Docker.", "I built a no-code tool with Docker.",
    "Not only did I use Docker, I also wrote the compose files.",
    "I built a cache so users don't have to wait.", "I used Docker in a service that never lost data.",
])
def test_positive_answers_stay_allowed(answer):
    assert tailoring.is_safe_answer(answer)


# Tests that model leaving a bullet empty gives no suggestion
def test_model_leaving_a_bullet_empty_gives_no_suggestion(index):
    result, _ = run([{"requirement": "Docker", "answer": DOCKER_ANSWER}], reply_for(suggested=""))
    entry = result["suggestions"][0]
    assert entry["status"] == "no_safe_suggestion" and entry["suggested"] is None
