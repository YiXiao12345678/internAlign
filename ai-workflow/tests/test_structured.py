import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("faiss")
pytest.importorskip("langchain_community")
pytest.importorskip("fastapi")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from internalign_rag import analysis, config, knowledge_base, llm, structured, structured_analysis
from internalign_rag.router import build_router

RESUME = """Jane Student
Skills
Python, Java, SQL

Projects
Built a Flask web app that tracks club events and deployed it on Heroku.
Wrote unit tests with pytest for the scheduling module.
"""
POSTING_ID = "greenhouse:acme:1"
POSTING_TEXT = "Required: Python and SQL. Preferred: Docker and AWS. You will build REST APIs."
POSTINGS = [{"id": POSTING_ID, "company": "Acme", "title": "Backend Intern", "location": "San Jose, CA",
             "url": "https://example.com/1", "text": POSTING_TEXT}]

ENTITIES = [
    {"label": "COMPANY", "text": "Acme", "start": 0, "end": 4, "score": 0.9},
    {"label": "COMPANY", "text": "Acme Corp", "start": 0, "end": 9, "score": 0.95},
    {"label": "REQUIRED_SKILL", "text": "Python", "start": 10, "end": 16, "score": 0.9},
    {"label": "REQUIRED_SKILL", "text": "SQL", "start": 21, "end": 24, "score": 0.9},
    {"label": "REQUIRED_SKILL", "text": "python", "start": 30, "end": 36, "score": 0.9},
    {"label": "PREFERRED_SKILL", "text": "Docker", "start": 40, "end": 46, "score": 0.8},
    {"label": "EXPERIENCE_LEVEL", "text": "Currently enrolled", "start": 0, "end": 5, "score": 0.9},
    {"label": "EDUCATION", "text": "BS in Computer Science", "start": 0, "end": 5, "score": 0.9},
    {"label": "RESPONSIBILITY", "text": "build REST APIs", "start": 50, "end": 60, "score": 0.9},
    {"label": "LOCATION", "text": "San Jose", "start": 0, "end": 5, "score": 0.9},
]


class FakeNer:
    # Stores the fake entities and counts calls
    def __init__(self, entities=ENTITIES):
        self.entities = entities
        self.calls = 0

    # Returns the fake entities above the minimum score
    def extract(self, text, min_score=0.0, snap_lines=True):
        self.calls += 1
        return [e for e in self.entities if e["score"] >= min_score]


class FakeLLM:
    # Stores the fake reply and records prompts
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    # Records the prompt and returns or raises the fake reply
    def invoke(self, prompt):
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


GAP_REPLY = json.dumps({"requirements": [
    {"item": 1, "requirement": "Python", "importance": "required", "status": "Supported", "related_skill": "",
     "evidence": ["Python, Java, SQL"], "question": ""},
    {"item": 2, "requirement": "SQL", "importance": "required", "status": "Supported", "related_skill": "",
     "evidence": ["Python, Java, SQL"], "question": ""},
    {"item": 3, "requirement": "Docker", "importance": "required", "status": "Supported", "related_skill": "",
     "evidence": ["Containerized everything at Google"], "question": ""},
]})
JUDGE_REPLY = json.dumps({"items": [
    {"item": 1, "keep": True, "importance": "required"},
    {"item": 2, "keep": True, "importance": "required"},
    {"item": 3, "keep": True, "importance": "preferred"},
]})


# Builds a temporary index and posting file
@pytest.fixture()
def index(tmp_path, monkeypatch):
    postings_file = tmp_path / "postings.jsonl"
    postings_file.write_text("\n".join(json.dumps(p) for p in POSTINGS), encoding="utf-8")
    monkeypatch.setattr(config, "VECTOR_DB_PATH", tmp_path / "faiss")
    monkeypatch.setattr(config, "POSTINGS_PATH", postings_file)
    monkeypatch.setattr(config, "STRUCTURED_PATH", tmp_path / "structured.jsonl")
    monkeypatch.setattr(config, "STRUCTURED_DB_PATH", tmp_path / "faiss_structured")
    structured.reset()
    knowledge_base.reset()
    knowledge_base.set_embeddings(DeterministicFakeEmbedding(size=32))
    knowledge_base.build_index()
    yield
    structured.reset()
    knowledge_base.reset()
    knowledge_base.set_embeddings(None)


# Tests that record has exactly the eight contract fields
def test_record_has_exactly_the_eight_contract_fields():
    record = structured.record_from_entities(ENTITIES)
    assert set(record) == {"required_skills", "preferred_skills", "experience_level", "tech_stack",
                           "responsibilities", "education", "company", "location"}
    assert record["required_skills"] == ["Python", "SQL"]
    assert record["preferred_skills"] == ["Docker"]
    assert record["company"] == "Acme Corp"
    assert record["location"] == "San Jose"
    assert record["experience_level"] == "Currently enrolled" and record["education"] == "BS in Computer Science"
    assert record["responsibilities"] == ["build REST APIs"] and record["tech_stack"] == []


# Tests that record of a posting with nothing is empty but complete
def test_record_of_a_posting_with_nothing_is_empty_but_complete():
    record = structured.record_from_entities([])
    assert record["required_skills"] == [] and record["company"] == "" and len(record) == 8


# Tests that requirements list is required then preferred without duplicates
def test_requirements_list_is_required_then_preferred_without_duplicates():
    record = {"required_skills": ["Python", "SQL"], "preferred_skills": ["python", "Docker"]}
    items = structured.requirements_from(record, 10)
    assert items == [{"requirement": "Python", "importance": "required"},
                     {"requirement": "SQL", "importance": "required"},
                     {"requirement": "Docker", "importance": "preferred"}]
    assert len(structured.requirements_from(record, 2)) == 2


# Tests that structured for extracts once and caches to disk
def test_structured_for_extracts_once_and_caches_to_disk(index):
    ner = FakeNer()
    first = structured.structured_for(POSTING_ID, ner=ner)
    second = structured.structured_for(POSTING_ID, ner=ner)
    assert first == second and ner.calls == 1
    structured.reset()
    assert structured.structured_for(POSTING_ID, ner=ner) == first and ner.calls == 1
    assert Path(config.STRUCTURED_PATH).read_text().count("\n") == 1


# Tests that a different model does not reuse cached records
def test_a_different_model_does_not_reuse_cached_records(index, monkeypatch):
    structured.structured_for(POSTING_ID, ner=FakeNer())
    structured.reset()
    monkeypatch.setattr(config, "NER_MODEL_PATH", Path("models/another-model"))
    ner = FakeNer([])
    assert structured.structured_for(POSTING_ID, ner=ner)["required_skills"] == [] and ner.calls == 1


# Tests that structured vector store embeds fields not raw text
def test_structured_vector_store_embeds_fields_not_raw_text(index):
    extracted, indexed = structured.build_structured_store(ner=FakeNer())
    assert (extracted, indexed) == (1, 1) and knowledge_base.structured_index_exists()
    hit = knowledge_base.search_structured("python sql backend", k=1)[0]
    assert hit["posting_id"] == POSTING_ID
    assert "Required skills: Python, SQL" in hit["text"] and "Preferred skills: Docker" in hit["text"]
    assert POSTING_TEXT not in hit["text"]
    assert knowledge_base.match_postings(["python backend"], top_postings=1)[0]["posting_id"] == POSTING_ID


# Tests that missing model folder raises ner not available
def test_missing_model_folder_raises_ner_not_available(tmp_path, monkeypatch):
    structured.reset()
    monkeypatch.setattr(config, "NER_MODEL_PATH", tmp_path / "nothing-here")
    with pytest.raises(structured.NerNotAvailable) as error:
        structured.get_ner()
    assert "roberta-demo" in str(error.value)


# Tests that judge corrects importance and flags but never removes
def test_judge_corrects_importance_and_flags_but_never_removes():
    items = [{"requirement": "Python", "importance": "required"}, {"requirement": "Docker", "importance": "required"},
             {"requirement": "perks", "importance": "preferred"}]
    reply = json.dumps({"items": [{"item": 1, "keep": True, "importance": "required"},
                                  {"item": 2, "keep": True, "importance": "preferred"},
                                  {"item": 3, "keep": False, "importance": "preferred"}]})
    checked, info = structured_analysis.apply_judge(items, reply)
    assert [i["requirement"] for i in checked] == ["Python", "Docker", "perks"]
    assert checked[1]["importance"] == "preferred"
    assert info == {"status": "checked", "reason": "", "flagged": ["perks"], "relabelled": 1}


# Tests that judge with garbage or missing items changes nothing
def test_judge_with_garbage_or_missing_items_changes_nothing():
    items = [{"requirement": "Python", "importance": "required"}, {"requirement": "SQL", "importance": "preferred"}]
    checked, info = structured_analysis.apply_judge(items, "sorry, I cannot")
    assert checked == items and info["status"] == "skipped"
    reply = json.dumps({"items": [{"item": 1, "keep": True, "importance": "bogus"}]})
    checked, info = structured_analysis.apply_judge(items, reply)
    assert checked == items and info["status"] == "checked" and info["relabelled"] == 0


# Tests that a failing judge never stops the analysis
def test_a_failing_judge_never_stops_the_analysis():
    items = [{"requirement": "Python", "importance": "required"}]
    checked, info = structured_analysis.judge_structured(items, "text", FakeLLM(RuntimeError("timeout")))
    assert checked == items and info["status"] == "skipped" and "timeout" in info["reason"]


# Tests that missing key still raises for the judge
def test_missing_key_still_raises_for_the_judge():
    class NoKey:
        # Simulates a missing API key
        def invoke(self, prompt):
            raise llm.LLMNotConfigured("OPENAI_API_KEY is not set.")

    with pytest.raises(llm.LLMNotConfigured):
        structured_analysis.judge_structured([{"requirement": "Python", "importance": "required"}], "t", NoKey())


# Runs the structured pipeline with fake models
def run_pipeline(judge_reply=JUDGE_REPLY, gap_reply=GAP_REPLY, resume=RESUME):
    judge = FakeLLM(judge_reply)
    rag = FakeLLM(gap_reply)
    result = structured_analysis.analyze_structured(resume, POSTING_ID, judge=judge, rag=rag, ner=FakeNer())
    return result, judge, rag


# Tests that full pipeline end to end
def test_full_pipeline_end_to_end(index):
    result, judge, rag = run_pipeline()
    assert result["engine"] == "rag" and result["pipeline"]["name"] == "structured"
    assert result["pipeline"]["judge_model"] == config.JUDGE_MODEL and result["pipeline"]["rag_model"] == config.REASONING_MODEL
    assert set(result["structured"]) >= {"required_skills", "preferred_skills", "company"}
    by_name = {r["requirement"]: r for r in result["requirements"]}
    assert set(by_name) == {"Python", "SQL", "Docker"}
    assert by_name["Python"]["status"] == "Supported" and by_name["Python"]["resume_evidence"]
    assert by_name["Docker"]["importance"] == "preferred"
    assert by_name["Docker"]["status"] == "Not found" and by_name["Docker"]["resume_evidence"] == []
    assert result["unverified_quotes_removed"] == 1
    assert any(q["requirement"] == "Docker" for q in result["clarification_questions"])
    assert "Docker" in judge.prompts[0] and "Acme" in rag.prompts[0] and "Jane Student" in rag.prompts[0]
    assert POSTING_TEXT in judge.prompts[0]


# Tests that requirements the model renames or skips are not lost
def test_requirements_the_model_renames_or_skips_are_not_lost(index):
    reply = json.dumps({"requirements": [
        {"item": 1, "requirement": "Python programming language", "importance": "required", "status": "Supported",
         "evidence": ["Python, Java, SQL"], "question": ""}]})
    result, _, _ = run_pipeline(gap_reply=reply)
    by_name = {r["requirement"]: r for r in result["requirements"]}
    assert set(by_name) == {"Python", "SQL", "Docker"}
    assert by_name["Python"]["status"] == "Supported"
    assert by_name["SQL"]["status"] == "Not found" and by_name["Docker"]["status"] == "Not found"


# Tests that pipeline works when the judge fails
def test_pipeline_works_when_the_judge_fails(index):
    result, _, _ = run_pipeline(judge_reply=RuntimeError("down"))
    assert result["pipeline"]["judge"]["status"] == "skipped"
    assert {r["requirement"] for r in result["requirements"]} == {"Python", "SQL", "Docker"}


# Tests that unusable rag reply raises analysis error
def test_unusable_rag_reply_raises_analysis_error(index):
    with pytest.raises(analysis.AnalysisError):
        run_pipeline(gap_reply="no json here")


# Tests that unknown posting raises key error
def test_unknown_posting_raises_key_error(index):
    with pytest.raises(KeyError):
        structured_analysis.analyze_structured(RESUME, "nope", judge=FakeLLM("{}"), rag=FakeLLM("{}"), ner=FakeNer())


# Tests that run falls back to the direct pipeline without the extractor
def test_run_falls_back_to_the_direct_pipeline_without_the_extractor(index, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "PIPELINE", "structured")
    monkeypatch.setattr(config, "NER_MODEL_PATH", tmp_path / "nothing-here")
    direct = json.dumps({"requirements": [
        {"requirement": "Python", "importance": "required", "status": "Supported", "related_skill": "",
         "evidence": ["Python, Java, SQL"], "question": ""}]})
    monkeypatch.setattr(llm, "ask", lambda prompt, llm=None: direct)
    result = structured_analysis.run(RESUME, POSTING_ID)
    assert result["engine"] == "rag" and result["pipeline"]["name"] == "direct"
    assert "extractor was not found" in result["pipeline"]["fallback_reason"]
    assert "fine-tuned extractor was unavailable" in result["note"]
    assert result["requirements"][0]["requirement"] == "Python"


# Tests that run falls back when the extractor finds no skills
def test_run_falls_back_when_the_extractor_finds_no_skills(index, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "PIPELINE", "structured")
    structured.structured_for(POSTING_ID, ner=FakeNer([]))
    monkeypatch.setattr(llm, "ask", lambda prompt, llm=None: json.dumps({"requirements": []}))
    assert structured_analysis.run(RESUME, POSTING_ID)["pipeline"]["name"] == "direct"


# Tests that direct pipeline is used when switched off or provider is not openai
def test_direct_pipeline_is_used_when_switched_off_or_provider_is_not_openai(index, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda prompt, llm=None: json.dumps({"requirements": []}))
    monkeypatch.setattr(config, "PIPELINE", "direct")
    assert structured_analysis.run(RESUME, POSTING_ID)["pipeline"]["name"] == "direct"
    monkeypatch.setattr(config, "PIPELINE", "structured")
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    assert structured_analysis.run(RESUME, POSTING_ID)["pipeline"]["name"] == "direct"


# Builds a test client for the RAG routes
def _client():
    # Returns the sample resume
    def load_resume(user, db):
        return RESUME

    app = FastAPI()
    app.include_router(build_router(lambda: "user", lambda: "db", load_resume))
    return TestClient(app)


# Tests that status and structured route
def test_status_and_structured_route(index, monkeypatch):
    monkeypatch.setattr(structured, "get_ner", lambda: FakeNer())
    client = _client()
    status = client.get("/rag/status").json()
    assert status["judge_model"] == config.JUDGE_MODEL and status["rag_model"] == config.REASONING_MODEL
    assert "pipeline" in status and "structured_index_built" in status
    body = client.get(f"/rag/structured/{POSTING_ID}").json()
    assert body["structured"]["required_skills"] == ["Python", "SQL"]
    assert client.get("/rag/structured/not-a-posting").status_code == 404


# Tests that structured route is 503 without the extractor
def test_structured_route_is_503_without_the_extractor(index, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "NER_MODEL_PATH", tmp_path / "nothing-here")
    response = _client().get(f"/rag/structured/{POSTING_ID}")
    assert response.status_code == 503 and "not found" in response.json()["detail"]


# Tests that analysis route uses the structured pipeline
def test_analysis_route_uses_the_structured_pipeline(index, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "PIPELINE", "structured")
    monkeypatch.setattr(structured, "get_ner", lambda: FakeNer())
    models = {config.JUDGE_MODEL: FakeLLM(JUDGE_REPLY), config.REASONING_MODEL: FakeLLM(GAP_REPLY)}
    monkeypatch.setattr(llm, "openai_model", lambda name, effort=None: models[name])
    body = _client().get(f"/rag/analysis/{POSTING_ID}").json()
    assert body["pipeline"]["name"] == "structured" and body["engine"] == "rag"
