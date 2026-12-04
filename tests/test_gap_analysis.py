from backend.gap_analysis import NOT_FOUND, PARTIAL, SUPPORTED, analyze_posting, rank_postings

RESUME = """Sam Student
SKILLS
Python, Java, SQL, C++
EXPERIENCE
• Built a Python tool that validates RF test logs
PROJECTS
• Trained a PyTorch image classifier
"""

POSTING = {
    "id": "x:1",
    "company": "Acme",
    "title": "SWE Intern",
    "required_skills": ["python", "c++", "machine learning", "rust"],
    "preferred_skills": ["java"],
}


# Indexes the analysis requirements by skill
def by_skill(analysis):
    return {r["requirement"]: r for r in analysis["requirements"]}


# Tests that statuses
def test_statuses():
    result = by_skill(analyze_posting(POSTING, RESUME))
    assert result["python"]["status"] == SUPPORTED
    assert result["python"]["evidence_type"] == "demonstrated"
    assert result["c++"]["status"] == SUPPORTED
    assert result["c++"]["evidence_type"] == "listed"
    assert result["machine learning"]["status"] == PARTIAL
    assert result["machine learning"]["related_skill"] == "pytorch"
    assert result["rust"]["status"] == NOT_FOUND


# Tests that evidence is verbatim resume text
def test_evidence_is_verbatim_resume_text():
    result = by_skill(analyze_posting(POSTING, RESUME))
    for req in result.values():
        for line in req["resume_evidence"]:
            assert line in RESUME


# Tests that every gap gets a question and supported demonstrated does not
def test_every_gap_gets_a_question_and_supported_demonstrated_does_not():
    result = by_skill(analyze_posting(POSTING, RESUME))
    assert result["rust"]["clarification"]["kind"] == "missing"
    assert result["machine learning"]["clarification"]["kind"] == "partial"
    assert result["c++"]["clarification"]["kind"] == "strengthen"
    assert result["python"]["clarification"] is None


# Tests that score weights required over preferred
def test_score_weights_required_over_preferred():
    analysis = analyze_posting(POSTING, RESUME)
    assert analysis["score"] == 67


# Tests that posting without skills has no score
def test_posting_without_skills_has_no_score():
    analysis = analyze_posting({"id": "y", "company": "B", "title": "T"}, RESUME)
    assert analysis["score"] is None
    assert analysis["note"]


# Tests that ranking orders best first and unscored last
def test_ranking_orders_best_first_and_unscored_last():
    easy = {"id": "a", "company": "A", "title": "T", "required_skills": ["python"]}
    hard = {"id": "b", "company": "B", "title": "T", "required_skills": ["rust"]}
    empty = {"id": "c", "company": "C", "title": "T"}
    ranked = rank_postings([empty, hard, easy], RESUME)
    assert [a["posting_id"] for a in ranked] == ["a", "b", "c"]


import pytest

from backend.gap_analysis import score_label


# Tests that score label boundaries
@pytest.mark.parametrize(
    "score, label",
    [(100, "Excellent match"), (85, "Excellent match"), (84, "Strong match"), (70, "Strong match"),
     (69, "Partial match"), (50, "Partial match"), (49, "Stretch"), (0, "Stretch"), (None, "Not enough detail")],
)
def test_score_label_boundaries(score, label):
    assert score_label(score) == label


# Tests that equal scores are ordered by company name
def test_equal_scores_are_ordered_by_company_name():
    zeta = {"id": "z", "company": "Zeta", "title": "T", "required_skills": ["python"]}
    alpha = {"id": "a", "company": "Alpha", "title": "T", "required_skills": ["python"]}
    assert [a["posting_id"] for a in rank_postings([zeta, alpha], RESUME)] == ["a", "z"]


# Tests that posting with only preferred skills is still scored
def test_posting_with_only_preferred_skills_is_still_scored():
    posting = {"id": "p", "company": "P", "title": "T", "required_skills": [], "preferred_skills": ["python"]}
    analysis = analyze_posting(posting, RESUME)
    assert analysis["score"] == 100
    assert analysis["requirements"][0]["importance"] == "preferred"


# Tests that postings from the first parser version use skills mentioned as required
def test_postings_from_the_first_parser_version_use_skills_mentioned_as_required():
    analysis = analyze_posting({"id": "old", "company": "O", "title": "T", "skills_mentioned": ["python", "rust"]}, RESUME)
    assert {r["requirement"]: r["importance"] for r in analysis["requirements"]} == {
        "python": "required",
        "rust": "required",
    }
    assert analysis["score"] == 50


# Tests that required gaps are listed before preferred ones
def test_required_gaps_are_listed_before_preferred_ones():
    posting = {"id": "o", "company": "O", "title": "T", "required_skills": ["python"], "preferred_skills": ["rust"]}
    order = [(r["requirement"], r["importance"]) for r in analyze_posting(posting, RESUME)["requirements"]]
    assert order == [("python", "required"), ("rust", "preferred")]


# Tests that resume with no matching skills scores zero not none
def test_resume_with_no_matching_skills_scores_zero_not_none():
    analysis = analyze_posting({"id": "x", "company": "X", "title": "T", "required_skills": ["rust"]}, "Just a name and nothing else here at all")
    assert analysis["score"] == 0
    assert analysis["summary"]["Not found"] == 1
