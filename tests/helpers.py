"""Sample data shared by the web-app tests (no side effects, safe to import anywhere)."""

PASSWORD = "password123"

RESUME = (
    "Sam Student\n"
    "SKILLS\n"
    "Python, Java\n"
    "EXPERIENCE\n"
    "- Built a Python tool for log validation at a lab\n"
)

POSTINGS = [
    # python is covered, rust is not                      -> score 50
    {"id": "t:1", "company": "Acme", "title": "SWE Intern", "location": "Remote",
     "required_skills": ["python", "rust"], "preferred_skills": []},
    # everything is covered                               -> score 100
    {"id": "t:2", "company": "Beta", "title": "Data Intern", "location": "San Jose, CA",
     "required_skills": ["python"], "preferred_skills": ["java"]},
    # no detectable skills                                -> no score, sorted last
    {"id": "t:3", "company": "Gamma", "title": "Ops Intern", "location": "",
     "required_skills": [], "preferred_skills": []},
]
