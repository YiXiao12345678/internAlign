from __future__ import annotations

import re
from io import BytesIO

from docx import Document

UNSAFE_TAILORING_MESSAGE = (
    "No safe resume suggestion generated because this answer does not confirm substantial experience."
)

_NEGATIVE_ANSWER_RE = re.compile(
    r"^\s*(?:no|nope|nah|none|never|not(?!\s+only))(?![\w\-])"
    r"|\bhaven['’]?t\b|\bhave\s+(?:not(?!\s+only)|no|never)\b"
    r"|\b(?:don['’]?t|do\s+not|didn['’]?t|did\s+not)\s+(?:have|know|use|used|work|worked)\b(?!\s+to\b)"
    r"|\bnever\s+(?:really\s+|actually\s+)?(?:used|worked|tried|done|built|learned|learnt|touched|had)\b"
    r"|\bnot\s+(?:really\s+)?(?:used|familiar|experienced)\b"
    r"|\bno\s+(?:[\w\-]+\s+){0,3}experience\b"
    r"|\bhave\s+basic\s+exposure\s+to\b",
    re.IGNORECASE,
)


# Return whether an answer confirms experience suitable for a resume bullet
def is_safe_answer(answer: str) -> bool:
    return not _NEGATIVE_ANSWER_RE.search(answer.strip())


# Turn a positive first-person answer into a concise, fact-only bullet
def resume_suggestion(answer: str) -> tuple[str, bool]:
    answer = " ".join(answer.strip().split())
    if not is_safe_answer(answer):
        return UNSAFE_TAILORING_MESSAGE, False

    bullet = re.sub(r"^(?:I|We)\s+", "", answer, flags=re.IGNORECASE)
    bullet = re.sub(r"^(?:have|has)\s+", "", bullet, flags=re.IGNORECASE)
    bullet = bullet.rstrip(".!? ")
    return f"- {bullet[0].upper() + bullet[1:]}", True


# Build a new DOCX; never reads from or writes to the uploaded source file
def build_docx(original_text: str, accepted_suggestions: list[str]) -> BytesIO:
    document = Document()
    for line in original_text.splitlines() or [""]:
        document.add_paragraph(line)
    document.add_heading("Accepted tailoring suggestions", level=1)
    for suggestion in accepted_suggestions:
        document.add_paragraph(suggestion)

    output = BytesIO()
    document.save(output)
    output.seek(0)
    return output
