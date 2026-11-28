"""Safe, fact-preserving transformations for clarification answers."""
from __future__ import annotations

import re
from io import BytesIO

from docx import Document

UNSAFE_TAILORING_MESSAGE = (
    "No safe resume suggestion generated because this answer does not confirm substantial experience."
)

_NEGATIVE_ANSWER_RE = re.compile(
    r"\b(?:i\s+)?(?:have\s+(?:not|no)|have\s+basic\s+exposure\s+to|"
    r"(?:have\s+)?not\s+used|(?:have\s+)?no\s+experience|"
    r"not\s+used\s+it\s+in\s+a\s+major\s+project)\b",
    re.IGNORECASE,
)


def is_safe_answer(answer: str) -> bool:
    """Return whether an answer confirms experience suitable for a resume bullet."""
    return not _NEGATIVE_ANSWER_RE.search(answer.strip())


def resume_suggestion(answer: str) -> tuple[str, bool]:
    """Turn a positive first-person answer into a concise, fact-only bullet."""
    answer = " ".join(answer.strip().split())
    if not is_safe_answer(answer):
        return UNSAFE_TAILORING_MESSAGE, False

    # Keep the user's facts, but remove first-person framing so the result is
    # resume prose rather than a copied interview answer.
    bullet = re.sub(r"^(?:I|We)\s+", "", answer, flags=re.IGNORECASE)
    bullet = re.sub(r"^(?:have|has)\s+", "", bullet, flags=re.IGNORECASE)
    bullet = bullet.rstrip(".!? ")
    return f"- {bullet[0].upper() + bullet[1:]}", True


def build_docx(original_text: str, accepted_suggestions: list[str]) -> BytesIO:
    """Build a new DOCX; never reads from or writes to the uploaded source file."""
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
