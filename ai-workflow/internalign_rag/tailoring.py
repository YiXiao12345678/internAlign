from __future__ import annotations

import re

from . import analysis, config, knowledge_base, llm

UNSAFE_MESSAGE = (
    "No safe resume suggestion generated because this answer does not confirm substantial experience."
)
NOT_IN_POSTING_MESSAGE = "No suggestion generated because this requirement is not part of the posting."
MAX_ANSWERS = 12
MAX_BULLET_CHARS = 300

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

PROMPT = """You help a student improve their resume for one internship posting.

Rules:
- Use ONLY facts from the RESUME and from the student's ANSWER. Never invent tools, projects, employers,
  dates, results or numbers.
- Do not add results, benefits or praise the answer does not state (no "to improve efficiency",
  "demonstrating strong skills", "leading to better performance").
- For each item write ONE resume bullet: start with a past-tense action verb, at most 30 words, stating what
  the ANSWER says. Use the posting's wording for the requirement only when it names the same thing.
- item: the number of the item below that the bullet is for. Write one entry per item, in order.
- original: copy EXACTLY one existing resume line that the bullet should replace or extend. If the answer
  describes something new that has no matching resume line, leave original empty.
- reason: one short sentence on why the bullet helps for this posting and which fact it comes from.
- If an answer does not clearly state hands-on experience, leave suggested empty.

Reply with ONLY this JSON and nothing else:
{{"suggestions": [{{"item": 1, "original": "<exact resume line, or empty>", "suggested": "<one bullet>", "reason": "<one sentence>"}}]}}

POSTING EXCERPTS:
{posting}

RESUME:
{resume}

ITEMS (requirement -> the student's answer):
{items}
"""


# True when the answer confirms experience that can go on a resume
def is_safe_answer(answer: str) -> bool:
    return not _NEGATIVE_ANSWER_RE.search(answer.strip())


# One line, no bullet marker, trimmed
def clean_bullet(text: str) -> str:
    text = " ".join(str(text).strip().split())
    text = re.sub(r"^[-*•·]+\s*", "", text)
    return text.rstrip()


# Plain rewrite of the student's own answer: drop the first-person opening, keep every fact
def answer_to_bullet(answer: str) -> str:
    text = clean_bullet(answer)
    text = re.sub(r"^(?:yes[,.]?\s*)?(?:i|we)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:have|has)\s+", "", text, flags=re.IGNORECASE)
    text = text.rstrip(".!? ")
    if not text:
        return ""
    return text[0].upper() + text[1:]


_CLAIM_RE = re.compile(
    r"\b(?:enhanc\w*|improv\w*|increas\w*|reduc\w*|optimi[sz]\w*|streamlin\w*|boost\w*|accelerat\w*|"
    r"demonstrat\w*|showcas\w*|highlight\w*|strong|excellent|expert\w*|proficien\w*|efficien\w*|"
    r"successful\w*|seamless\w*|robust|scalab\w*)\b",
    re.IGNORECASE,
)

_FREE_WORDS = {
    "that", "this", "with", "from", "into", "onto", "over", "across", "under", "using", "used", "their", "them",
    "they", "than", "then", "also", "both", "each", "while", "which", "where", "when", "within", "through",
    "during", "about", "between", "after", "before", "along", "among", "being", "have", "has", "had", "were",
    "was", "will", "would", "your", "other", "such", "more", "most", "some", "only", "course", "project",
}

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]*|\d[\d,.]*%?")


# Returns the set of lowercase tokens in a text
def _word_set(text: str) -> set[str]:
    found = set()
    for token in _TOKEN_RE.findall(text):
        found.add(token.lower().strip(".-,"))
    return found


# Numbers and tool / proper names in `suggested` that none of the sources contain
def unsupported_facts(suggested: str, *sources: str) -> list[str]:
    known = set()
    for source in sources:
        known |= _word_set(source)
    known_text = " ".join(" ".join(sources).lower().split())
    missing = []
    for match in _CLAIM_RE.finditer(suggested):
        if match.group(0).lower() not in known_text:
            missing.append(match.group(0))
    tokens = _TOKEN_RE.findall(suggested)
    for index, token in enumerate(tokens):
        key = token.lower().strip(".-,")
        if key in known or key in known_text:
            continue
        if token[0].isdigit():
            missing.append(token)
            continue
        name_like = (
            (index > 0 and token[0].isupper())
            or any(character.isupper() for character in token[1:])
            or any(character.isdigit() or character in "+#" for character in token)
        )
        if name_like and not (index == 0 and token[1:].islower()):
            missing.append(token)
    known_stems = {word[:5] for word in known if len(word) >= 4}
    flagged = {item.lower() for item in missing}
    for index, token in enumerate(tokens):
        key = token.lower().strip(".-,")
        if index == 0 or len(key) < 4 or key in _FREE_WORDS or key in flagged or token[0].isdigit():
            continue
        if key[:5] not in known_stems:
            missing.append(token)
            flagged.add(key)
    return missing


# The actual resume line that contains `quote` (ignoring case, bullets and spacing), or None
def find_resume_line(quote: str, resume_text: str) -> str | None:
    needle = analysis._normalize(quote)
    if len(needle) < 3:
        return None
    for line in resume_text.splitlines():
        if needle in analysis._normalize(line):
            return clean_bullet(line)
    if analysis.is_in_resume(quote, resume_text):
        return clean_bullet(quote)
    return None


# Fills the tailoring prompt with excerpts, resume and answers
def build_prompt(context: list[dict], resume_text: str, items: list[tuple[str, str]]) -> str:
    excerpts = []
    for hit in context:
        excerpts.append(hit["text"])
    lines = []
    for number, (requirement, answer) in enumerate(items, start=1):
        lines.append(f'{number}. {requirement} -> "{" ".join(answer.split())}"')
    return PROMPT.format(
        posting="\n---\n".join(excerpts),
        resume=resume_text[: config.MAX_RESUME_CHARS],
        items="\n".join(lines),
    )


# The model's `suggestions` list (code fences and extra prose tolerated)
def parse_suggestions(reply: str) -> list[dict]:
    import json

    start = reply.find("{")
    end = reply.rfind("}")
    if start == -1 or end <= start:
        raise analysis.AnalysisError("The model did not return JSON.")
    try:
        data = json.loads(reply[start : end + 1])
    except json.JSONDecodeError as error:
        raise analysis.AnalysisError(f"The model returned malformed JSON: {error}")
    if not isinstance(data, dict) or not isinstance(data.get("suggestions"), list):
        raise analysis.AnalysisError("The model's JSON has no 'suggestions' list.")
    return [item for item in data["suggestions"] if isinstance(item, dict)]


# Builds one suggestion record
def _entry(requirement, answer, *, original=None, suggested=None, reason="", status, source=None) -> dict:
    return {
        "requirement": requirement,
        "answer": answer,
        "original": original,
        "suggested": suggested,
        "reason": reason,
        "safe": status == "suggested",
        "status": status,
        "source": source,
    }


# Builds a record that explains why no bullet is offered
def _no_suggestion(requirement: str, answer: str, reason: str) -> dict:
    return _entry(requirement, answer, reason=reason, status="no_safe_suggestion")


# Check one model suggestion against the safety rules; fall back to the student's own words
def _from_model(requirement: str, answer: str, raw: dict | None, resume_text: str) -> dict:
    fallback_text = answer_to_bullet(answer)
    fallback_reason = (
        "Your answer, reworded as a resume bullet. Nothing was added that you did not say."
    )
    if raw is not None and not clean_bullet(raw.get("suggested", "")):
        return _no_suggestion(requirement, answer, UNSAFE_MESSAGE)
    if raw is None:
        source = "answer"
        suggested, reason = fallback_text, fallback_reason
        original = None
    else:
        suggested = clean_bullet(raw.get("suggested", ""))
        reason = " ".join(str(raw.get("reason", "")).split()) or "Rewritten from your answer for this posting."
        quote = str(raw.get("original", "")).strip()
        original = find_resume_line(quote, resume_text) if quote else None
        source = "rag"
        extra = unsupported_facts(suggested, resume_text, answer, requirement)
        if extra or len(suggested) > MAX_BULLET_CHARS:
            suggested, source = fallback_text, "answer"
            reason = (
                "Your answer, reworded as a resume bullet. The generated wording added details that are in "
                "neither your resume nor your answer, so it was not used."
            )
    if not suggested:
        return _no_suggestion(requirement, answer, UNSAFE_MESSAGE)
    return _entry(requirement, answer, original=original, suggested=suggested, reason=reason,
                  status="suggested", source=source)


# Suggest resume bullets for one posting from the student's clarification answers
def tailor(resume_text: str, posting_id: str, answers: list[dict], model=None) -> dict:
    metadata = knowledge_base.posting_metadata(posting_id)
    if metadata is None:
        raise KeyError(posting_id)
    posting_text = knowledge_base.posting_text(posting_id)
    if model is None and config.PIPELINE == "structured" and config.LLM_PROVIDER == "openai":
        try:
            model = llm.openai_model(config.REASONING_MODEL)
        except llm.LLMNotConfigured:
            model = None

    entries: dict[str, dict] = {}
    order: list[str] = []
    to_ask: list[tuple[str, str]] = []
    for item in answers[:MAX_ANSWERS]:
        requirement = str(item.get("requirement", "")).strip()
        answer = " ".join(str(item.get("answer", "")).split())
        if not requirement or requirement in entries:
            continue
        order.append(requirement)
        if not answer or not is_safe_answer(answer):
            entries[requirement] = _no_suggestion(requirement, answer, UNSAFE_MESSAGE)
        elif not analysis.is_in_posting(requirement, posting_text):
            entries[requirement] = _no_suggestion(requirement, answer, NOT_IN_POSTING_MESSAGE)
        else:
            entries[requirement] = None
            to_ask.append((requirement, answer))

    used_model = None
    if to_ask:
        context = analysis.retrieve_posting_context(posting_id)
        reply = llm.ask(build_prompt(context, resume_text, to_ask), llm=model)
        used_model = llm.last_model_used or llm.model_name()
        by_item = {}
        by_name = {}
        for raw in parse_suggestions(reply):
            try:
                by_item.setdefault(int(raw.get("item")), raw)
            except (TypeError, ValueError):
                pass
            by_name.setdefault(str(raw.get("requirement", "")).strip().lower(), raw)
        for number, (requirement, answer) in enumerate(to_ask, start=1):
            raw = by_item.get(number) or by_name.get(requirement.lower())
            entries[requirement] = _from_model(requirement, answer, raw, resume_text)

    suggestions = [entries[name] for name in order]
    count = sum(1 for entry in suggestions if entry["status"] == "suggested")
    note = None
    if not suggestions:
        note = "No clarification answers were provided."
    elif count == 0:
        note = "None of the answers confirm experience that can safely go on a resume."
    return {
        "engine": "rag",
        "model": used_model,
        "posting_id": posting_id,
        "company": metadata.get("company", ""),
        "title": metadata.get("title", ""),
        "suggestions": suggestions,
        "suggested_count": count,
        "note": note,
    }
