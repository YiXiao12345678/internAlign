"""
The structured RAG pipeline (Components 1 and 2):

    posting --RoBERTa--> structured JSON --GPT-5 nano judge--> checked list --GPT-5 mini + resume--> gap analysis

1. The fine-tuned RoBERTa reads the posting and returns the structured record (structured.py).
2. A judge (GPT-5 nano) checks that record against the posting text. It corrects required / preferred, the
   extractor's weakest point, and flags items that look like fragments or perks. It never adds, renames or removes.
3. The RAG model (GPT-5 mini) compares the checked requirements with the resume and returns status, resume quotes
   and a question per gap. The same truthfulness guards as before run last: a quote must really be in the resume,
   or the status becomes "Not found", and every requirement comes from the extractor, never from the model.

`run()` is what the API calls. If the extractor is unavailable, or finds nothing, it falls back to the older
pipeline in which one GPT model reads the whole posting (analysis.analyze).
"""
from __future__ import annotations

import json

from . import analysis, config, knowledge_base, llm, structured

JUDGE_PROMPT = """You check what an extraction model pulled out of ONE internship posting. Each item below is a skill or
qualification the model says the posting asks for, with the importance it chose.

For every item decide:
- keep: true by default. Use false ONLY when the item is clearly not something a candidate needs: a broken
  sentence fragment, a company, product or team name, a perk or benefit, or a location. A short or general skill
  ("communication", "problem solving", "statistics") is still a requirement, so keep it. When in doubt, keep it.
- importance: "required" if the posting treats it as a minimum or basic qualification or states it as a need;
  "preferred" if the posting says preferred, nice to have, a plus, bonus, ideally or similar. Go by the posting's own
  words. If the posting is unclear, keep the importance given.
Do not add, rename or reorder items.

Reply with ONLY this JSON and nothing else:
{{"items": [{{"item": 1, "keep": true, "importance": "required"}}]}}

POSTING:
{posting}

ITEMS:
{items}
"""

GAP_PROMPT = """You compare a student's resume with the requirements of one internship posting.

Rules:
- Use ONLY the resume text below. Never invent experience, tools, projects or numbers.
- Judge exactly the requirements in the list below, in the same order. Give each the number it has in the list as
  "item". Do not add, remove or rename any.
- Give each a status:
  "Supported": the resume clearly shows it.
  "Partially supported": the resume shows a closely related skill; name it in related_skill.
  "Not found": no evidence in the resume.
- evidence: copy up to 2 lines EXACTLY as written in the resume. If you cannot quote the
  resume, the status must be "Not found" and evidence must be empty.
- question: for "Partially supported" and "Not found", one short, specific question asking whether the student has
  this experience (never assume they do). Name the requirement, and when the resume shows something related, mention
  it. Otherwise leave it empty.

Reply with ONLY this JSON and nothing else:
{{"requirements": [{{"item": 1, "requirement": "Python", "importance": "required", "status": "Supported", "related_skill": "", "evidence": ["exact resume line"], "question": ""}}]}}

ABOUT THE POSTING:
{context}

REQUIREMENTS TO JUDGE:
{requirements}

RESUME:
{resume}
"""

MAX_JUDGE_POSTING_CHARS = 9000


def numbered(items: list[dict]) -> str:
    lines = []
    for number, item in enumerate(items, start=1):
        lines.append(f"{number}. {item['requirement']} ({item['importance']})")
    return "\n".join(lines)


def apply_judge(items: list[dict], reply_text: str) -> tuple[list[dict], dict]:
    """Apply the judge's decisions. It corrects required / preferred; items it doubts are only flagged.

    Removing items was tried and measured on the validation split: most of what the judge wanted to remove was a
    real requirement, so removal lowered recall. Correcting importance raised its accuracy, so only that is applied.
    The judge never adds or renames an item.
    """
    try:
        start = reply_text.find("{")
        end = reply_text.rfind("}")
        data = json.loads(reply_text[start:end + 1])
        decisions = data["items"]
        if not isinstance(decisions, list):
            raise ValueError("no items list")
    except (ValueError, KeyError, TypeError) as error:
        return items, {"status": "skipped", "reason": f"The judge's reply could not be read ({error}).",
                       "flagged": [], "relabelled": 0}
    by_item = {}
    for decision in decisions:
        if isinstance(decision, dict):
            try:
                by_item[int(decision.get("item"))] = decision
            except (TypeError, ValueError):
                continue
    checked = []
    flagged = []
    relabelled = 0
    for number, item in enumerate(items, start=1):
        decision = by_item.get(number)
        importance = item["importance"]
        if decision is not None:
            if decision.get("keep") is False:
                flagged.append(item["requirement"])
            wanted = str(decision.get("importance", importance)).lower()
            if wanted in ("required", "preferred") and wanted != importance:
                importance = wanted
                relabelled += 1
        checked.append({"requirement": item["requirement"], "importance": importance})
    return checked, {"status": "checked", "reason": "", "flagged": flagged, "relabelled": relabelled}


def judge_structured(items: list[dict], posting_text: str, judge) -> tuple[list[dict], dict]:
    """Ask the judge to check the extracted requirements. A failing judge never stops the analysis."""
    if not items:
        return items, {"status": "checked", "reason": "", "flagged": [], "relabelled": 0}
    prompt = JUDGE_PROMPT.format(posting=posting_text[:MAX_JUDGE_POSTING_CHARS], items=numbered(items))
    try:
        reply = llm.ask(prompt, llm=judge)
    except llm.LLMNotConfigured:
        raise
    except Exception as error:  # noqa: BLE001 - the judge is a safety net, not a dependency
        return items, {"status": "skipped", "reason": f"The judge request failed: {str(error)[:120]}",
                       "flagged": [], "relabelled": 0}
    return apply_judge(items, reply)


def posting_context(metadata: dict, record: dict) -> str:
    lines = [f"{metadata.get('company', '') or record.get('company', '')} - {metadata.get('title', '')}"]
    if record.get("experience_level"):
        lines.append(f"Experience level: {record['experience_level']}")
    if record.get("education"):
        lines.append(f"Education: {record['education']}")
    if record.get("tech_stack"):
        lines.append("Tech stack: " + ", ".join(record["tech_stack"][:12]))
    if record.get("responsibilities"):
        lines.append("Responsibilities: " + " | ".join(record["responsibilities"][:6]))
    return "\n".join(lines)


def _model_or_none(name: str):
    try:
        return llm.openai_model(name)
    except llm.LLMNotConfigured:
        return None


def analyze_structured(resume_text: str, posting_id: str, judge=None, rag=None, ner=None) -> dict:
    """The full structured pipeline for one posting. Raises structured.NerNotAvailable if the extractor is missing."""
    metadata = knowledge_base.posting_metadata(posting_id)
    if metadata is None:
        raise KeyError(posting_id)
    posting_text = structured.raw_text(posting_id)
    record = structured.structured_for(posting_id, ner=ner)
    listed = structured.requirements_from(record, analysis.MAX_REQUIREMENTS * 2)
    if not listed:
        raise structured.NerNotAvailable("The extractor found no skills in this posting.")

    judge_model = judge if judge is not None else llm.openai_model(config.JUDGE_MODEL, config.JUDGE_EFFORT)
    rag_model = rag if rag is not None else llm.openai_model(config.REASONING_MODEL)
    checked, judge_info = judge_structured(listed, posting_text, judge_model)
    checked = checked[: analysis.MAX_REQUIREMENTS]

    prompt = GAP_PROMPT.format(
        context=posting_context(metadata, record), requirements=numbered(checked),
        resume=resume_text[: config.MAX_RESUME_CHARS],
    )
    reply = llm.ask(prompt, llm=rag_model)
    data = analysis.parse_json_reply(reply)
    # Match the model's answers to the checked list by item number (then by name). Every checked requirement is
    # reported under its own name; one the model skipped or renamed is never lost, it just has no evidence.
    by_item = {}
    by_name = {}
    for entry in data["requirements"]:
        if not isinstance(entry, dict):
            continue
        try:
            by_item.setdefault(int(entry.get("item")), entry)
        except (TypeError, ValueError):
            pass
        by_name.setdefault(str(entry.get("requirement", "")).strip().lower(), entry)
    ordered = []
    for number, item in enumerate(checked, start=1):
        entry = by_item.get(number) or by_name.get(item["requirement"].lower())
        entry = dict(entry) if entry else {"status": analysis.NOT_FOUND, "evidence": []}
        entry["requirement"] = item["requirement"]
        entry["importance"] = item["importance"]  # the checked list decides required / preferred
        ordered.append(entry)
    ungrounded = 0
    results, removed = analysis.verify_requirements(ordered, resume_text)
    results.sort(key=analysis._sort_key)

    summary = {analysis.SUPPORTED: 0, analysis.PARTIAL: 0, analysis.NOT_FOUND: 0}
    questions = []
    for result in results:
        summary[result["status"]] += 1
        if result["clarification"]:
            question = dict(result["clarification"])
            question["requirement"] = result["requirement"]
            questions.append(question)
    score = analysis.score_requirements(results)
    note = None
    if not results:
        note = "The model did not find specific requirements in this posting, so a match score isn't available."
    return {
        "engine": "rag",
        "model": f"{structured.model_tag()} + {config.JUDGE_MODEL} + {config.REASONING_MODEL}",
        "pipeline": {
            "name": "structured",
            "extractor": f"fine-tuned {structured.model_tag()}",
            "judge_model": config.JUDGE_MODEL,
            "rag_model": config.REASONING_MODEL,
            "judge": judge_info,
        },
        "structured": record,
        "posting_id": posting_id,
        "company": metadata.get("company", ""),
        "title": metadata.get("title", ""),
        "location": metadata.get("location", ""),
        "job_url": metadata.get("url", ""),
        "score": score,
        "score_label": analysis.score_label(score),
        "summary": summary,
        "requirements": results,
        "clarification_questions": questions,
        "retrieved_chunks": 0,
        "unverified_quotes_removed": removed,
        "ungrounded_requirements_removed": ungrounded,
        "note": note,
    }


def use_structured_pipeline() -> bool:
    return config.PIPELINE == "structured" and config.LLM_PROVIDER == "openai"


def run(resume_text: str, posting_id: str) -> dict:
    """What the API calls: the structured pipeline, or the older one when the extractor is unavailable."""
    if use_structured_pipeline():
        try:
            return analyze_structured(resume_text, posting_id)
        except structured.NerNotAvailable as error:
            result = analysis.analyze(resume_text, posting_id)
            result["pipeline"] = {"name": "direct", "fallback_reason": str(error)}
            result["note"] = result.get("note") or "The fine-tuned extractor was unavailable, so GPT read the whole posting."
            return result
    result = analysis.analyze(resume_text, posting_id)
    result["pipeline"] = {"name": "direct"}
    return result
