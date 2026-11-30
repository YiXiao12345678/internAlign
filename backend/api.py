"""
InternAlign API.  Run from the project root with:

    uvicorn backend.api:app --reload

Routes
------
POST /signup, /login, GET /me           accounts (backend/auth_api.py)
GET  /health                            liveness check
GET  /postings                          list/search internship postings
GET  /postings/{id}                     one posting, fully parsed
POST /resume                            upload a resume (PDF/DOCX/TXT); replaces the active one
GET  /resume                            the active resume's metadata + detected skills
GET  /matches                           postings ranked by fit with the active resume
GET  /analysis/{posting_id}             gap analysis for one posting
"""
from __future__ import annotations

import re
import sys
import uuid
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session
from fastapi.responses import StreamingResponse

from . import config
from .auth_api import get_current_user, router as auth_router
from .database import Base, engine, get_db
from .gap_analysis import analyze_posting, rank_postings
from .models import ClarificationAnswer, Resume, TailoringEdit, User
from .postings_store import get_posting, load_postings, posting_summary
from .resume_parser import ResumeParseError, extract_text_from_bytes, split_sections
from .skills import find_skills, label
from .tailoring import build_docx, resume_suggestion

Base.metadata.create_all(bind=engine)

app = FastAPI(title="InternAlign API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)


@app.get("/health")
def health():
    return {"status": "ok", "postings_loaded": len(load_postings())}


@app.get("/")
def root():
    return {"message": "InternAlign API is running"}


# Postings
@app.get("/postings")
def list_postings(
    q: str = Query("", description="Search company, title, location or skill"),
    limit: int = Query(50, ge=1, le=200),
    _user: User = Depends(get_current_user),
):
    needle = q.strip().lower()
    results = []
    for posting in load_postings():
        summary = posting_summary(posting)
        haystack = " ".join(
            [summary["company"], summary["title"], summary["location"], *summary["required_skills"], *summary["preferred_skills"]]
        ).lower()
        if needle in haystack:
            results.append(summary)
    return {"total": len(results), "postings": results[:limit]}


@app.get("/postings/{posting_id:path}")
def read_posting(posting_id: str, _user: User = Depends(get_current_user)):
    posting = get_posting(posting_id)
    if not posting:
        raise HTTPException(status_code=404, detail="Posting not found")
    return posting


# Resume
def _active_resume(db: Session, user: User) -> Resume | None:
    return (
        db.query(Resume)
        .filter(Resume.user_id == user.id)
        .order_by(Resume.created_at.desc(), Resume.id.desc())
        .first()
    )


def _resume_payload(resume: Resume) -> dict:
    sections = split_sections(resume.text)
    return {
        "id": resume.id,
        "filename": resume.filename,
        "uploaded_at": resume.created_at.isoformat() if resume.created_at else None,
        "characters": len(resume.text),
        "sections": sorted(name for name in sections if name != "header"),
        "skills": [{"name": s, "label": label(s)} for s in find_skills(resume.text)],
    }


def _require_resume(db: Session, user: User) -> Resume:
    resume = _active_resume(db, user)
    if not resume:
        raise HTTPException(status_code=404, detail="Upload a resume first.")
    return resume


@app.post("/resume", status_code=201)
async def upload_resume(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    data = await file.read(config.MAX_RESUME_BYTES + 1)
    if len(data) > config.MAX_RESUME_BYTES:
        raise HTTPException(status_code=413, detail=f"File is too large. The limit is {config.MAX_RESUME_BYTES // (1024 * 1024)} MB.")

    filename = file.filename or "resume"
    try:
        text = extract_text_from_bytes(data, filename)
    except ResumeParseError as error:
        raise HTTPException(status_code=422, detail=str(error))

    # Keep the untouched original on disk. The stored name is generated, never the user's.
    suffix = re.sub(r"[^a-z0-9.]", "", filename.lower().rsplit(".", 1)[-1] if "." in filename else "")
    user_dir = config.UPLOAD_DIR / str(user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    stored_path = user_dir / f"{uuid.uuid4().hex}.{suffix or 'bin'}"
    stored_path.write_bytes(data)

    resume = Resume(user_id=user.id, filename=filename[:255], stored_path=str(stored_path), text=text)
    try:
        db.add(resume)
        db.commit()
    except Exception:
        db.rollback()
        stored_path.unlink(missing_ok=True)  # no row points at this file, so don't keep it
        raise
    db.refresh(resume)
    return _resume_payload(resume)


@app.get("/resume")
def read_resume(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _resume_payload(_require_resume(db, user))


# Matching
@app.get("/matches")
def matches(
    limit: int = Query(50, ge=1, le=200),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = _require_resume(db, user)
    ranked = rank_postings(load_postings(), resume.text)
    scored = [a["score"] for a in ranked if a["score"] is not None]
    return {
        "resume_id": resume.id,
        "total": len(ranked),
        "average_score": round(sum(scored) / len(scored)) if scored else None,
        "matches": [
            {
                "posting_id": a["posting_id"],
                "company": a["company"],
                "title": a["title"],
                "location": a["location"],
                "job_url": a["job_url"],
                "score": a["score"],
                "score_label": a["score_label"],
                "summary": a["summary"],
            }
            for a in ranked[:limit]
        ],
    }


@app.get("/analysis/{posting_id:path}")
def analysis(posting_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    resume = _require_resume(db, user)
    posting = get_posting(posting_id)
    if not posting:
        raise HTTPException(status_code=404, detail="Posting not found")
    return {**analyze_posting(posting, resume.text), "engine": "rules"}


# --------------------------------------------------------------------------
# Clarification answers
# --------------------------------------------------------------------------
class ClarificationAnswerRequest(BaseModel):
    requirement: str = Field(min_length=1, max_length=100)
    answer: str = Field(min_length=1, max_length=2000)

    @field_validator("requirement", "answer")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be empty")
        return value


def _requirement_in_posting_text(requirement: str, posting: dict) -> bool:
    """AI (RAG) analyses name requirements in the posting's own words ("Python", "Communication skills"),
    which differ from the rule-based skill ids ("python"). Accept those too when the posting text really
    states them. The parsed postings carry no full text, so it comes from the RAG index."""
    try:
        from internalign_rag import knowledge_base
        from internalign_rag.analysis import is_in_posting

        text = knowledge_base.posting_text(posting.get("id", ""))
    except Exception:  # RAG folder / packages missing, or the index is not built
        return False
    return bool(text) and is_in_posting(requirement, text)


def _clarification_payload(answer: ClarificationAnswer) -> dict:
    return {
        "requirement": answer.requirement,
        "answer": answer.answer,
        "updated_at": answer.updated_at.isoformat() if answer.updated_at else None,
    }


@app.get("/clarifications/{posting_id:path}")
def read_clarification_answers(
    posting_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not get_posting(posting_id):
        raise HTTPException(status_code=404, detail="Posting not found")
    answers = (
        db.query(ClarificationAnswer)
        .filter(
            ClarificationAnswer.user_id == user.id,
            ClarificationAnswer.posting_id == posting_id,
        )
        .order_by(ClarificationAnswer.requirement)
        .all()
    )
    return {"posting_id": posting_id, "answers": [_clarification_payload(answer) for answer in answers]}


@app.post("/clarifications/{posting_id:path}")
def save_clarification_answer(
    posting_id: str,
    request: ClarificationAnswerRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    posting = get_posting(posting_id)
    if not posting:
        raise HTTPException(status_code=404, detail="Posting not found")

    analysis_result = analyze_posting(posting, _require_resume(db, user).text)
    valid_requirements = {item["requirement"].lower() for item in analysis_result["requirements"]}
    if request.requirement.lower() not in valid_requirements and not _requirement_in_posting_text(
        request.requirement, posting
    ):
        raise HTTPException(status_code=400, detail="That requirement is not part of this posting")

    answer = (
        db.query(ClarificationAnswer)
        .filter(
            ClarificationAnswer.user_id == user.id,
            ClarificationAnswer.posting_id == posting_id,
            ClarificationAnswer.requirement == request.requirement,
        )
        .first()
    )
    if answer:
        answer.answer = request.answer
    else:
        answer = ClarificationAnswer(
            user_id=user.id,
            posting_id=posting_id,
            requirement=request.requirement,
            answer=request.answer,
        )
        db.add(answer)
    db.commit()
    db.refresh(answer)
    return _clarification_payload(answer)


# --------------------------------------------------------------------------
# Fact-backed tailoring drafts
# --------------------------------------------------------------------------
class TailoringEditRequest(BaseModel):
    requirement: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=2000)
    accepted: bool = False

    @field_validator("requirement", "text")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be empty")
        return value


def _tailoring_payload(edit: TailoringEdit) -> dict:
    return {
        "requirement": edit.requirement,
        "text": edit.text,
        "accepted": bool(edit.accepted),
        "updated_at": edit.updated_at.isoformat() if edit.updated_at else None,
    }


@app.get("/tailoring/{posting_id:path}/export.docx")
def export_tailoring_docx(
    posting_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    posting = get_posting(posting_id)
    if not posting:
        raise HTTPException(status_code=404, detail="Posting not found")
    resume = _require_resume(db, user)
    answers = {
        answer.requirement: answer
        for answer in db.query(ClarificationAnswer)
        .filter(ClarificationAnswer.user_id == user.id, ClarificationAnswer.posting_id == posting_id)
        .all()
    }
    edits = (
        db.query(TailoringEdit)
        .filter(
            TailoringEdit.user_id == user.id,
            TailoringEdit.posting_id == posting_id,
            TailoringEdit.accepted == 1,
        )
        .order_by(TailoringEdit.requirement)
        .all()
    )
    accepted_suggestions = []
    for edit in edits:
        answer = answers.get(edit.requirement)
        if not answer:
            continue
        _, safe = resume_suggestion(answer.answer)
        if safe and edit.text.strip():
            accepted_suggestions.append(edit.text.strip())
    if not accepted_suggestions:
        raise HTTPException(
            status_code=400,
            detail="No accepted tailoring suggestions are available for this posting.",
        )

    company = re.sub(r"[^a-z0-9]+", "-", posting.get("company", "internalign").lower()).strip("-")
    filename = f"{company or 'internalign'}-tailored-resume.docx"
    document = build_docx(resume.text, accepted_suggestions)
    return StreamingResponse(
        document,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"},
    )


@app.get("/tailoring/{posting_id:path}")
def read_tailoring_draft(
    posting_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    posting = get_posting(posting_id)
    if not posting:
        raise HTTPException(status_code=404, detail="Posting not found")
    resume = _require_resume(db, user)
    answers = {
        answer.requirement: answer
        for answer in db.query(ClarificationAnswer)
        .filter(ClarificationAnswer.user_id == user.id, ClarificationAnswer.posting_id == posting_id)
        .all()
    }
    edits = {
        edit.requirement: edit
        for edit in db.query(TailoringEdit)
        .filter(TailoringEdit.user_id == user.id, TailoringEdit.posting_id == posting_id)
        .all()
    }
    suggestions = []
    for requirement, answer in sorted(answers.items()):
        edit = edits.get(requirement)
        generated_text, safe = resume_suggestion(answer.answer)
        suggestions.append({
            "requirement": requirement,
            "answer": answer.answer,
            "suggested_text": edit.text if edit and safe else generated_text,
            "safe": safe,
            "accepted": bool(edit.accepted) if edit and safe else False,
            "updated_at": edit.updated_at.isoformat() if edit and edit.updated_at else None,
        })
    return {"posting_id": posting_id, "suggestions": suggestions}


@app.post("/tailoring/{posting_id:path}")
def save_tailoring_edit(
    posting_id: str,
    request: TailoringEditRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not get_posting(posting_id):
        raise HTTPException(status_code=404, detail="Posting not found")
    answer = (
        db.query(ClarificationAnswer)
        .filter(
            ClarificationAnswer.user_id == user.id,
            ClarificationAnswer.posting_id == posting_id,
            ClarificationAnswer.requirement == request.requirement,
        )
        .first()
    )
    if not answer:
        raise HTTPException(status_code=400, detail="Answer the clarification question before tailoring")
    _, safe = resume_suggestion(answer.answer)
    if not safe:
        raise HTTPException(
            status_code=400,
            detail="This answer does not confirm substantial experience, so it cannot be accepted as a resume suggestion",
        )
    edit = (
        db.query(TailoringEdit)
        .filter(
            TailoringEdit.user_id == user.id,
            TailoringEdit.posting_id == posting_id,
            TailoringEdit.requirement == request.requirement,
        )
        .first()
    )
    if edit:
        edit.text = request.text
        edit.accepted = int(request.accepted)
    else:
        edit = TailoringEdit(
            user_id=user.id,
            posting_id=posting_id,
            requirement=request.requirement,
            text=request.text,
            accepted=int(request.accepted),
        )
        db.add(edit)
    db.commit()
    db.refresh(edit)
    return _tailoring_payload(edit)


# --------------------------------------------------------------------------
# RAG workflow (ai-workflow/): /rag/status, /rag/matches, /rag/analysis/{posting_id}
# Optional: the rest of the API keeps working if the folder or its packages are missing.
def _rag_resume_text(user: User, db: Session, resume_id: int | None = None) -> str:
    if resume_id is None:
        return _require_resume(db, user).text
    resume = db.query(Resume).filter(Resume.id == resume_id, Resume.user_id == user.id).first()
    if not resume:  # someone else's resume looks exactly like a missing one
        raise HTTPException(status_code=404, detail="Resume not found")
    return resume.text


def _rag_saved_answers(user: User, db: Session, posting_id: str) -> list[dict]:
    rows = (
        db.query(ClarificationAnswer)
        .filter(ClarificationAnswer.user_id == user.id, ClarificationAnswer.posting_id == posting_id)
        .order_by(ClarificationAnswer.requirement)
        .all()
    )
    return [{"requirement": row.requirement, "answer": row.answer} for row in rows]


try:
    sys.path.insert(0, str(config.PROJECT_ROOT / "ai-workflow"))
    from internalign_rag.router import build_router

    app.include_router(build_router(get_current_user, get_db, _rag_resume_text, _rag_saved_answers))
except ImportError as error:
    print(f"RAG routes not loaded: {error}")
