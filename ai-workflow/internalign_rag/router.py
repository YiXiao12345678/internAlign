"""
FastAPI routes for the RAG workflow.

The router is built from three pieces supplied by the main API (auth, database
session and a way to read the signed-in user's resume text), so this package
never imports from backend/ and can be tested on its own.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from . import analysis, config, knowledge_base, llm, structured, structured_analysis, tailoring


class AnswerIn(BaseModel):
    requirement: str = Field(min_length=1, max_length=100)
    answer: str = Field(min_length=1, max_length=2000)

    @field_validator("requirement", "answer")
    @classmethod
    def _clean(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be empty")
        return value


class TailorRequest(BaseModel):
    """Both fields are optional: the active resume and the saved clarification answers are the defaults."""

    resume_id: int | None = None
    answers: list[AnswerIn] | None = Field(default=None, max_length=tailoring.MAX_ANSWERS)


def build_router(auth_dependency, db_dependency, load_resume_text, load_saved_answers=None) -> APIRouter:
    """`load_resume_text(user, db)` must return the active resume's text or raise HTTPException.

    Tailoring extras (both optional):
      * `load_resume_text(user, db, resume_id)` is called when the request names a resume_id; it must
        raise HTTPException(404) for a resume that is not the user's.
      * `load_saved_answers(user, db, posting_id)` returns [{"requirement", "answer"}, ...]; it is used
        when the request carries no answers.
    """
    router = APIRouter(prefix="/rag", tags=["rag"])

    @router.get("/status")
    def rag_status(_user=Depends(auth_dependency)):
        built = knowledge_base.index_exists()
        return {
            "index_built": built,
            "chunks": knowledge_base.chunk_count() if built else 0,
            "provider": config.LLM_PROVIDER,
            "model": llm.model_name(),
            "embedding_model": config.EMBEDDING_MODEL,
            "pipeline": "structured" if structured_analysis.use_structured_pipeline() else "direct",
            "extractor": structured.model_tag() if (Path(config.NER_MODEL_PATH) / "model.safetensors").exists() else None,
            "judge_model": config.JUDGE_MODEL,
            "rag_model": config.REASONING_MODEL,
            "structured_index_built": knowledge_base.structured_index_exists(),
        }

    @router.get("/analysis/{posting_id:path}")
    def rag_analysis(
        posting_id: str,
        user=Depends(auth_dependency),
        db=Depends(db_dependency),
    ):
        resume_text = load_resume_text(user, db)
        try:
            return structured_analysis.run(resume_text, posting_id)
        except knowledge_base.IndexNotBuilt as error:
            raise HTTPException(status_code=503, detail=str(error))
        except KeyError:
            raise HTTPException(status_code=404, detail="Posting not found in the RAG index.")
        except llm.LLMNotConfigured as error:
            raise HTTPException(status_code=503, detail=str(error))
        except analysis.AnalysisError as error:
            raise HTTPException(status_code=502, detail=f"The model's answer could not be used. {error}")
        except Exception as error:
            raise HTTPException(status_code=502, detail=f"The language model request failed: {error}")

    @router.get("/structured/{posting_id:path}")
    def rag_structured(posting_id: str, _user=Depends(auth_dependency)):
        """Component 1's output for one posting: the eight structured fields from the fine-tuned model."""
        try:
            return {"posting_id": posting_id, "extractor": structured.model_tag(),
                    "structured": structured.structured_for(posting_id)}
        except KeyError:
            raise HTTPException(status_code=404, detail="Posting not found in the RAG index.")
        except structured.NerNotAvailable as error:
            raise HTTPException(status_code=503, detail=str(error))

    @router.post("/tailoring/{posting_id:path}")
    def rag_tailoring(
        posting_id: str,
        request: TailorRequest | None = None,
        user=Depends(auth_dependency),
        db=Depends(db_dependency),
    ):
        request = request or TailorRequest()
        if request.resume_id is None:
            resume_text = load_resume_text(user, db)
        else:
            resume_text = load_resume_text(user, db, request.resume_id)
        if request.answers is not None:
            answers = [{"requirement": item.requirement, "answer": item.answer} for item in request.answers]
        elif load_saved_answers is not None:
            answers = load_saved_answers(user, db, posting_id)
        else:
            answers = []
        try:
            return tailoring.tailor(resume_text, posting_id, answers)
        except knowledge_base.IndexNotBuilt as error:
            raise HTTPException(status_code=503, detail=str(error))
        except KeyError:
            raise HTTPException(status_code=404, detail="Posting not found in the RAG index.")
        except llm.LLMNotConfigured as error:
            raise HTTPException(status_code=503, detail=str(error))
        except analysis.AnalysisError as error:
            raise HTTPException(status_code=502, detail=f"The model's answer could not be used. {error}")
        except Exception as error:
            raise HTTPException(status_code=502, detail=f"The language model request failed: {error}")

    @router.get("/matches")
    def rag_matches(
        limit: int = Query(10, ge=1, le=50),
        user=Depends(auth_dependency),
        db=Depends(db_dependency),
    ):
        resume_text = load_resume_text(user, db)
        queries = analysis.resume_queries(resume_text)
        try:
            ranked = knowledge_base.match_postings(queries, top_postings=limit)
        except knowledge_base.IndexNotBuilt as error:
            raise HTTPException(status_code=503, detail=str(error))
        return {"total": len(ranked), "matches": ranked}

    return router
