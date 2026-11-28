from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint

from .database import Base


def _now():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    created_at = Column(DateTime, default=_now)


class Resume(Base):
    """
    One row per upload. The newest row for a user is their active resume.
    The original file is kept on disk (stored_path) and never modified, as the
    proposal requires; `text` is the extracted text used for analysis.
    """

    __tablename__ = "resumes"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    filename = Column(String, nullable=False)
    stored_path = Column(String, nullable=False)
    text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=_now)


class ClarificationAnswer(Base):
    """A user's confirmed answer to one requirement for one posting."""

    __tablename__ = "clarification_answers"
    __table_args__ = (
        UniqueConstraint("user_id", "posting_id", "requirement", name="uq_clarification_answer"),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    posting_id = Column(String, index=True, nullable=False)
    requirement = Column(String, nullable=False)
    answer = Column(Text, nullable=False)
    created_at = Column(DateTime, default=_now)
    updated_at = Column(DateTime, default=_now, onupdate=_now)


class TailoringEdit(Base):
    """A user's review decision for one fact-backed tailoring suggestion."""

    __tablename__ = "tailoring_edits"
    __table_args__ = (
        UniqueConstraint("user_id", "posting_id", "requirement", name="uq_tailoring_edit"),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    posting_id = Column(String, index=True, nullable=False)
    requirement = Column(String, nullable=False)
    text = Column(Text, nullable=False)
    accepted = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=_now)
    updated_at = Column(DateTime, default=_now, onupdate=_now)
