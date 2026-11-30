"""
Component 1, the Knowledge Engine: the fine-tuned RoBERTa reads a posting and returns the project's
structured record, exactly these eight fields:

    {"required_skills": [], "preferred_skills": [], "experience_level": "", "tech_stack": [],
     "responsibilities": [], "education": "", "company": "", "location": ""}

The record is cached in data/structured_postings.jsonl (one line per posting, tagged with the model that made it)
and the structured fields, not the raw posting text, are what the second vector store embeds
(`knowledge_base.build_structured_index`).

If the model folder, PyTorch or transformers is missing, `NerNotAvailable` is raised and the caller falls back to
the older pipeline in which GPT reads the whole posting.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from . import config, knowledge_base

FIELDS = (
    "required_skills", "preferred_skills", "experience_level", "tech_stack",
    "responsibilities", "education", "company", "location",
)
MAX_SKILL_WORDS = 12
MAX_RESPONSIBILITIES = 12


class NerNotAvailable(Exception):
    """The fine-tuned extractor cannot be loaded (model folder, torch or transformers missing)."""


_ner = None
_lock = threading.Lock()
_raw_texts: dict[str, str] | None = None
_cache: dict[str, dict] | None = None


def model_tag() -> str:
    """Names the extractor that made a cached record, so a new model never reuses old records."""
    return Path(config.NER_MODEL_PATH).name


def get_ner():
    """Load the fine-tuned model once (about 500 MB, a few seconds)."""
    global _ner
    if _ner is None:
        folder = Path(config.NER_MODEL_PATH)
        if not (folder / "model.safetensors").exists() and not (folder / "pytorch_model.bin").exists():
            raise NerNotAvailable(
                f"The fine-tuned extractor was not found at {folder}. Unzip internalign-roberta-base-run4.zip "
                "into models/roberta-run4 (see SETUP.md), or set RAG_NER_MODEL."
            )
        try:
            from .ner import NerModel

            _ner = NerModel(str(folder))
        except ImportError as error:
            raise NerNotAvailable(f"The extractor needs torch and transformers: {error}") from error
        except Exception as error:  # a damaged or incompatible model folder
            raise NerNotAvailable(f"The extractor could not be loaded: {error}") from error
    return _ner


def reset() -> None:
    """Forget the loaded model and caches (tests)."""
    global _ner, _raw_texts, _cache
    _ner = None
    _raw_texts = None
    _cache = None


def raw_text(posting_id: str) -> str:
    """The posting text exactly as collected (the extractor was trained on this, not on index chunks)."""
    global _raw_texts
    if _raw_texts is None:
        texts = {}
        source = Path(config.POSTINGS_PATH)
        if source.exists():
            for posting in knowledge_base.read_postings(source):
                texts[posting.get("id", "")] = posting.get("text", "") or ""
        _raw_texts = texts
    return _raw_texts.get(posting_id) or knowledge_base.posting_text(posting_id)


def _clean(text: str) -> str:
    return " ".join(str(text).split())


def _unique(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            result.append(item)
    return result


def record_from_entities(entities: list[dict]) -> dict:
    """Turn the model's entities into the eight-field record (reading order, no duplicates)."""
    by_label: dict[str, list[dict]] = {}
    for entity in entities:
        by_label.setdefault(entity["label"], []).append(entity)

    def texts(label: str, max_words: int | None = None) -> list[str]:
        found = []
        for entity in by_label.get(label, []):
            text = _clean(entity["text"])
            if text and (max_words is None or len(text.split()) <= max_words):
                found.append(text)
        return _unique(found)

    def best(label: str) -> str:
        spans = by_label.get(label, [])
        if not spans:
            return ""
        return _clean(max(spans, key=_score)["text"])

    return {
        "required_skills": texts("REQUIRED_SKILL", MAX_SKILL_WORDS),
        "preferred_skills": texts("PREFERRED_SKILL", MAX_SKILL_WORDS),
        "experience_level": "; ".join(texts("EXPERIENCE_LEVEL")),
        "tech_stack": texts("TECH_STACK", MAX_SKILL_WORDS),
        "responsibilities": texts("RESPONSIBILITY")[:MAX_RESPONSIBILITIES],
        "education": "; ".join(texts("EDUCATION")),
        "company": best("COMPANY"),
        "location": best("LOCATION"),
    }


def _score(entity: dict) -> float:
    return entity["score"]


def extract_structured(text: str, ner=None) -> dict:
    """Run the fine-tuned model on one posting text and return the structured record."""
    model = ner if ner is not None else get_ner()
    entities = model.extract(text, min_score=config.NER_MIN_SCORE)
    return record_from_entities(entities)


def _load_cache() -> dict[str, dict]:
    global _cache
    if _cache is None:
        _cache = {}
        path = Path(config.STRUCTURED_PATH)
        if path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("model") == model_tag():
                        _cache[row["posting_id"]] = row["structured"]
    return _cache


def structured_for(posting_id: str, ner=None) -> dict:
    """The cached structured record of a posting, extracting (and caching) it the first time."""
    with _lock:
        cache = _load_cache()
        if posting_id in cache:
            return cache[posting_id]
    text = raw_text(posting_id)
    if not text.strip():
        raise KeyError(posting_id)
    record = extract_structured(text, ner=ner)
    with _lock:
        _load_cache()[posting_id] = record
        path = Path(config.STRUCTURED_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"posting_id": posting_id, "model": model_tag(), "structured": record}) + "\n")
    return record


def extract_all(postings: list[dict], ner=None, progress=None) -> int:
    """Extract and cache every posting (used by `cli.py extract`). Returns how many were newly extracted."""
    done = 0
    for number, posting in enumerate(postings, start=1):
        posting_id = posting.get("id", "")
        if not posting_id or not (posting.get("text") or "").strip():
            continue
        with _lock:
            known = posting_id in _load_cache()
        if not known:
            structured_for(posting_id, ner=ner)
            done += 1
        if progress:
            progress(number, len(postings))
    return done


def requirements_from(record: dict, limit: int) -> list[dict]:
    """The requirement list the gap analysis works on: required skills first, then preferred, no duplicates."""
    items = []
    seen = set()
    for key, importance in (("required_skills", "required"), ("preferred_skills", "preferred")):
        for name in record.get(key, []):
            if name.lower() not in seen:
                seen.add(name.lower())
                items.append({"requirement": name, "importance": importance})
    return items[:limit]


def structured_text(metadata: dict, record: dict) -> str:
    """What the structured vector store embeds for a posting: the fields, not the raw posting text."""
    lines = [f"{metadata.get('company', '') or record.get('company', '')} - {metadata.get('title', '')}"]
    location = metadata.get("location", "") or record.get("location", "")
    if location:
        lines.append(f"Location: {location}")
    for label, key in (("Required skills", "required_skills"), ("Preferred skills", "preferred_skills"),
                       ("Tech stack", "tech_stack")):
        if record.get(key):
            lines.append(f"{label}: " + ", ".join(record[key]))
    for label, key in (("Experience level", "experience_level"), ("Education", "education")):
        if record.get(key):
            lines.append(f"{label}: {record[key]}")
    if record.get("responsibilities"):
        lines.append("Responsibilities: " + " | ".join(record["responsibilities"]))
    return "\n".join(lines)


def build_structured_store(ner=None, progress=None) -> tuple[int, int]:
    """Extract every posting, then embed the structured fields. Returns (newly extracted, documents indexed)."""
    source = Path(config.POSTINGS_PATH)
    if not source.exists():
        raise FileNotFoundError(f"{source} not found. Run `python fetch_postings.py` first.")
    postings = knowledge_base.read_postings(source)
    extracted = extract_all(postings, ner=ner, progress=progress)
    entries = []
    for posting in postings:
        posting_id = posting.get("id", "")
        record = _load_cache().get(posting_id)
        if record is None:
            continue
        entries.append({
            "posting_id": posting_id, "company": posting.get("company", ""), "title": posting.get("title", ""),
            "location": posting.get("location", ""), "url": posting.get("url", ""),
            "text": structured_text(posting, record),
        })
    return extracted, knowledge_base.build_structured_index(entries)
