"""RAG settings, read from environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

# Where the collected postings (fetch_postings.py output) and the vector index live.
POSTINGS_PATH = Path(os.getenv("RAG_POSTINGS_PATH", PROJECT_ROOT / "data" / "raw_postings.jsonl"))
VECTOR_DB_PATH = Path(os.getenv("RAG_VECTOR_DB_PATH", PROJECT_ROOT / "data" / "faiss_index"))

# Embeddings run locally and are free
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("RAG_TOP_K", "5"))

# Generation model
LLM_PROVIDER = os.getenv("RAG_LLM_PROVIDER", "openai").lower()
HF_MODEL = os.getenv("RAG_HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
OLLAMA_MODEL = os.getenv("RAG_OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_BASE_URL = os.getenv("RAG_OLLAMA_BASE_URL", "http://localhost:11434")
OPENAI_MODEL = os.getenv("RAG_OPENAI_MODEL", "gpt-4o-mini")
MAX_NEW_TOKENS = int(os.getenv("RAG_MAX_NEW_TOKENS", "1800"))
TEMPERATURE = float(os.getenv("RAG_TEMPERATURE", "0.01"))

MAX_RESUME_CHARS = int(os.getenv("RAG_MAX_RESUME_CHARS", "6000"))

# ---- Structured pipeline: fine-tuned RoBERTa -> GPT-5 nano judge -> GPT-5 mini gap analysis
# "structured" = the pipeline above; "direct" = the older one-model pipeline (GPT reads the whole posting).
PIPELINE = os.getenv("RAG_PIPELINE", "structured").lower()
NER_MODEL_PATH = Path(os.getenv("RAG_NER_MODEL", PROJECT_ROOT / "models" / "roberta-run4"))
NER_MIN_SCORE = float(os.getenv("RAG_NER_MIN_SCORE", "0.5"))   # drop extracted spans the model is unsure about
JUDGE_MODEL = os.getenv("RAG_JUDGE_MODEL", "gpt-5-nano")       # checks the structured output
REASONING_MODEL = os.getenv("RAG_REASONING_MODEL", "gpt-5-mini")  # the RAG: gap analysis and tailoring
REASONING_EFFORT = os.getenv("RAG_REASONING_EFFORT", "low")     # RAG model: minimal | low | medium | high
JUDGE_EFFORT = os.getenv("RAG_JUDGE_EFFORT", "medium")         # judge: a small model needs more thinking to stay steady
STRUCTURED_PATH = Path(os.getenv("RAG_STRUCTURED_PATH", PROJECT_ROOT / "data" / "structured_postings.jsonl"))
STRUCTURED_DB_PATH = Path(os.getenv("RAG_STRUCTURED_DB_PATH", PROJECT_ROOT / "data" / "faiss_structured"))
