from __future__ import annotations

import json
from pathlib import Path

from . import config

_embeddings = None
_store = None
_store_path = None
_posting_info: dict = {}
_posting_chunks: dict = {}


class IndexNotBuilt(Exception):
    pass


# Read one JSON posting per line, skipping blank lines
def read_postings(path: Path | str) -> list[dict]:
    postings = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                postings.append(json.loads(line))
    return postings


# Swap the embedding model (used by tests)
def set_embeddings(embeddings) -> None:
    global _embeddings
    _embeddings = embeddings


# Loads the embedding model once
def get_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        _embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


# Forget the loaded index so the next call reads it from disk again
def reset() -> None:
    global _store, _store_path, _posting_info, _posting_chunks
    _store = None
    _store_path = None
    _posting_info = {}
    _posting_chunks = {}


# Checks whether the raw-text index exists
def index_exists() -> bool:
    return (Path(config.VECTOR_DB_PATH) / "index.faiss").exists()


# Map each posting id to its metadata, so lookups do not need a search
def _remember_postings(store) -> None:
    global _posting_info, _posting_chunks
    _posting_info = {}
    _posting_chunks = {}
    for docstore_id in store.index_to_docstore_id.values():
        document = store.docstore.search(docstore_id)
        posting_id = document.metadata.get("posting_id", "")
        if not posting_id:
            continue
        if posting_id not in _posting_info:
            _posting_info[posting_id] = document.metadata
        chunks = _posting_chunks.setdefault(posting_id, [])
        chunks.append((document.metadata.get("chunk_index", 0), document.page_content))


# Returns the settings that make FAISS use cosine similarity
def _faiss_options() -> dict:
    from langchain_community.vectorstores.utils import DistanceStrategy

    return {"distance_strategy": DistanceStrategy.MAX_INNER_PRODUCT}


# Returns the number of chunks in the index
def chunk_count() -> int:
    if not index_exists():
        return 0
    return _load_store().index.ntotal


# Split every posting into overlapping chunks, each prefixed with company and title
def build_documents(postings: list[dict]) -> list:
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    documents = []
    for posting in postings:
        text = posting.get("text", "") or ""
        if not text.strip():
            continue
        header = f"{posting.get('company', '')} - {posting.get('title', '')}"
        pieces = splitter.split_text(text)
        for index, piece in enumerate(pieces):
            documents.append(
                Document(
                    page_content=f"{header}\n{piece}",
                    metadata={
                        "posting_id": posting.get("id", ""),
                        "company": posting.get("company", ""),
                        "title": posting.get("title", ""),
                        "location": posting.get("location", ""),
                        "url": posting.get("url", ""),
                        "chunk_index": index,
                    },
                )
            )
    return documents


# Embed all postings and save the FAISS index
def build_index(postings_path: Path | str | None = None) -> int:
    global _store, _store_path
    from langchain_community.vectorstores import FAISS

    source = Path(postings_path if postings_path is not None else config.POSTINGS_PATH)
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found. Run `python fetch_postings.py` first to collect postings."
        )
    documents = build_documents(read_postings(source))
    if not documents:
        raise ValueError(f"No postings with text were found in {source}.")

    store = FAISS.from_documents(documents, get_embeddings(), **_faiss_options())
    Path(config.VECTOR_DB_PATH).mkdir(parents=True, exist_ok=True)
    store.save_local(str(config.VECTOR_DB_PATH))

    _store = store
    _store_path = str(config.VECTOR_DB_PATH)
    _remember_postings(store)
    return len(documents)


# Load the saved index once per process (and again if the path changes)
def _load_store():
    global _store, _store_path
    from langchain_community.vectorstores import FAISS

    if not index_exists():
        raise IndexNotBuilt(
            "The posting index has not been built yet. Run: python ai-workflow/cli.py index"
        )
    target = str(config.VECTOR_DB_PATH)
    if _store is None or _store_path != target:
        _store = FAISS.load_local(
            target,
            get_embeddings(),
            allow_dangerous_deserialization=True,
            **_faiss_options(),
        )
        _store_path = target
        _remember_postings(_store)
    return _store


# Top-k chunks for `query`, optionally limited to one posting
def search(query: str, k: int | None = None, posting_id: str | None = None) -> list[dict]:
    store = _load_store()
    wanted = k or config.TOP_K
    if posting_id:
        hits = store.similarity_search_with_score(
            query, k=wanted, filter={"posting_id": posting_id}, fetch_k=store.index.ntotal
        )
    else:
        hits = store.similarity_search_with_score(query, k=wanted)
    results = []
    for document, score in hits:
        results.append(
            {
                "text": document.page_content,
                "score": float(score),
                "posting_id": document.metadata.get("posting_id", ""),
                "company": document.metadata.get("company", ""),
                "title": document.metadata.get("title", ""),
                "location": document.metadata.get("location", ""),
                "url": document.metadata.get("url", ""),
                "chunk_index": document.metadata.get("chunk_index", 0),
            }
        )
    return results


# Company, title, location and URL of a posting, or None if it is not indexed
def posting_metadata(posting_id: str) -> dict | None:
    _load_store()
    return _posting_info.get(posting_id)


# All indexed text of a posting, in reading order (chunk overlaps may repeat a few words)
def posting_text(posting_id: str) -> str:
    _load_store()
    chunks = sorted(_posting_chunks.get(posting_id, []), key=_by_chunk_index)
    texts = []
    for _, text in chunks:
        texts.append(text)
    return "\n".join(texts)


_structured_store = None
_structured_path = None


# Checks whether the structured index exists
def structured_index_exists() -> bool:
    return (Path(config.STRUCTURED_DB_PATH) / "index.faiss").exists()


# Embed one document per posting
def build_structured_index(entries: list[dict]) -> int:
    global _structured_store, _structured_path
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document

    documents = []
    for entry in entries:
        documents.append(
            Document(
                page_content=entry["text"],
                metadata={
                    "posting_id": entry["posting_id"], "company": entry.get("company", ""),
                    "title": entry.get("title", ""), "location": entry.get("location", ""),
                    "url": entry.get("url", ""), "chunk_index": 0,
                },
            )
        )
    if not documents:
        raise ValueError("No structured records to index.")
    store = FAISS.from_documents(documents, get_embeddings(), **_faiss_options())
    Path(config.STRUCTURED_DB_PATH).mkdir(parents=True, exist_ok=True)
    store.save_local(str(config.STRUCTURED_DB_PATH))
    _structured_store = store
    _structured_path = str(config.STRUCTURED_DB_PATH)
    return len(documents)


# Loads the structured vector store once
def _load_structured_store():
    global _structured_store, _structured_path
    from langchain_community.vectorstores import FAISS

    target = str(config.STRUCTURED_DB_PATH)
    if _structured_store is None or _structured_path != target:
        _structured_store = FAISS.load_local(
            target, get_embeddings(), allow_dangerous_deserialization=True, **_faiss_options()
        )
        _structured_path = target
    return _structured_store


# Top-k postings for `query`, searched over the structured fields (same result shape as `search`)
def search_structured(query: str, k: int = 20) -> list[dict]:
    store = _load_structured_store()
    results = []
    for document, score in store.similarity_search_with_score(query, k=k):
        meta = document.metadata
        results.append(
            {
                "text": document.page_content, "score": float(score), "posting_id": meta.get("posting_id", ""),
                "company": meta.get("company", ""), "title": meta.get("title", ""),
                "location": meta.get("location", ""), "url": meta.get("url", ""), "chunk_index": 0,
            }
        )
    return results


# Sort key: chunk position
def _by_chunk_index(item: tuple) -> int:
    return item[0]


# Rank postings against a resume
def match_postings(queries: list[str], top_postings: int = 10, chunks_per_query: int = 20,
                   structured: bool | None = None) -> list[dict]:
    if not queries:
        return []
    if structured is None:
        structured = structured_index_exists()
    find = search_structured if structured else search
    best_per_query: dict[str, list[float]] = {}
    info: dict[str, dict] = {}
    for query_number, query in enumerate(queries):
        for hit in find(query, k=chunks_per_query):
            posting_id = hit["posting_id"]
            scores = best_per_query.setdefault(posting_id, [0.0] * len(queries))
            if hit["score"] > scores[query_number]:
                scores[query_number] = hit["score"]
            info[posting_id] = hit

    ranked = []
    for posting_id, scores in best_per_query.items():
        hit = info[posting_id]
        ranked.append(
            {
                "posting_id": posting_id,
                "company": hit["company"],
                "title": hit["title"],
                "location": hit["location"],
                "url": hit["url"],
                "score": sum(scores) / len(queries),
            }
        )
    ranked.sort(key=_by_score, reverse=True)
    return ranked[:top_postings]


# Sort key: match score
def _by_score(item: dict) -> float:
    return item["score"]
