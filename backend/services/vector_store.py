from __future__ import annotations

import logging
from pathlib import Path
import random
import threading
from typing import TYPE_CHECKING, Any

from backend.core.config import settings
from backend.services.document_service import chunk_text, extract_text

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_embedding_model: SentenceTransformer | None = None
_chroma_client: Any = None
_model_lock = threading.Lock()
_chroma_lock = threading.Lock()


def get_embedding_model() -> SentenceTransformer:
    """Load the sentence-transformer embedding model once and reuse it safely."""
    global _embedding_model
    if _embedding_model is None:
        with _model_lock:
            if _embedding_model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model '%s'", settings.EMBEDDING_MODEL)
                _embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _embedding_model


def get_chroma_client() -> Any:
    """Return a lazily initialized persistent ChromaDB client."""
    global _chroma_client
    if _chroma_client is None:
        with _chroma_lock:
            if _chroma_client is None:
                import chromadb
                from chromadb.config import Settings as ChromaSettings

                settings.CHROMA_PATH.mkdir(parents=True, exist_ok=True)
                _chroma_client = chromadb.PersistentClient(
                    path=str(settings.CHROMA_PATH),
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
    return _chroma_client


def reset_chroma_client() -> None:
    """Reset the cached ChromaDB client (useful in tests)."""
    global _chroma_client
    with _chroma_lock:
        _chroma_client = None


def _collection_name(interview_id: int) -> str:
    return f"interview_{interview_id}"


def process_document(interview_id: int, file_path: str | Path, doc_type: str) -> int:
    """
    Extract, chunk, embed, and upsert a document into the interview's vector collection.
    Replaces prior chunks of the same `doc_type` cleanly on re-upload.
    """
    text = extract_text(file_path)
    if not text.strip():
        return 0

    chunks = chunk_text(text)
    if not chunks:
        return 0

    model = get_embedding_model()
    embeddings = model.encode(chunks).tolist()

    client = get_chroma_client()
    collection = client.get_or_create_collection(name=_collection_name(interview_id))

    try:
        collection.delete(where={"doc_type": doc_type})
    except Exception:
        logger.debug("No prior chunks deleted for interview=%s doc_type=%s", interview_id, doc_type)

    ids = [f"{doc_type}_{i}" for i in range(len(chunks))]
    metadatas = [{"doc_type": doc_type, "chunk_index": i} for i in range(len(chunks))]
    collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)

    logger.info(
        "Indexed %d chunks for interview_id=%s doc_type=%s",
        len(chunks),
        interview_id,
        doc_type,
    )
    return len(chunks)


def query_knowledge_base(
    interview_id: int,
    query_text: str,
    n_results: int = 5,
    *,
    diverse: bool = False,
) -> list[str]:
    """
    Retrieve relevant chunks from an interview's knowledge base.
    When `diverse=True`, pulls a broader candidate pool and samples `n_results`
    so repeated interviews or follow-up turns explore varied parts of the JD/syllabus.
    """
    client = get_chroma_client()
    try:
        collection = client.get_collection(name=_collection_name(interview_id))
        total_docs = collection.count()
    except Exception:
        return []

    if total_docs == 0:
        return []

    fetch_k = min(total_docs, max(n_results * 3, 12) if diverse else n_results)
    model = get_embedding_model()
    query_embedding = model.encode([query_text]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=fetch_k)
    documents = results.get("documents") or [[]]
    pool = documents[0] if documents else []
    if not diverse or len(pool) <= n_results:
        return pool[:n_results]

    # Always keep the top chunk for relevance and sample the rest for variety across interviews.
    rest = random.sample(pool[1:], k=min(n_results - 1, len(pool) - 1))
    return [pool[0], *rest]
