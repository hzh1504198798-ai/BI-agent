"""Retrieval-Augmented Generation layer: embeddings, Chroma indexes, retrieval."""

from bi_agent.rag.embedding import (
    DashScopeEmbedder,
    EmbedderStatus,
    EmbeddingError,
    EmbeddingProvider,
    LocalHashingEmbedder,
    build_embedder,
    prepare_embedder,
    probe,
)
from bi_agent.rag.retriever import retrieve_rag_context, terms_of
from bi_agent.rag.vector_store import (
    DOC_COLLECTION,
    SCHEMA_COLLECTION,
    RagUnavailable,
    drop_index,
    index_counts,
    index_workspace,
)

__all__ = [
    "DOC_COLLECTION",
    "SCHEMA_COLLECTION",
    "DashScopeEmbedder",
    "EmbedderStatus",
    "EmbeddingError",
    "EmbeddingProvider",
    "LocalHashingEmbedder",
    "RagUnavailable",
    "build_embedder",
    "drop_index",
    "index_counts",
    "index_workspace",
    "prepare_embedder",
    "probe",
    "retrieve_rag_context",
    "terms_of",
]
