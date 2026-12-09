"""Chroma-backed dual-collection index, isolated per workspace.

Two collections per workspace: ``schema`` (profiled metadata) and ``doc``
(business documents). Vectors are always supplied explicitly, so Chroma never
downloads its default ONNX model - the provider choice stays in our hands.
"""

import gc
from pathlib import Path

from bi_agent.ingestion.profiler import schema_text
from bi_agent.paths import workspace_chroma
from bi_agent.rag.embedding import EmbeddingProvider, normalise
from bi_agent.state import DocPassage, TableProfile

SCHEMA_COLLECTION = "schema"
DOC_COLLECTION = "doc"


class RagUnavailable(RuntimeError):
    """Chroma or its storage could not be used."""


def chroma_dir(workspace_dir: Path, workspace_id: str) -> Path:
    return workspace_chroma(workspace_dir, workspace_id)


def _client(path: Path):
    try:
        import chromadb

        Path(path).mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(path))
    except Exception as exc:  # chromadb raises several unrelated types
        raise RagUnavailable(f"向量库不可用：{exc}") from exc


def _rebuild(client, name: str):
    try:
        client.delete_collection(name)
    except Exception:
        pass
    try:
        return client.get_or_create_collection(name=name)
    except Exception as exc:
        raise RagUnavailable(f"无法创建集合 {name}：{exc}") from exc


def _add(collection, ids, documents, vectors, metadatas) -> int:
    if not ids:
        return 0
    batch = 64
    for start in range(0, len(ids), batch):
        collection.add(
            ids=ids[start:start + batch],
            documents=documents[start:start + batch],
            embeddings=[normalise(vector) for vector in vectors[start:start + batch]],
            metadatas=metadatas[start:start + batch],
        )
    return len(ids)


def index_workspace(
    workspace_dir: Path,
    workspace_id: str,
    profiles: list[TableProfile],
    passages: list[DocPassage],
    embedder: EmbeddingProvider,
) -> dict:
    """Rebuild both collections for one workspace. Idempotent."""
    client = _client(chroma_dir(workspace_dir, workspace_id))
    schema_collection = _rebuild(client, SCHEMA_COLLECTION)
    doc_collection = _rebuild(client, DOC_COLLECTION)

    schema_ids: list[str] = []
    schema_docs: list[str] = []
    schema_meta: list[dict] = []
    for profile in profiles:
        schema_ids.append(profile.table_name)
        schema_docs.append(schema_text(profile))
        schema_meta.append(
            {
                "table_name": profile.table_name,
                "source": profile.source,
                "row_count": int(profile.row_count),
            }
        )
    schema_vectors = embedder.embed(schema_docs) if schema_docs else []
    if len(schema_vectors) != len(schema_docs):
        raise RagUnavailable("向量数量与表结构数量不一致。")
    _add(schema_collection, schema_ids, schema_docs, schema_vectors, schema_meta)

    doc_ids = [item.doc_id for item in passages]
    doc_texts = [item.text for item in passages]
    doc_meta = [{"doc_id": item.doc_id, "source": item.source, "location": item.location} for item in passages]
    doc_vectors = embedder.embed(doc_texts) if doc_texts else []
    if len(doc_vectors) != len(doc_texts):
        raise RagUnavailable("向量数量与文档片段数量不一致。")
    _add(doc_collection, doc_ids, doc_texts, doc_vectors, doc_meta)

    return {
        "backend": embedder.name,
        "dimensions": embedder.dimensions,
        "schema_chunks": len(schema_ids),
        "doc_chunks": len(doc_ids),
    }


def index_counts(workspace_dir: Path, workspace_id: str) -> dict:
    client = _client(chroma_dir(workspace_dir, workspace_id))
    counts = {}
    for name in (SCHEMA_COLLECTION, DOC_COLLECTION):
        try:
            counts[name] = client.get_collection(name).count()
        except Exception:
            counts[name] = 0
    return counts


def release_clients() -> None:
    """Drop cached Chroma clients so their files can be deleted on Windows.

    Chroma keeps memory-mapped segment files open; clearing the shared cache and
    forcing a collection cycle is what actually releases the Windows file locks.
    """
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    gc.collect()


def drop_index(workspace_dir: Path, workspace_id: str) -> None:
    client = _client(chroma_dir(workspace_dir, workspace_id))
    for name in (SCHEMA_COLLECTION, DOC_COLLECTION):
        try:
            client.delete_collection(name)
        except Exception:
            pass
    release_clients()


def query(
    workspace_dir: Path,
    workspace_id: str,
    embedder: EmbeddingProvider,
    text: str,
    *,
    top_k_schema: int = 5,
    top_k_doc: int = 4,
) -> dict:
    """Cosine-style retrieval from both collections."""
    client = _client(chroma_dir(workspace_dir, workspace_id))
    vector = normalise(embedder.embed([text])[0])
    output = {"schema": [], "doc": []}
    for name, key, top_k in ((SCHEMA_COLLECTION, "schema", top_k_schema), (DOC_COLLECTION, "doc", top_k_doc)):
        try:
            collection = client.get_collection(name)
        except Exception as exc:
            raise RagUnavailable(f"集合 {name} 不存在，请先建立索引。") from exc
        total = collection.count()
        if not total:
            continue
        result = collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, total),
            include=["metadatas", "documents", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        for index, item_id in enumerate(ids):
            distance = float(distances[index]) if index < len(distances) else 0.0
            output[key].append(
                {
                    "id": item_id,
                    "score": max(0.0, 1.0 - distance / 2.0),
                    "metadata": metadatas[index] if index < len(metadatas) else {},
                    "document": documents[index] if index < len(documents) else "",
                }
            )
    return output
