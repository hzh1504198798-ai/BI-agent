"""基于 Chroma 的双集合索引，按工作区隔离。

表结构索引与文档索引分开存放，检索时可以分别控制取回数量。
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
    """Chroma 或其存储不可用。"""


def chroma_dir(workspace_dir: Path, workspace_id: str) -> Path:
    return workspace_chroma(workspace_dir, workspace_id)


def _client(path: Path):
    try:
        import chromadb

        Path(path).mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(path))
    except Exception as exc:  # chromadb 会抛出好几种互不相关的异常类型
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
    """为一个工作区重建两个集合；重复执行结果一致。

    参数：
        workspace_dir: 工作区根目录。
        workspace_id: 工作区编号。
        profiles: 表结构剖析。
        passages: 文档段落。
        embedder: 向量化后端。
    返回：
        各集合的切片数量。
    """
    with _client(chroma_dir(workspace_dir, workspace_id)) as client:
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
    with _client(chroma_dir(workspace_dir, workspace_id)) as client:
        counts = {}
        for name in (SCHEMA_COLLECTION, DOC_COLLECTION):
            try:
                counts[name] = client.get_collection(name).count()
            except Exception:
                counts[name] = 0
        return counts


def release_clients() -> None:
    """回收旧引用。索引和查询会在各自的上下文结束时关闭客户端。"""
    gc.collect()


def drop_index(workspace_dir: Path, workspace_id: str) -> None:
    with _client(chroma_dir(workspace_dir, workspace_id)) as client:
        for name in (SCHEMA_COLLECTION, DOC_COLLECTION):
            try:
                client.delete_collection(name)
            except Exception:
                pass


def query(
    workspace_dir: Path,
    workspace_id: str,
    embedder: EmbeddingProvider,
    text: str,
    *,
    top_k_schema: int = 5,
    top_k_doc: int = 4,
) -> dict:
    """从两个集合里做相似度检索。

    参数：
        workspace_dir: 工作区根目录。
        workspace_id: 工作区编号。
        embedder: 向量化后端。
        text: 查询文本。
    返回：
        检索结果字典。
    """
    with _client(chroma_dir(workspace_dir, workspace_id)) as client:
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
