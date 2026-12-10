"""语义检索，并带关键词兜底。

向量检索失败或未建索引时，退化为关键词重叠打分，
保证「答不上来」不是因为检索层挂了。
"""

import math
import re
from collections import Counter
from pathlib import Path

from bi_agent.ingestion.doc_loader import read_documents
from bi_agent.ingestion.profiler import read_profiles, schema_text
from bi_agent.paths import workspace_db
from bi_agent.rag.embedding import EmbedderStatus, EmbeddingProvider
from bi_agent.rag.vector_store import RagUnavailable
from bi_agent.rag.vector_store import query as vector_query
from bi_agent.state import DocPassage, RagContext, RagDocHit, RagTableHit, TableProfile

QUESTION_FILLERS = re.compile(
    r"请问|帮我|一下|告诉我|是什么|是多少|需要什么|要什么|多少|哪些|如何|怎么|可以|根据|说明|看看|查一下"
)
ASCII_RUN = re.compile(r"[a-z0-9_]+")
CJK_RUN = re.compile(r"[\u3400-\u9fff]+")


def terms_of(text: str) -> set[str]:
    lowered = QUESTION_FILLERS.sub(" ", text).casefold()
    terms: set[str] = set(ASCII_RUN.findall(lowered))
    for run in CJK_RUN.findall(lowered):
        for size in (2, 3):
            if len(run) < size:
                continue
            for offset in range(len(run) - size + 1):
                terms.add(run[offset:offset + size])
    return terms


def _keyword_scores(query_terms: set[str], items: list[tuple[str, str]]) -> list[tuple[str, float]]:
    """按文档长度归一化的词重叠打分，避免长表仅因为字多就胜出。

    参数：
        query_terms: 查询词集合。
        items: 待打分的文本。
    返回：
        分数列表。
    """
    if not query_terms:
        return []
    scored: list[tuple[str, float]] = []
    for key, text in items:
        found = query_terms & terms_of(text)
        if not found:
            continue
        weight = sum(1.0 + (0.5 if len(term) > 2 else 0.0) for term in found)
        length = max(1, len(terms_of(text)))
        scored.append((key, weight / math.sqrt(length)))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored


def _keyword_context(
    query: str,
    profiles: list[TableProfile],
    passages: list[DocPassage],
    *,
    top_k_schema: int,
    top_k_doc: int,
    note: str,
    embedder_name: str,
) -> RagContext:
    by_table = {profile.table_name: profile for profile in profiles}
    query_terms = terms_of(query)
    schema_scored = _keyword_scores(query_terms, [(p.table_name, schema_text(p)) for p in profiles])
    doc_scored = _keyword_scores(query_terms, [(p.doc_id, p.text + " " + p.source) for p in passages])
    by_doc = {passage.doc_id: passage for passage in passages}
    return RagContext(
        tables=tuple(
            RagTableHit(table_name=table, source=by_table[table].source, score=round(score, 4), profile=by_table[table])
            for table, score in schema_scored[:top_k_schema]
        ),
        docs=tuple(
            RagDocHit(
                doc_id=doc,
                source=by_doc[doc].source,
                location=by_doc[doc].location,
                text=by_doc[doc].text,
                score=round(score, 4),
            )
            for doc, score in doc_scored[:top_k_doc]
        ),
        embedder=embedder_name,
        degraded=True,
        note=note,
    )


def retrieve_rag_context(
    workspace_dir: Path,
    workspace_id: str,
    query: str,
    *,
    embedder: EmbeddingProvider | None = None,
    status: EmbedderStatus | None = None,
    top_k_schema: int = 5,
    top_k_doc: int = 4,
    allow_vector: bool = True,
) -> RagContext:
    """返回与查询相关的表结构与文档片段。

    参数：
        workspace_dir: 工作区根目录。
        workspace_id: 工作区编号。
        query: 用户问题。
        embedder / status: 向量化后端及其状态。
        top_k_doc / top_k_schema: 各自取回的数量。
    返回：
        RagContext。
    """
    db_path = workspace_db(workspace_dir, workspace_id)
    if not db_path.is_file():
        raise FileNotFoundError(f"工作区不存在：{workspace_id}")
    profiles = read_profiles(db_path)
    passages = read_documents(db_path)

    if not profiles and not passages:
        return RagContext(embedder=embedder.name if embedder else "local", note="工作区为空。")

    if embedder is None or not allow_vector:
        return _keyword_context(
            query,
            profiles,
            passages,
            top_k_schema=top_k_schema,
            top_k_doc=top_k_doc,
            note="未使用向量检索，已按关键词召回。",
            embedder_name=embedder.name if embedder else "local",
        )

    try:
        raw = vector_query(
            workspace_dir,
            workspace_id,
            embedder,
            query,
            top_k_schema=top_k_schema,
            top_k_doc=top_k_doc,
        )
        if not raw["schema"] and not raw["doc"]:
            raise RagUnavailable("索引为空")
    except Exception as exc:
        note = status.message if status and status.message else f"向量检索不可用（{exc}），已按关键词召回。"
        return _keyword_context(
            query,
            profiles,
            passages,
            top_k_schema=top_k_schema,
            top_k_doc=top_k_doc,
            note=note,
            embedder_name=embedder.name,
        )

    by_table = {profile.table_name: profile for profile in profiles}
    by_doc = {passage.doc_id: passage for passage in passages}
    tables = []
    for hit in raw["schema"]:
        name = str(hit["metadata"].get("table_name") or hit["id"])
        profile = by_table.get(name)
        if profile is None:
            continue
        tables.append(
            RagTableHit(table_name=name, source=profile.source, score=round(float(hit["score"]), 4), profile=profile)
        )
    docs = []
    for hit in raw["doc"]:
        doc_id = str(hit["metadata"].get("doc_id") or hit["id"])
        passage = by_doc.get(doc_id)
        if passage is None:
            continue
        docs.append(
            RagDocHit(
                doc_id=doc_id,
                source=passage.source,
                location=passage.location,
                text=passage.text,
                score=round(float(hit["score"]), 4),
            )
        )
    return RagContext(
        tables=tuple(tables),
        docs=tuple(docs),
        embedder=embedder.name,
        degraded=bool(status and status.degraded),
        note=status.message if status and status.degraded else None,
    )


def document_terms(text: str) -> Counter:
    """对外暴露的词项提取，供测试与界面兜底说明使用。

    参数：
        text: 文本。
    返回：
        词项集合。
    """
    return Counter(terms_of(text))
