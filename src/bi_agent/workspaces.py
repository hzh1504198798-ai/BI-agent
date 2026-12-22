"""工作区生命周期：上传 → 建库 → 结构剖析 → 建向量索引。

SQLite 是唯一事实来源，向量库只是派生索引，随时可以重建。
"""

import hashlib
import json
import re
import shutil
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from bi_agent.ingestion.doc_loader import load_documents, read_documents, store_documents
from bi_agent.ingestion.profiler import read_profiles
from bi_agent.ingestion.sources import SourceError, normalise_sources
from bi_agent.ingestion.table_loader import IngestResult, ingest_tabular_files
from bi_agent.paths import is_valid_workspace_id, workspace_db, workspace_root
from bi_agent.rag.embedding import EmbedderStatus, prepare_embedder
from bi_agent.rag.vector_store import RagUnavailable
from bi_agent.rag.vector_store import index_workspace as build_index
from bi_agent.state import DocPassage, TableProfile

MAX_WORKSPACES = 20
SLUG = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class WorkspaceSummary:
    workspace_id: str
    db_path: Path
    table_count: int
    doc_count: int
    row_total: int
    sources: tuple[str, ...] = ()
    created_at: str = ""
    embedding_backend: str = ""
    embedding_dimensions: int = 0
    index_status: str = ""
    index_chunks: dict = field(default_factory=dict)
    display_name: str = ""
    ecommerce: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        """返回给用户看的名称；老工作区没有名称时退回内部编号。"""
        return self.display_name or self.workspace_id

    def describe(self) -> str:
        parts = [f"{self.table_count} 张表", f"{self.row_total:,} 行"]
        if self.doc_count:
            parts.append(f"{self.doc_count} 段文档")
        return "、".join(parts)


@dataclass(frozen=True)
class WorkspaceBuild:
    workspace: WorkspaceSummary
    tables: tuple[TableProfile, ...]
    passages: tuple[DocPassage, ...]
    notices: tuple[str, ...]
    embedder_status: EmbedderStatus


def _read_meta(db_path: Path) -> dict:
    try:
        with closing(sqlite3.connect(db_path)) as db:
            rows = db.execute("SELECT key, value FROM _bi_meta").fetchall()
    except sqlite3.DatabaseError:
        return {}
    meta = {}
    for key, value in rows:
        try:
            meta[key] = json.loads(value)
        except (TypeError, ValueError):
            meta[key] = value
    return meta


def _write_meta(db_path: Path, values: dict) -> None:
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS _bi_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        for key, value in values.items():
            db.execute(
                "INSERT OR REPLACE INTO _bi_meta VALUES (?, ?)",
                (key, json.dumps(value, ensure_ascii=False)),
            )
        db.commit()


def _new_id(sources, workspace_dir: Path) -> str:
    first = Path(sources[0].name.split(" / ")[0]).stem
    slug = SLUG.sub("-", first.casefold()).strip("-")[:16] or "workspace"
    digest = hashlib.blake2b(
        "|".join(f"{source.name}:{len(source.data)}" for source in sources).encode("utf-8"),
        digest_size=4,
    ).hexdigest()
    candidate = f"{slug}-{digest}"
    suffix = 2
    while (Path(workspace_dir) / candidate).exists():
        candidate = f"{slug}-{digest}-{suffix}"
        suffix += 1
    return candidate


def summarise_workspace(workspace_dir: Path, workspace_id: str) -> WorkspaceSummary | None:
    db_path = workspace_db(workspace_dir, workspace_id)
    if not db_path.is_file():
        return None
    try:
        meta = _read_meta(db_path)
        profiles = read_profiles(db_path)
    except sqlite3.DatabaseError:
        # 写了一半或已被删除的数据库，不能因此让整个列表崩掉。
        return None
    return WorkspaceSummary(
        workspace_id=workspace_id,
        db_path=db_path,
        table_count=int(meta.get("table_count", len(profiles))),
        doc_count=int(meta.get("doc_count", 0)),
        row_total=int(meta.get("row_total", sum(profile.row_count for profile in profiles))),
        sources=tuple(meta.get("sources", ())),
        created_at=str(meta.get("created_at", "")),
        embedding_backend=str(meta.get("embedding_backend", "")),
        embedding_dimensions=int(meta.get("embedding_dimensions", 0) or 0),
        index_status=str(meta.get("index_status", "")),
        index_chunks=meta.get("index_chunks", {}) or {},
        display_name=str(meta.get("display_name", "") or ""),
        ecommerce=meta.get("ecommerce") or {},
    )


def save_ecommerce_mapping(workspace: WorkspaceSummary, mapping: dict) -> None:
    """只更新当前工作区的技能配置，保留业务表和指标记忆。"""
    if not workspace.db_path.is_file():
        raise FileNotFoundError("当前工作区已不存在。")
    _write_meta(workspace.db_path, {"ecommerce": mapping})


def list_workspaces(workspace_dir: Path) -> list[WorkspaceSummary]:
    """列出全部工作区，**最近创建的排在前面**。

    排序按 ``created_at`` 倒序（聊天产品里"最新的在最上面"的习惯），
    时间相同时用编号兜底，保证同一份目录得到同一份顺序。
    没有元数据的老工作区 ``created_at`` 为空字符串，会自然落到末尾。

    参数：
        workspace_dir: 工作区根目录。
    返回：
        WorkspaceSummary 列表；目录不存在时返回空列表。
    """
    root = Path(workspace_dir)
    if not root.is_dir():
        return []
    summaries = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not is_valid_workspace_id(entry.name):
            continue
        summary = summarise_workspace(root, entry.name)
        if summary is not None:
            summaries.append(summary)
    # 创建时间倒序；时间相同（同一秒内建了两个）时用编号倒序兜底，避免顺序忽左忽右
    summaries.sort(key=lambda item: (item.created_at, item.workspace_id), reverse=True)
    return summaries


def _clean_name(value: str | None) -> str:
    return " ".join(str(value or "").split())[:60]


def _default_name(sources, workspace_id: str) -> str:
    if not sources:
        return workspace_id
    stem = Path(sources[0].name.split(" / ")[0]).stem
    return _clean_name(stem) or workspace_id


def rename_workspace(workspace_dir: Path, workspace_id: str, display_name: str) -> bool:
    """只改用户看到的名称，目录与内部编号保持不变。

    参数：
        workspace_dir: 工作区根目录。
        workspace_id: 工作区编号。
        display_name: 新名称。
    返回：
        True 表示改名成功。
    """
    db_path = workspace_db(workspace_dir, workspace_id)
    if not db_path.is_file():
        return False
    name = _clean_name(display_name)
    if not name:
        return False
    _write_meta(db_path, {"display_name": name})
    return True


def _enforce_quota(workspace_dir: Path, workspace_id: str) -> None:
    existing = {summary.workspace_id for summary in list_workspaces(workspace_dir)}
    if workspace_id in existing:
        return
    if len(existing) >= MAX_WORKSPACES:
        raise SourceError(f"工作区数量已达 {MAX_WORKSPACES} 个上限，请先删除不再使用的数据集。")


def create_workspace(
    sources,
    config,
    *,
    workspace_id: str | None = None,
    display_name: str | None = None,
    index: bool = True,
) -> WorkspaceBuild:
    """用上传的字节建一个工作区；重建是原子的。

    workspace_id 保持路径安全，display_name 是给人看的名字，
    可以包含中文和空格。

    参数：
        sources: 上传文件列表。
        config: 全局配置。
        workspace_id: 指定编号；为空时自动生成。
        display_name: 用户填写的名称。
        index: 是否立即建立向量索引。
    返回：
        WorkspaceBuild，含工作区摘要、表、文档与提示信息。
    """
    workspace_dir = Path(config.workspace_dir)
    provided = normalise_sources(sources)
    if workspace_id is None:
        workspace_id = _new_id(provided, workspace_dir)
    elif not is_valid_workspace_id(workspace_id):
        raise SourceError("工作区编号只能包含字母、数字、下划线和连字符。")
    name = _clean_name(display_name) or _default_name(provided, workspace_id)
    _enforce_quota(workspace_dir, workspace_id)

    root = workspace_root(workspace_dir, workspace_id)
    root.mkdir(parents=True, exist_ok=True)
    staging = root / ".workspace-staging.db"
    staging.unlink(missing_ok=True)
    try:
        result: IngestResult = ingest_tabular_files(provided, staging, require_tables=False)
        notices = list(result.notices)
        passages = load_documents(provided, notices)
        if not result.tables and not passages:
            raise SourceError("没有可分析的内容：请上传表格（CSV/TSV/XLSX）或文档（TXT/MD）。")
        if passages:
            store_documents(staging, passages)
        target = workspace_db(workspace_dir, workspace_id)
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)

    embedder, status = prepare_embedder(config)
    index_status = "skipped"
    chunks: dict = {}
    if index:
        try:
            chunks = build_index(workspace_dir, workspace_id, list(result.tables), passages, embedder)
            index_status = "ok"
        except RagUnavailable as exc:
            notices.append(str(exc))
            index_status = "failed"
        except Exception as exc:  # 向量索引失败不能连累一个本来可用的数据库
            notices.append(f"向量索引建立失败，已保留关键词检索：{exc}")
            index_status = "failed"

    row_total = sum(profile.row_count for profile in result.tables)
    created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    _write_meta(
        workspace_db(workspace_dir, workspace_id),
        {
            "workspace_id": workspace_id,
            "display_name": name,
            "created_at": created_at,
            "sources": [source.name for source in provided],
            "table_count": len(result.tables),
            "row_total": row_total,
            "doc_count": len(passages),
            "embedding_backend": embedder.name,
            "embedding_dimensions": embedder.dimensions,
            "embedding_degraded": status.degraded,
            "index_status": index_status,
            "index_chunks": chunks,
        },
    )
    summary = WorkspaceSummary(
        workspace_id=workspace_id,
        db_path=workspace_db(workspace_dir, workspace_id),
        table_count=len(result.tables),
        doc_count=len(passages),
        row_total=row_total,
        sources=tuple(source.name for source in provided),
        created_at=created_at,
        embedding_backend=embedder.name,
        embedding_dimensions=embedder.dimensions,
        index_status=index_status,
        index_chunks=chunks,
        display_name=name,
    )
    return WorkspaceBuild(
        workspace=summary,
        tables=tuple(result.tables),
        passages=tuple(passages),
        notices=tuple(notices),
        embedder_status=status,
    )


def rebuild_index(config, workspace_id: str) -> dict:
    """根据工作区数据库重建向量索引。

    参数：
        config: 全局配置。
        workspace_id: 工作区编号。
    返回：
        含表与文档切片数量的字典。
    """
    workspace_dir = Path(config.workspace_dir)
    db_path = workspace_db(workspace_dir, workspace_id)
    if not db_path.is_file():
        raise FileNotFoundError(f"工作区不存在：{workspace_id}")
    profiles = read_profiles(db_path)
    passages = read_documents(db_path)
    embedder, status = prepare_embedder(config)
    try:
        chunks = build_index(workspace_dir, workspace_id, profiles, passages, embedder)
        index_status = "ok"
    except Exception as exc:
        chunks = {}
        index_status = "failed"
        _write_meta(db_path, {"index_status": index_status, "index_error": str(exc)})
        raise RagUnavailable(str(exc)) from exc
    _write_meta(
        db_path,
        {
            "embedding_backend": embedder.name,
            "embedding_dimensions": embedder.dimensions,
            "embedding_degraded": status.degraded,
            "index_status": index_status,
            "index_chunks": chunks,
        },
    )
    return {**chunks, "status": index_status, "degraded": status.degraded, "message": status.message}


def _remove_tree(path: Path, attempts: int = 4) -> None:
    """重试删除，等待操作系统释放临时文件句柄。

    参数：
        path: 待删除目录。
        attempts: 重试次数。
    返回：
        None。
    """
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.15 * (attempt + 1))


def delete_workspace(workspace_dir: Path, workspace_id: str) -> bool:
    workspace_dir = Path(workspace_dir).resolve()
    root = workspace_root(workspace_dir, workspace_id)
    if not root.is_dir():
        return False
    if root.resolve() != root:
        raise OSError("工作区目录指向其他位置，无法删除。")
    # 先清理可能被占用的派生索引。索引删除失败时，保留工作区数据库。
    index = root / "chroma"
    if index.is_dir():
        if index.resolve() != index:
            raise OSError("向量索引目录指向其他位置，无法删除。")
        _remove_tree(index)
    _remove_tree(root)
    return True
