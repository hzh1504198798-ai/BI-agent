"""Workspace lifecycle: upload -> typed SQLite -> profile -> vector index.

This is the S0 entry point used by tests and by the Streamlit app. SQLite holds
the source of truth (tables, profiles, document passages); Chroma holds a derived
index that can always be rebuilt from the database.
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
from bi_agent.rag.vector_store import RagUnavailable, release_clients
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

    @property
    def name(self) -> str:
        """User-facing name. Falls back to the id for older workspaces."""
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
        # A half-written or removed database must not break the whole listing.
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
    )


def list_workspaces(workspace_dir: Path) -> list[WorkspaceSummary]:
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
    return summaries


def _clean_name(value: str | None) -> str:
    return " ".join(str(value or "").split())[:60]


def _default_name(sources, workspace_id: str) -> str:
    if not sources:
        return workspace_id
    stem = Path(sources[0].name.split(" / ")[0]).stem
    return _clean_name(stem) or workspace_id


def rename_workspace(workspace_dir: Path, workspace_id: str, display_name: str) -> bool:
    """Rename what the user sees. The directory and ids stay untouched."""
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
    """Build a workspace from uploaded bytes. Rebuilds are atomic.

    ``workspace_id`` stays path-safe; ``display_name`` is what the user sees and
    may rename later, so it can be Chinese or contain spaces.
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
        except Exception as exc:  # never lose a usable database over an index
            notices.append(f"向量索引建立失败，已保留关键词检索：{exc}")
            index_status = "failed"

    row_total = sum(profile.row_count for profile in result.tables)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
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
    """Recreate the vector index from the workspace database."""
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
    """Windows keeps mmapped index files briefly; retry after releasing clients."""
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            release_clients()
            time.sleep(0.15 * (attempt + 1))


def delete_workspace(workspace_dir: Path, workspace_id: str) -> bool:
    root = workspace_root(workspace_dir, workspace_id)
    if not root.is_dir():
        return False
    release_clients()
    _remove_tree(root)
    return True
