"""Business document loading: TXT/Markdown into citable passages."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from bi_agent.ingestion.profiler import quote_ident
from bi_agent.ingestion.sources import DOCUMENTS, Source, SourceError, decode_bytes, expand_sources, normalise_sources
from bi_agent.state import DocPassage

MAX_PASSAGES = 2500
MAX_CHARS = 850  # ~ one prompt-friendly chunk


def split_passages(text: str, *, max_chars: int = MAX_CHARS) -> Iterator[tuple[str, str]]:
    """Yield ``(location, chunk)`` grouped by source lines, capped by length."""
    buffer: list[str] = []
    length = 0
    start = end = 1
    for index, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        for offset in range(0, len(line), max_chars):
            part = line[offset:offset + max_chars]
            if buffer and length + len(part) > max_chars:
                location = f"第 {start} 行" if start == end else f"第 {start}–{end} 行"
                yield location, "\n".join(buffer)
                buffer, length = [], 0
            if not buffer:
                start = index
            buffer.append(part)
            end = index
            length += len(part) + 1
    if buffer:
        location = f"第 {start} 行" if start == end else f"第 {start}–{end} 行"
        yield location, "\n".join(buffer)


def load_documents(sources, notices: list[str] | None = None) -> list[DocPassage]:
    """Read every TXT/Markdown source, expanding archives the same way tables do."""
    notices = notices if notices is not None else []
    passages: list[DocPassage] = []
    expanded = list(expand_sources(normalise_sources(sources), notices))
    for source in expanded:
        if source.kind not in DOCUMENTS:
            continue
        try:
            text = decode_bytes(source.data)
        except SourceError as exc:
            notices.append(f"{source.name} 导入提示。{exc}")
            continue
        produced = 0
        for location, chunk in split_passages(text):
            if len(passages) >= MAX_PASSAGES:
                notices.append(f"文档可检索片段已达到 {MAX_PASSAGES} 条上限。")
                return passages
            passages.append(DocPassage(f"D{len(passages) + 1}", source.name, location, chunk))
            produced += 1
        if not produced:
            notices.append(f"{source.name} 未找到可检索的文字。")
    return passages


def store_documents(db_path: Path, passages: list[DocPassage]) -> int:
    """Replace the workspace's document table with ``passages``."""
    db_path = Path(db_path)
    with closing(sqlite3.connect(db_path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS _bi_docs ("
            "doc_id TEXT PRIMARY KEY, source TEXT NOT NULL, location TEXT NOT NULL, text TEXT NOT NULL)"
        )
        db.execute("DELETE FROM " + quote_ident("_bi_docs"))
        db.executemany(
            "INSERT INTO _bi_docs VALUES (?, ?, ?, ?)",
            [(item.doc_id, item.source, item.location, item.text) for item in passages],
        )
        db.commit()
    return len(passages)


def read_documents(db_path: Path) -> list[DocPassage]:
    db_path = Path(db_path)
    try:
        with closing(sqlite3.connect(db_path)) as db:
            rows = db.execute("SELECT doc_id, source, location, text FROM _bi_docs ORDER BY doc_id").fetchall()
    except sqlite3.DatabaseError:
        return []
    return [DocPassage(*row) for row in rows]


@dataclass(frozen=True)
class DocumentSummary:
    source: str
    passages: int


def summarise(passages: list[DocPassage]) -> list[DocumentSummary]:
    counts: dict[str, int] = {}
    for item in passages:
        counts[item.source] = counts.get(item.source, 0) + 1
    return [DocumentSummary(source, count) for source, count in sorted(counts.items())]
