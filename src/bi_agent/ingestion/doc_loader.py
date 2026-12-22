"""业务文档接入：把 TXT / Markdown 切成可引用的段落。

段落是检索与引用的最小单位；切分时保留它在原文中的位置，
这样结论可以标注「依据第几段」。
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from bi_agent.ingestion.profiler import quote_ident
from bi_agent.ingestion.sources import DOCUMENTS, Source, SourceError, decode_bytes, expand_sources, normalise_sources
from bi_agent.state import DocPassage

MAX_PASSAGES = 2500
MAX_CHARS = 850  # 约等于一段适合放进提示词的长度


def split_passages(text: str, *, max_chars: int = MAX_CHARS) -> Iterator[tuple[str, str]]:
    """按来源行分组切段，产出 ``(位置, 段落)``，受长度上限约束。

    Markdown 标题行（不在代码块里的 ``#`` 开头）会另起一段，
    让「差旅与报销」这类小节能被单独检索和引用；
    单个小节超过长度上限时，仍按字符数继续拆分。

    参数：
        text: 文档全文。
    返回：
        (位置, 段落文本) 的生成器。
    """
    buffer: list[str] = []
    length = 0
    start = end = 1
    has_body = False
    in_code = False

    def location() -> str:
        return f"第 {start} 行" if start == end else f"第 {start}–{end} 行"

    def take() -> tuple[str, str]:
        nonlocal buffer, length, has_body
        chunk = (location(), "\n".join(buffer))
        buffer, length, has_body = [], 0, False
        return chunk

    for index, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if line.startswith("```"):
            in_code = not in_code
        heading = not in_code and line.startswith("#")
        if heading and has_body:
            yield take()
        for offset in range(0, len(line), max_chars):
            part = line[offset:offset + max_chars]
            if buffer and length + len(part) > max_chars:
                yield take()
            if not buffer:
                start = index
            buffer.append(part)
            end = index
            length += len(part) + 1
            if not heading:
                has_body = True
    if buffer:
        yield take()


def load_documents(sources, notices: list[str] | None = None) -> list[DocPassage]:
    """读取全部 TXT / Markdown 来源，压缩包按与表格相同的方式展开。

    参数：
        sources: 来源列表。
        notices: 收集提示信息。
    返回：
        DocPassage 列表。
    """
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
    """用新的段落替换工作区的文档表。

    参数：
        db_path: 工作区数据库路径。
        passages: 段落列表。
    返回：
        None。
    """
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
