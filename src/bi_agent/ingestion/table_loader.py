"""Turn uploaded CSV/TSV/Excel files into a typed SQLite workspace database.

The reader is streaming: each table is scanned once to infer types and counted,
then scanned again to insert in batches. Nothing keeps the whole file in memory,
so the file-size limits are bounded by the upload itself rather than by a row
list. Design notes that matter for the rest of the system:

* Column names keep Chinese characters but lose spaces and punctuation, so they
  are valid identifiers without quoting in most generated SQL.
* Values are typed (INTEGER/REAL/TEXT) rather than dumped as text, otherwise
  ``SUM`` in model-generated SQL would silently fail.
* Dates are normalised to ISO text so ``substr(col, 1, 7)`` yields a month.
* Identifier-like columns with leading zeros stay TEXT, so codes such as
  ``00123`` are not destroyed by integer coercion.
"""

import csv
import io
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from bi_agent.ingestion.profiler import profile_database, quote_ident
from bi_agent.ingestion.sources import (
    DOCUMENTS,
    TABULAR,
    Source,
    SourceError,
    decode_bytes,
    expand_sources,
    normalise_sources,
)
from bi_agent.state import TableProfile

MAX_ROWS = 1_000_000
MAX_COLUMNS = 256
MAX_TABLES = 48
INSERT_BATCH = 2_000

INTEGRAL = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)$")
DECIMAL = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
LEADING_ZERO = re.compile(r"[+-]?0\d+$")
DATE_HINT = re.compile(r"[-/年月]")
MONTH_ONLY = ("%Y-%m", "%Y/%m", "%Y年%m月")
DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y年%m月%d日",
    "%d/%m/%Y",
    *MONTH_ONLY,
)
DECLARED = {"integer": "INTEGER", "real": "REAL", "date": "TEXT", "text": "TEXT"}


@dataclass(frozen=True)
class IngestResult:
    db_path: Path
    tables: tuple[TableProfile, ...]
    notices: tuple[str, ...]
    sources: tuple[str, ...]
    skipped_documents: tuple[str, ...] = ()


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    return str(value).strip()


def _normalise_date(text: str) -> str | None:
    """ISO text for day-precision dates, ``YYYY-MM`` for month-only values.

    Keeping month granularity matters: a column named 月份 becomes ``2024-02``,
    so both ``substr(col, 1, 7)`` and the natural ``col = '2024-02'`` work.
    """
    try:
        return datetime.fromisoformat(text).isoformat(sep=" ", timespec="seconds")
    except ValueError:
        pass
    for pattern in DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, pattern)
        except ValueError:
            continue
        if pattern in MONTH_ONLY:
            return parsed.strftime("%Y-%m")
        return parsed.isoformat(sep=" ", timespec="seconds")
    return None


def _looks_like_date(text: str) -> bool:
    if not DATE_HINT.search(text[:10]) and ":" not in text:
        return False
    return _normalise_date(text) is not None


def normalise_column(name: str, index: int, used: set[str]) -> str:
    """Keep CJK and word characters; drop separators and punctuation."""
    text = re.sub(r"[\s\-/\\\.]+", "_", str(name).strip())
    text = re.sub(r"[^\w\u3400-\u9fff]+", "", text).strip("_")
    if not text:
        text = f"col_{index}"
    if text[0].isdigit():
        text = f"c_{text}"
    text = text[:60]
    candidate = text
    suffix = 2
    while candidate.casefold() in used:
        candidate = f"{text}_{suffix}"
        suffix += 1
    used.add(candidate.casefold())
    return candidate


def _slug(text: str) -> str:
    ascii_part = re.sub(r"[^a-z0-9]+", "_", str(text).casefold()).strip("_")
    return ascii_part[:24] or "data"


# ------------------------------------------------------------ type inference


def _empty_flags(width: int) -> list[dict]:
    return [
        {"seen": False, "integer": True, "decimal": True, "date": True, "leading_zero": False}
        for _ in range(width)
    ]


def _observe(flags: list[dict], values: list[str]) -> None:
    """Update per-column type flags from one row, without storing the row."""
    for index, flag in enumerate(flags):
        if not (flag["integer"] or flag["decimal"] or flag["date"]):
            continue
        text = values[index].strip()
        if not text:
            continue
        flag["seen"] = True
        if flag["integer"] or flag["decimal"]:
            if not (INTEGRAL.fullmatch(text) or DECIMAL.fullmatch(text)):
                flag["integer"] = flag["decimal"] = False
            else:
                if not DECIMAL.fullmatch(text):
                    flag["decimal"] = False
                if not INTEGRAL.fullmatch(text):
                    flag["integer"] = False
                elif LEADING_ZERO.fullmatch(text):
                    flag["leading_zero"] = True
        if flag["date"] and not _looks_like_date(text):
            flag["date"] = False


def _decide(flags: list[dict]) -> list[str]:
    kinds: list[str] = []
    for flag in flags:
        if not flag["seen"]:
            kinds.append("text")
        elif flag["integer"] and not flag["leading_zero"]:
            kinds.append("integer")
        elif flag["leading_zero"]:
            kinds.append("text")
        elif flag["decimal"]:
            kinds.append("real")
        elif flag["date"]:
            kinds.append("date")
        else:
            kinds.append("text")
    return kinds


def infer_types(rows, width: int) -> list[str]:
    """Whole-list variant kept for direct callers and tests."""
    flags = _empty_flags(width)
    for values in rows:
        _observe(flags, values)
    return _decide(flags)


def _convert(value: str, kind: str):
    text = value.strip()
    if not text:
        return None
    if kind == "integer":
        return int(text.replace(",", ""))
    if kind == "real":
        return float(text.replace(",", ""))
    if kind == "date":
        return _normalise_date(text) or text
    return text


# ---------------------------------------------------------------- row streams


def _csv_rows(text: str, delimiter: str):
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    for row in reader:
        yield [_cell(value) for value in row]


def _sheet_rows(book, title: str):
    for row in book[title].iter_rows(values_only=True):
        yield [_cell(value) for value in row]


def _normalised(rows, label: str, max_rows: int):
    """Yield ``(line, is_header, values)`` with width checks and the row cap."""
    header_width: int | None = None
    count = 0
    for number, values in enumerate(rows, start=1):
        if not any(values):
            continue
        if header_width is None:
            while values and not values[-1]:
                values.pop()
            if len(values) > MAX_COLUMNS:
                raise SourceError(f"{label} 表头超过 {MAX_COLUMNS} 列上限。")
            if len(values) < 2:
                raise SourceError(f"{label} 首行至少需要两个非空列名。")
            header_width = len(values)
            yield number, True, values
            continue
        if len(values) < header_width:
            values = values + [""] * (header_width - len(values))
        elif len(values) > header_width:
            if any(values[header_width:]):
                raise SourceError(f"{label} 第 {number} 行列数与表头不一致。")
            values = values[:header_width]
        count += 1
        if count > max_rows:
            raise SourceError(f"{label} 超过 {max_rows:,} 行上限。")
        yield number, False, values


def _scan(factory, label: str):
    """First pass: header, inferred kinds and row count. No rows are kept."""
    header: list[str] | None = None
    original: list[str] = []
    flags: list[dict] = []
    count = 0
    try:
        for _, is_header, values in _normalised(factory(), label, MAX_ROWS):
            if is_header:
                original = list(values)
                used: set[str] = set()
                header = [normalise_column(name, index + 1, used) for index, name in enumerate(values)]
                flags = _empty_flags(len(header))
            else:
                _observe(flags, values)
                count += 1
    except csv.Error as exc:
        raise SourceError(f"{label} CSV 格式无效：{exc}") from exc
    if header is None:
        raise SourceError(f"{label} 没有找到表头。")
    return header, original, _decide(flags), count


def _create(db: sqlite3.Connection, table_name: str, header: list[str], kinds: list[str]) -> None:
    columns = ", ".join(f"{quote_ident(name)} {DECLARED[kind]}" for name, kind in zip(header, kinds))
    db.execute(f"CREATE TABLE {quote_ident(table_name)} ({columns})")


def _insert(db: sqlite3.Connection, table_name: str, factory, width: int, kinds: list[str], label: str) -> None:
    """Second pass: convert and insert in batches."""
    placeholders = ", ".join("?" for _ in range(width))
    statement = f"INSERT INTO {quote_ident(table_name)} VALUES ({placeholders})"
    batch: list[tuple] = []
    try:
        for number, is_header, values in _normalised(factory(), label, MAX_ROWS):
            if is_header:
                continue
            try:
                batch.append(tuple(_convert(value, kind) for value, kind in zip(values, kinds)))
            except ValueError as exc:
                raise SourceError(f"{label} 第 {number} 行的数值无法解析：{exc}") from exc
            if len(batch) >= INSERT_BATCH:
                db.executemany(statement, batch)
                batch.clear()
        if batch:
            db.executemany(statement, batch)
    except csv.Error as exc:
        raise SourceError(f"{label} CSV 格式无效：{exc}") from exc


# ------------------------------------------------------------------ providers


def _csv_provider(source: Source) -> list[tuple[str, object]]:
    text = decode_bytes(source.data)
    delimiter = "\t" if source.kind == "tsv" else ","
    return [(source.name, lambda: _csv_rows(text, delimiter))]


def _excel_providers(source: Source):
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        book = load_workbook(io.BytesIO(source.data), read_only=True, data_only=True, keep_links=False)
    except (InvalidFileException, KeyError, OSError) as exc:
        raise SourceError(f"{source.name} 无法作为 Excel 读取，请另存为 .xlsx 后重试。") from exc
    if len(book.worksheets) > MAX_TABLES:
        book.close()
        raise SourceError(f"{source.name} 工作表数量超过 {MAX_TABLES} 个上限。")
    providers = []
    for sheet in book.worksheets:
        if sheet.max_column and sheet.max_column > MAX_COLUMNS:
            book.close()
            raise SourceError(f"工作表 {sheet.title} 超过 {MAX_COLUMNS} 列上限。")
        title = sheet.title
        providers.append((f"{source.name} / {title}", lambda title=title: _sheet_rows(book, title)))
    return book, providers


# --------------------------------------------------------------------- schema


def _schema(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS _bi_tables (
            table_name TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            original_name TEXT,
            columns_json TEXT NOT NULL,
            row_count INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS _bi_docs (
            doc_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            location TEXT NOT NULL,
            text TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS _bi_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )


def ingest_tabular_files(sources, db_path: Path, *, require_tables: bool = True) -> IngestResult:
    """Read every tabular source and rebuild ``db_path`` atomically."""
    db_path = Path(db_path)
    notices: list[str] = []
    provided = normalise_sources(sources)
    expanded = list(expand_sources(provided, notices))
    tabular = [source for source in expanded if source.kind in TABULAR]
    documents = [source.name for source in expanded if source.kind in DOCUMENTS]
    if not tabular and require_tables:
        raise SourceError("没有可导入的表格文件（支持 CSV、TSV、XLSX）。")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=db_path.parent, prefix=".ingest-") as scratch:
        staged = Path(scratch) / "workspace.db"
        skipped: list[str] = []
        used_tables: set[str] = set()
        with closing(sqlite3.connect(staged)) as db:
            _schema(db)
            for source in tabular:
                book = None
                try:
                    if source.kind == "xlsx":
                        book, providers = _excel_providers(source)
                    else:
                        providers = _csv_provider(source)
                    for label, factory in providers:
                        if len(used_tables) >= MAX_TABLES:
                            skipped.append(f"已跳过 {label}。单次最多导入 {MAX_TABLES} 张表。")
                            continue
                        try:
                            header, original, kinds, count = _scan(factory, label)
                        except SourceError as exc:
                            skipped.append(str(exc))
                            continue
                        if not count:
                            skipped.append(f"已跳过 {label}。只有表头没有数据行。")
                            continue
                        table_name = f"t{len(used_tables) + 1}_{_slug(Path(label.split(' / ')[0]).stem)}"
                        while table_name.casefold() in used_tables:
                            table_name += "_x"
                        _create(db, table_name, header, kinds)
                        _insert(db, table_name, factory, len(header), kinds, label)
                        db.execute(
                            "INSERT INTO _bi_tables VALUES (?, ?, ?, ?, ?)",
                            (
                                table_name,
                                label,
                                json.dumps(original, ensure_ascii=False),
                                json.dumps(
                                    [
                                        {
                                            "name": name,
                                            "original": source_name,
                                            "declared_type": DECLARED[kind],
                                            "kind": kind,
                                        }
                                        for name, source_name, kind in zip(header, original, kinds)
                                    ],
                                    ensure_ascii=False,
                                ),
                                count,
                            ),
                        )
                        used_tables.add(table_name.casefold())
                except SourceError as exc:
                    skipped.append(str(exc))
                finally:
                    if book is not None:
                        book.close()
            db.commit()
            if not used_tables and require_tables:
                raise SourceError("没有成功导入任何表格。" + " ".join(skipped))
            profiles = profile_database(staged)
        staged.replace(db_path)
    notices.extend(skipped)
    return IngestResult(
        db_path=db_path,
        tables=tuple(profiles),
        notices=tuple(notices),
        sources=tuple(source.name for source in tabular),
        skipped_documents=tuple(documents),
    )
