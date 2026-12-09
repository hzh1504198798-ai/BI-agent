"""Turn uploaded CSV/TSV/Excel files into a typed SQLite workspace database.

Design notes that matter for the rest of the system:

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

MAX_ROWS = 150_000
MAX_COLUMNS = 128
MAX_TABLES = 48

INTEGRAL = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)$")
DECIMAL = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
LEADING_ZERO = re.compile(r"[+-]?0\d+$")
DATE_HINT = re.compile(r"[-/年月]")
DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y-%m",
    "%Y/%m",
    "%Y年%m月%d日",
    "%Y年%m月",
    "%d/%m/%Y",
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
    try:
        return datetime.fromisoformat(text).isoformat(sep=" ", timespec="seconds")
    except ValueError:
        pass
    for pattern in DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, pattern)
        except ValueError:
            continue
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


def _read_csv(source: Source) -> list[list[str]]:
    text = decode_bytes(source.data)
    delimiter = "\t" if source.kind == "tsv" else ","
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    rows: list[list[str]] = []
    try:
        for number, row in enumerate(reader, start=1):
            if number > MAX_ROWS + 2:
                raise SourceError(f"{source.name} 超过 {MAX_ROWS:,} 行上限。")
            rows.append([_cell(value) for value in row])
    except csv.Error as exc:
        raise SourceError(f"{source.name} 第 {reader.line_num} 行 CSV 格式无效。") from exc
    return rows


def _read_excel(source: Source) -> list[tuple[str, list[list[str]]]]:
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        book = load_workbook(io.BytesIO(source.data), read_only=True, data_only=True, keep_links=False)
    except (InvalidFileException, KeyError, OSError) as exc:
        raise SourceError(f"{source.name} 无法作为 Excel 读取，请另存为 .xlsx 后重试。") from exc
    sheets: list[tuple[str, list[list[str]]]] = []
    try:
        if len(book.worksheets) > MAX_TABLES:
            raise SourceError(f"{source.name} 工作表数量超过 {MAX_TABLES} 个上限。")
        for sheet in book.worksheets:
            if sheet.max_column and sheet.max_column > MAX_COLUMNS:
                raise SourceError(f"工作表 {sheet.title} 超过 {MAX_COLUMNS} 列上限。")
            rows: list[list[str]] = []
            for number, raw in enumerate(sheet.iter_rows(values_only=True), start=1):
                if number > MAX_ROWS + 2:
                    raise SourceError(f"{source.name}/{sheet.title} 超过 {MAX_ROWS:,} 行上限。")
                rows.append([_cell(value) for value in raw])
            sheets.append((f"{source.name} / {sheet.title}", rows))
    finally:
        book.close()
    return sheets


def _split(rows: list[list[str]], label: str) -> tuple[list[str], list[list[str]]]:
    header: list[str] | None = None
    data: list[list[str]] = []
    for number, values in enumerate(rows, start=1):
        if not any(values):
            continue
        if header is None:
            while values and not values[-1]:
                values.pop()
            if len(values) > MAX_COLUMNS:
                raise SourceError(f"{label} 表头超过 {MAX_COLUMNS} 列上限。")
            if len(values) < 2:
                raise SourceError(f"{label} 首行至少需要两个非空列名。")
            header = values
            continue
        if len(values) < len(header):
            values = values + [""] * (len(header) - len(values))
        elif len(values) > len(header):
            extra = values[len(header):]
            if any(extra):
                raise SourceError(f"{label} 第 {number} 行列数与表头不一致。")
            values = values[: len(header)]
        if len(data) >= MAX_ROWS:
            raise SourceError(f"{label} 超过 {MAX_ROWS:,} 行上限。")
        data.append(values)
    if header is None:
        raise SourceError(f"{label} 没有找到表头。")
    if not any(header):
        raise SourceError(f"{label} 表头为空。")
    return header, data


def infer_types(rows: list[list[str]], width: int) -> list[str]:
    """One pass over the data; per-column flags degrade to text as needed."""
    flags = [
        {"seen": False, "integer": True, "decimal": True, "date": True, "leading_zero": False}
        for _ in range(width)
    ]
    for values in rows:
        active = False
        for index in range(width):
            flag = flags[index]
            if not (flag["integer"] or flag["decimal"] or flag["date"]):
                continue
            text = values[index].strip()
            if not text:
                continue
            flag["seen"] = True
            active = True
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
        if not active:
            break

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


def _write_table(db: sqlite3.Connection, table_name: str, header: list[str], kinds: list[str], rows: list[list[str]]) -> None:
    columns = ", ".join(f"{quote_ident(name)} {DECLARED[kind]}" for name, kind in zip(header, kinds))
    db.execute(f"CREATE TABLE {quote_ident(table_name)} ({columns})")
    placeholders = ", ".join("?" for _ in header)
    payload = [
        tuple(_convert(value, kind) for value, kind in zip(values, kinds))
        for values in rows
    ]
    db.executemany(f"INSERT INTO {quote_ident(table_name)} VALUES ({placeholders})", payload)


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
        with closing(sqlite3.connect(staged)) as db:
            _schema(db)
        with closing(sqlite3.connect(staged)) as db:
            used_tables: set[str] = set()
            skipped: list[str] = []
            for source in tabular:
                groups = _read_excel(source) if source.kind == "xlsx" else [(source.name, _read_csv(source))]
                for label, raw_rows in groups:
                    if len(used_tables) >= MAX_TABLES:
                        skipped.append(f"已跳过 {label}。单次最多导入 {MAX_TABLES} 张表。")
                        continue
                    try:
                        header, rows = _split(list(raw_rows), label)
                    except SourceError as exc:
                        skipped.append(str(exc))
                        continue
                    if not rows:
                        skipped.append(f"已跳过 {label}。只有表头没有数据行。")
                        continue
                    original = header
                    used_columns: set[str] = set()
                    header = [normalise_column(name, index + 1, used_columns) for index, name in enumerate(header)]
                    kinds = infer_types(rows, len(header))
                    table_name = f"t{len(used_tables) + 1}_{_slug(Path(label.split(' / ')[0]).stem)}"
                    while table_name.casefold() in used_tables:
                        table_name += "_x"
                    _write_table(db, table_name, header, kinds, rows)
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
                            len(rows),
                        ),
                    )
                    used_tables.add(table_name.casefold())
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
