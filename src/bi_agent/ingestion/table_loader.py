"""把上传的 CSV / TSV / Excel 文件变成一个带类型的 SQLite 工作区数据库。

采用「两遍读取」：第一遍只看表头、推断类型、数行数，不把数据放进内存；
第二遍按推断结果分批写入。这样百万行文件也不会撑爆内存。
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
    """日期归一化：能确定到日的统一成 ISO 文本，只有月份的保留 ``YYYY-MM``。

    参数：
        text: 原始单元格文本。
    返回：
        归一化后的日期文本；无法识别时返回原始文本。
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
    """清洗列名：保留中日韩文字与字母数字，丢掉分隔符和标点。

    参数：
        name: 原始列名。
        index: 列序号，用于生成兜底列名。
        used: 已占用的列名集合（去重用）。
    返回：
        可用作 SQL 标识符的列名。
    """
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


# ------------------------------------------------------ 类型推断


def _empty_flags(width: int) -> list[dict]:
    return [
        {"seen": False, "integer": True, "decimal": True, "date": True, "leading_zero": False}
        for _ in range(width)
    ]


def _observe(flags: list[dict], values: list[str]) -> None:
    """用一行数据更新各列的类型标记，不保存该行。

    参数：
        flags: 每列的累积标记。
        values: 当前行。
    返回：
        None。
    """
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
    """整表版本的推断函数，留给直接调用与测试使用。

    参数：
        rows: 全部数据行。
        width: 列数。
    返回：
        每列的类型列表。
    """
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


# ------------------------------------------------------ 分行读取


def _csv_rows(text: str, delimiter: str):
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    for row in reader:
        yield [_cell(value) for value in row]


def _sheet_rows(book, title: str):
    for row in book[title].iter_rows(values_only=True):
        yield [_cell(value) for value in row]


def _normalised(rows, label: str, max_rows: int):
    """逐行产出 ``(行号, 是否表头, 取值)``，同时做列数校验与读数上限。

    参数：
        rows: 行迭代器工厂。
        label: 出错时提示用的文件标识。
        max_rows: 最多读取的行数。
    返回：
        生成器，逐行产出元组。
    """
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
    """第一遍：读表头、推断列类型、统计行数，不保留数据行。

    参数：
        factory: 返回行迭代器的工厂。
        label: 文件标识。
    返回：
        (表头, 类型, 行数)。
    """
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
    """第二遍：转换并分批插入数据。

    参数：
        db: 数据库连接。
        table_name: 目标表名。
        factory: 行迭代器工厂。
        width: 列数。
        kinds: 列类型。
        label: 文件标识。
    返回：
        None。
    """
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


# ------------------------------------------------------ 数据源适配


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


# ------------------------------------------------------ 建表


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
    """读取全部表格源，并原子地重建目标数据库。

    参数：
        sources: 上传文件列表。
        db_path: 目标数据库路径。
        require_tables: 是否要求至少建成一张表。
    返回：
        IngestResult，含表结构剖析、提示信息与跳过原因。
    """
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
