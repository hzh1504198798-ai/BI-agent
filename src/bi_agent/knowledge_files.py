import csv
import io
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile


SUPPORTED_FILES = ("csv", "tsv", "xlsx", "txt", "md", "pdf", "docx", "zip")
MAX_FILE = 20 * 1024 * 1024
MAX_UPLOAD = 40 * 1024 * 1024
MAX_EXPANDED = 80 * 1024 * 1024
MAX_FILES = 48
MAX_CELLS = 1_500_000
MAX_ROWS = 150_000
MAX_COLUMNS = 128
MAX_PASSAGES = 2500
NUMBER = re.compile(r"[+-]?(?:\d{1,24}|\d{1,3}(?:,\d{3}){1,7})(?:\.\d{1,12})?")
MISSING = {"", "n/a", "null", "—"}


@dataclass(frozen=True)
class Passage:
    id: str
    source: str
    location: str
    text: str


@dataclass(frozen=True)
class KnowledgeTable:
    id: str
    source: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    numeric: tuple[str, ...]


@dataclass(frozen=True)
class KnowledgeBase:
    tables: tuple[KnowledgeTable, ...]
    passages: tuple[Passage, ...]
    notices: tuple[str, ...]


def number(value: str) -> Decimal | None:
    value = value.strip()
    return Decimal(value.replace(",", "")) if NUMBER.fullmatch(value) else None


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise ValueError("文本编码请使用 UTF-8 或 GB18030。") from exc


def _members(archive: ZipFile, *, limit: int) -> list:
    entries = archive.infolist()
    if len(entries) > limit or sum(entry.file_size for entry in entries) > MAX_EXPANDED:
        raise ValueError("压缩包内的文件数量或解压体积超过上限。")
    names = set()
    for entry in entries:
        name = entry.filename.replace("\\", "/")
        parts = PurePosixPath(name).parts
        if name.startswith("/") or ".." in parts or (parts and ":" in parts[0]) or name in names:
            raise ValueError("压缩包含无效或重复的文件路径。")
        names.add(name)
        if entry.flag_bits & 1:
            raise ValueError("请先移除文件的压缩密码再导入。")
    return [entry for entry in entries if not entry.is_dir()]


def _kind(name: str) -> str:
    return PurePosixPath(name).suffix.casefold().lstrip(".")


def _inputs(files: list[tuple[str, bytes]], notices: list[str]):
    if len(files) > MAX_FILES or sum(len(data) for _, data in files) > MAX_UPLOAD:
        raise ValueError("一次最多上传 48 个文件，上传总量上限为 40 MB。")
    expanded = 0
    count = 0
    seen = set()
    for name, data in files:
        path = PurePosixPath(name.replace("\\", "/"))
        if path.is_absolute() or not path.parts or ".." in path.parts or ":" in path.parts[0]:
            raise ValueError("上传文件的相对路径无效。")
        name = path.as_posix()
        if name in seen:
            raise ValueError(f"上传文件名重复。{name}")
        seen.add(name)
        if len(data) > MAX_FILE:
            raise ValueError(f"{name} 超过单文件 20 MB 上限。")
        if _kind(name) == "zip":
            with ZipFile(io.BytesIO(data)) as archive:
                entries = _members(archive, limit=MAX_FILES)
                expanded += sum(entry.file_size for entry in entries)
                count += len(entries)
                if expanded > MAX_EXPANDED or count > MAX_FILES:
                    raise ValueError("所有文件解压后的总量或文件数超过上限。")
                for entry in entries:
                    member = entry.filename.replace("\\", "/")
                    if _kind(member) not in SUPPORTED_FILES[:-1] or entry.file_size > MAX_FILE:
                        notices.append(f"已跳过 {name}/{member}。文件类型或大小不符合导入要求。")
                    else:
                        yield f"{name}/{member}", archive.read(entry)
        elif _kind(name) in SUPPORTED_FILES[:-1]:
            count += 1
            expanded += len(data)
            if count > MAX_FILES or expanded > MAX_EXPANDED:
                raise ValueError("输入文件总数或总量超过上限。")
            yield name, data
        else:
            notices.append(f"已跳过 {name}。请选择支持的文件类型。")


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value).strip()


def _make_table(source: str, records, table_id: str, remaining_cells: int) -> KnowledgeTable | None:
    headings = ()
    rows = []
    numeric = []
    nonempty = []
    for raw in records:
        values = tuple(_cell(value) for value in raw)
        if not any(values):
            continue
        if not headings:
            headings = values
            if len(headings) > MAX_COLUMNS or any(not name or len(name) > 160 for name in headings) or len(set(headings)) != len(headings):
                raise ValueError("表头需要非空且不重复，每张表最多 128 列。")
            numeric = [True] * len(headings)
            nonempty = [False] * len(headings)
            continue
        if len(values) != len(headings):
            raise ValueError("存在列数和表头不一致的数据行。")
        if len(rows) == MAX_ROWS or (len(rows) + 1) * len(headings) > remaining_cells:
            raise ValueError("表格超出 150,000 行或知识库总单元格上限。")
        rows.append(values)
        for index, value in enumerate(values):
            if value.casefold() not in MISSING:
                nonempty[index] = True
                if numeric[index] and number(value) is None:
                    numeric[index] = False
    if not headings:
        return None
    measures = tuple(
        column for column, valid, present in zip(headings, numeric, nonempty)
        if valid and present and not re.search(r"编号|编码|(^id$|_id$)", column, re.IGNORECASE)
    )
    return KnowledgeTable(table_id, source, headings, tuple(rows), measures)


def _read_tables(name: str, data: bytes):
    extension = _kind(name)
    if extension in {"csv", "tsv"}:
        stream = io.StringIO(_decode(data), newline="")
        yield name, csv.reader(stream, delimiter="\t" if extension == "tsv" else ",", strict=True)
        return
    from openpyxl import load_workbook

    with ZipFile(io.BytesIO(data)) as archive:
        _members(archive, limit=4096)
    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True, keep_links=False)
    try:
        if len(book.worksheets) > MAX_FILES:
            raise ValueError("Excel 工作表数量超过上限。")
        for sheet in book.worksheets:
            if sheet.max_column and sheet.max_column > MAX_COLUMNS:
                raise ValueError(f"工作表 {sheet.title} 超过 128 列。")
            yield f"{name} / {sheet.title}", sheet.iter_rows(values_only=True)
    finally:
        book.close()


def _chunks(lines):
    text = []
    length = 0
    start = end = 1
    for index, raw in enumerate(lines, start=1):
        raw = raw.strip()
        for offset in range(0, len(raw), 850):
            part = raw[offset:offset + 850]
            if text and length + len(part) > 850:
                yield (f"第 {start} 行" if start == end else f"第 {start}–{end} 行"), "\n".join(text)
                text, length = [], 0
            if not text:
                start = index
            text.append(part)
            end = index
            length += len(part) + 1
    if text:
        yield (f"第 {start} 行" if start == end else f"第 {start}–{end} 行"), "\n".join(text)


def _read_passages(name: str, data: bytes):
    extension = _kind(name)
    if extension == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted or len(reader.pages) > 200:
            raise ValueError("请上传无需密码且不超过 200 页的文字版 PDF。")
        for index, page in enumerate(reader.pages, start=1):
            for _, text in _chunks((page.extract_text() or "").splitlines()):
                yield f"第 {index} 页", text
        return
    if extension == "docx":
        from defusedxml.ElementTree import fromstring

        with ZipFile(io.BytesIO(data)) as archive:
            _members(archive, limit=4096)
            document = fromstring(archive.read("word/document.xml"))
        namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paragraphs = ("".join(node.text or "" for node in p.iter(namespace + "t")) for p in document.iter(namespace + "p"))
        for location, text in _chunks(paragraphs):
            yield location.replace("行", "段"), text
        return
    yield from _chunks(_decode(data).splitlines())


def load_knowledge(files: list[tuple[str, bytes]]) -> KnowledgeBase:
    from defusedxml.common import DefusedXmlException
    from openpyxl.utils.exceptions import InvalidFileException
    from pypdf.errors import PdfReadError
    from xml.etree.ElementTree import ParseError

    tables, passages, notices = [], [], []
    cells = 0
    try:
        for name, data in _inputs(files, notices):
            try:
                if _kind(name) in {"csv", "tsv", "xlsx"}:
                    for label, records in _read_tables(name, data):
                        if len(tables) == MAX_FILES:
                            raise ValueError("知识库最多保存 48 张表。")
                        table = _make_table(label, records, f"T{len(tables) + 1}", MAX_CELLS - cells)
                        if table:
                            tables.append(table)
                            cells += len(table.rows) * len(table.columns)
                    continue
                start = len(passages)
                for location, text in _read_passages(name, data):
                    if len(passages) == MAX_PASSAGES:
                        raise ValueError("文档可检索片段已达到上限。")
                    passages.append(Passage(f"D{len(passages) + 1}", name, location, text))
                if len(passages) == start:
                    notices.append(f"{name} 未找到可检索的文字。扫描版 PDF 需先转换成文字版。")
            except (ValueError, csv.Error, PdfReadError, InvalidFileException, BadZipFile, KeyError, DefusedXmlException, ParseError) as exc:
                notices.append(f"{name} 导入提示。{exc}")
    except BadZipFile as exc:
        raise ValueError("ZIP 文件无法打开，请重新生成压缩包。") from exc
    if not tables and not passages:
        raise ValueError("没有可分析的表格或文档。" + " ".join(notices))
    return KnowledgeBase(tuple(tables), tuple(passages), tuple(notices))
