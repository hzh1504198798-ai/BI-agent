"""读取上传来源：解码、路径安全与压缩包展开。

所有限制（单文件大小、总大小、文件数、解压后大小）都在这里集中执行，
避免非法输入进入后续流程。
"""

import io
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

MAX_FILE = 200 * 1024 * 1024
MAX_UPLOAD = 400 * 1024 * 1024
MAX_EXPANDED = 600 * 1024 * 1024
MAX_FILES = 48

TABULAR = {"csv", "tsv", "xlsx"}
DOCUMENTS = {"txt", "md"}
ARCHIVES = {"zip"}
SUPPORTED = TABULAR | DOCUMENTS | ARCHIVES


class SourceError(ValueError):
    """来源无法接受；异常信息会直接展示给用户。"""


@dataclass(frozen=True)
class Source:
    """一个文件的内容，以及它上传时的相对路径名。"""

    name: str
    data: bytes

    @property
    def kind(self) -> str:
        return file_kind(self.name)


def file_kind(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).suffix.casefold().lstrip(".")


def safe_name(name: str) -> str:
    """拒绝绝对路径、盘符、跨目录与空文件名。

    参数：
        name: 上传时的文件名。
    返回：
        安全的相对路径。
    异常：
        SourceError。
    """
    path = PurePosixPath(str(name).replace("\\", "/"))
    if path.is_absolute() or not path.parts or ".." in path.parts or ":" in path.parts[0]:
        raise SourceError(f"文件路径无效：{name}")
    return path.as_posix()


def decode_bytes(data: bytes) -> str:
    """先按 UTF-8（容忍 BOM）解码，失败再按 GB18030 兼容老的中文导出文件。

    参数：
        data: 原始字节。
    返回：
        解码后的文本。
    异常：
        SourceError（两种编码都失败时）。
    """
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise SourceError("文本编码请使用 UTF-8 或 GB18030。") from exc


def normalise_sources(items: Iterable) -> list[Source]:
    """统一接受 ``(文件名, 字节)`` 对、``Source`` 对象或本地路径。

    参数：
        items: 上传内容。
    返回：
        Source 列表。
    """
    sources: list[Source] = []
    for item in items:
        if isinstance(item, Source):
            sources.append(Source(safe_name(item.name), item.data))
            continue
        if isinstance(item, (str, Path)):
            path = Path(item)
            if not path.is_file():
                raise SourceError(f"找不到文件：{path.name}")
            if path.stat().st_size > MAX_FILE:
                raise SourceError(f"{path.name} 超过单文件 20 MB 上限。")
            sources.append(Source(safe_name(path.name), path.read_bytes()))
            continue
        name, data = item
        if not isinstance(data, (bytes, bytearray)):
            raise SourceError(f"{name} 需要以字节内容上传。")
        sources.append(Source(safe_name(name), bytes(data)))
    if not sources:
        raise SourceError("请至少选择一个文件。")
    if len(sources) > MAX_FILES:
        raise SourceError(f"一次最多上传 {MAX_FILES} 个文件。")
    total = sum(len(source.data) for source in sources)
    if total > MAX_UPLOAD:
        raise SourceError("上传总量超过 40 MB 上限。")
    return sources


def _archive_members(archive: ZipFile) -> list:
    entries = archive.infolist()
    if len(entries) > MAX_FILES or sum(entry.file_size for entry in entries) > MAX_EXPANDED:
        raise SourceError("压缩包内的文件数量或解压体积超过上限。")
    seen: set[str] = set()
    for entry in entries:
        name = entry.filename.replace("\\", "/")
        parts = PurePosixPath(name).parts
        if name.startswith("/") or ".." in parts or (parts and ":" in parts[0]) or name in seen:
            raise SourceError("压缩包含无效或重复的文件路径。")
        seen.add(name)
        if entry.flag_bits & 1:
            raise SourceError("请先移除压缩包的密码再导入。")
    return [entry for entry in entries if not entry.is_dir()]


def expand_sources(sources: list[Source], notices: list[str]) -> Iterator[Source]:
    """把压缩包展开一层，跳过不支持或超限的成员。

    参数：
        sources: 来源列表。
        notices: 收集提示信息。
    返回：
        展开后的来源列表。
    """
    expanded = 0
    count = 0
    for source in sources:
        if len(source.data) > MAX_FILE:
            raise SourceError(f"{source.name} 超过单文件 20 MB 上限。")
        if source.kind not in ARCHIVES:
            count += 1
            expanded += len(source.data)
            if count > MAX_FILES or expanded > MAX_EXPANDED:
                raise SourceError("输入文件总数或总量超过上限。")
            if source.kind in SUPPORTED:
                yield source
            else:
                notices.append(f"已跳过 {source.name}。请选择 CSV、TSV、XLSX、TXT、MD 或 ZIP。")
            continue

        try:
            with ZipFile(io.BytesIO(source.data)) as archive:
                entries = _archive_members(archive)
                expanded += sum(entry.file_size for entry in entries)
                count += len(entries)
                if expanded > MAX_EXPANDED or count > MAX_FILES:
                    raise SourceError("所有文件解压后的总量或文件数超过上限。")
                for entry in entries:
                    member = entry.filename.replace("\\", "/")
                    kind = file_kind(member)
                    if kind not in (TABULAR | DOCUMENTS) or entry.file_size > MAX_FILE:
                        notices.append(f"已跳过 {source.name}/{member}。文件类型或大小不符合导入要求。")
                        continue
                    yield Source(f"{source.name}/{PurePosixPath(member).as_posix()}", archive.read(entry))
        except BadZipFile as exc:
            raise SourceError(f"{source.name} 无法解压，请重新生成压缩包。") from exc
