"""Reading uploaded sources: decoding, path safety and archive expansion.

Every limit here is a hard product decision, not a tuning knob: an interview
demo must never be able to exhaust memory or write outside the workspace.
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
    """A source cannot be accepted; the message is user-facing."""


@dataclass(frozen=True)
class Source:
    """One file's content plus the relative name it was uploaded under."""

    name: str
    data: bytes

    @property
    def kind(self) -> str:
        return file_kind(self.name)


def file_kind(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).suffix.casefold().lstrip(".")


def safe_name(name: str) -> str:
    """Reject absolute paths, drive letters, traversal and empty names."""
    path = PurePosixPath(str(name).replace("\\", "/"))
    if path.is_absolute() or not path.parts or ".." in path.parts or ":" in path.parts[0]:
        raise SourceError(f"文件路径无效：{name}")
    return path.as_posix()


def decode_bytes(data: bytes) -> str:
    """UTF-8 first (BOM tolerant), then GB18030 for legacy Chinese exports."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise SourceError("文本编码请使用 UTF-8 或 GB18030。") from exc


def normalise_sources(items: Iterable) -> list[Source]:
    """Accept ``(name, bytes)`` pairs, ``Source`` objects or local paths."""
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
    """Flatten archives one level deep, skipping unsupported or oversized items."""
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
