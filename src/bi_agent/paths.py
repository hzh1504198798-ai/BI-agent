"""Workspace layout helpers shared by ingestion, retrieval and the UI."""

import re
from pathlib import Path

WORKSPACE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")


def is_valid_workspace_id(workspace_id: str) -> bool:
    return bool(WORKSPACE_ID.fullmatch(str(workspace_id or "")))


def workspace_root(workspace_dir: Path, workspace_id: str) -> Path:
    if not is_valid_workspace_id(workspace_id):
        raise ValueError(f"工作区编号无效：{workspace_id}")
    return Path(workspace_dir) / workspace_id


def workspace_db(workspace_dir: Path, workspace_id: str) -> Path:
    return workspace_root(workspace_dir, workspace_id) / "workspace.db"


def workspace_chroma(workspace_dir: Path, workspace_id: str) -> Path:
    return workspace_root(workspace_dir, workspace_id) / "chroma"


def workspace_exists(workspace_dir: Path, workspace_id: str) -> bool:
    return workspace_db(workspace_dir, workspace_id).is_file()
