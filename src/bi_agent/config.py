"""Runtime configuration for both the Olist baseline and universal workspaces.

All secrets are read from the environment or a local ``.env`` file. Nothing is
hardcoded, and ``.env`` is ignored by git.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_WORKSPACE_DIR = Path("data/workspaces")
EMBEDDING_BACKENDS = ("auto", "dashscope", "local")


@dataclass(frozen=True)
class Config:
    """Everything the application needs to reach data, models and indexes."""

    db_path: Path
    trace_path: Path
    base_url: str
    model: str
    api_key: str = field(repr=False)
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR
    embedding_backend: str = "auto"
    dashscope_api_key: str = field(default="", repr=False)
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_model: str = "text-embedding-v3"
    embedding_dimensions: int = 1024


def load_config(env_file: Path | None = Path(".env")) -> Config:
    local = dotenv_values(env_file, interpolate=False) if env_file and env_file.is_file() else {}

    def value(key: str, default: str = "") -> str:
        return os.getenv(key, local.get(key) or default)

    backend = value("EMBEDDING_BACKEND", "auto").strip().casefold()
    if backend not in EMBEDDING_BACKENDS:
        backend = "auto"
    try:
        dimensions = int(value("DASHSCOPE_EMBEDDING_DIMENSIONS", "1024"))
    except ValueError:
        dimensions = 1024
    if dimensions <= 0:
        dimensions = 1024
    return Config(
        db_path=Path(value("BI_DB_PATH", "data/olist.db")),
        trace_path=Path(value("BI_TRACE_PATH", "artifacts/traces.jsonl")),
        base_url=value("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=value("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=value("DEEPSEEK_API_KEY"),
        workspace_dir=Path(value("BI_WORKSPACE_DIR", str(DEFAULT_WORKSPACE_DIR))),
        embedding_backend=backend,
        dashscope_api_key=value("DASHSCOPE_API_KEY"),
        dashscope_base_url=value("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        embedding_model=value("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v3"),
        embedding_dimensions=dimensions,
    )
