"""A small read-only MCP server used to demonstrate external tool discovery.

Run standalone for a protocol smoke test:

    .venv/Scripts/python.exe scripts/mcp_datasource.py

The assistant spawns it over stdio, lists its tools and calls them; nothing here
can write, and every path is confined to the project root.
"""

from __future__ import annotations

import csv
from pathlib import Path

from mcp.server.mcpserver import MCPServer

ROOT = Path(__file__).resolve().parent.parent
DATA_EXTENSIONS = {".csv", ".tsv", ".md", ".txt"}

# Offline reference rates: the demo must work without network access.
RATES = {"USD": 7.10, "EUR": 7.75, "BRL": 1.32, "CNY": 1.0}

server = MCPServer(name="bi-datasource")


def _safe(path: str) -> Path:
    candidate = (ROOT / path).resolve()
    if not candidate.is_relative_to(ROOT):
        raise ValueError("路径必须位于项目目录内")
    return candidate


def _resolve_file(path: str) -> Path | None:
    """Models pass partial paths like ``shop/orders.csv``; try the obvious roots."""
    cleaned = path.strip().replace("\\", "/")
    try:
        for candidate in (cleaned, f"data/{cleaned}", f"data/samples/{cleaned}"):
            target = _safe(candidate)
            if target.is_file():
                return target
    except ValueError:
        return None  # outside the project: treat as not found, never raise
    name = Path(cleaned).name
    matches = [
        item for item in (ROOT / "data").rglob(name)
        if item.is_file() and item.is_relative_to(ROOT)
    ]
    if len(matches) == 1:
        return matches[0]
    return None


@server.tool(description="列出一个目录下的数据文件（csv/tsv/md/txt），返回相对路径")
def list_data_files(directory: str = "data/samples") -> str:
    try:
        target = _safe(directory)
    except ValueError:
        return "拒绝访问：路径必须位于项目目录内。"
    if not target.is_dir():
        return f"目录不存在：{directory}"
    found = sorted(
        str(path.relative_to(ROOT)).replace("\\", "/")
        for path in target.rglob("*")
        if path.is_file() and path.suffix.lower() in DATA_EXTENSIONS
    )
    if not found:
        return f"{directory} 下没有数据文件"
    return "\n".join(found[:50])


@server.tool(description="读取一个 CSV 的前几行，返回表头与样例行")
def read_csv_head(path: str, rows: int = 5) -> str:
    target = _resolve_file(path)
    if target is None:
        return f"找不到文件：{path}。可以先用 list_data_files 看有哪些文件。"
    limit = max(1, min(int(rows), 20))
    with target.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.reader(stream)
        lines = []
        for index, row in enumerate(reader):
            lines.append(" | ".join(row[:8]))
            if index >= limit:
                break
    return "\n".join(lines) if lines else "文件为空"


@server.tool(description="把某种货币金额按离线参考汇率折算成人民币")
def fx_rate(currency: str = "USD", amount: float = 1.0) -> str:
    code = currency.strip().upper()
    if code not in RATES:
        return f"没有 {code} 的参考汇率，可用：{'、'.join(sorted(RATES))}"
    rate = RATES[code]
    converted = float(amount) * rate
    return f"{amount} {code} × {rate} = {converted:.2f} CNY（离线参考汇率，非实时）"


if __name__ == "__main__":
    server.run()
