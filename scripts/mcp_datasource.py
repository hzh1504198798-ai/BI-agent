"""一个只读的示例 MCP 服务器，用来演示外部工具的发现与调用。

可以单独运行做协议快速验证：

    .venv/Scripts/python.exe scripts/mcp_datasource.py

助手会通过 stdio 启动它、列出工具并调用；这里没有任何写操作，
所有路径都被限制在项目目录内。
"""

from __future__ import annotations

import csv
from pathlib import Path

from mcp.server.mcpserver import MCPServer

ROOT = Path(__file__).resolve().parent.parent
DATA_EXTENSIONS = {".csv", ".tsv", ".md", ".txt"}

# 离线参考汇率：演示不能依赖网络。
RATES = {"USD": 7.10, "EUR": 7.75, "BRL": 1.32, "CNY": 1.0}

server = MCPServer(name="bi-datasource")


def _safe(path: str) -> Path:
    candidate = (ROOT / path).resolve()
    if not candidate.is_relative_to(ROOT):
        raise ValueError("路径必须位于项目目录内")
    return candidate


def _resolve_file(path: str) -> Path | None:
    """模型常给部分路径（如 ``shop/orders.csv``），这里依次尝试常见根目录。

    参数：
        path: 用户或模型给出的路径。
    返回：
        找到的文件路径；找不到或越界时返回 None。
    """
    cleaned = path.strip().replace("\\", "/")
    try:
        for candidate in (cleaned, f"data/{cleaned}", f"data/samples/{cleaned}"):
            target = _safe(candidate)
            if target.is_file():
                return target
    except ValueError:
        return None  # 越界路径：当作找不到处理，绝不让它抛异常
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
