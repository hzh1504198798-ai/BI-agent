"""MCP 客户端：通过 stdio 发现并调用外部服务器提供的工具。

扩展点在这里：新增一个数据源只要写进 .mcp.json，
主程序不需要改代码。
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

WRITE_NAME_HINTS = re.compile(
    r"write|delete|remove|drop|insert|update|rename|move|mkdir|create|append|edit|put|patch|post",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    command: str
    args: tuple[str, ...] = ()
    read_only: bool = True
    description: str = ""
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MCPTool:
    server: str
    name: str
    description: str
    read_only: bool
    schema: dict = field(default_factory=dict)

    def allowed(self) -> bool:
        """写类工具默认拒绝，除非服务器被显式标记为只读。

        返回：
            True 表示允许调用。
        """
        if self.read_only:
            return True
        return not WRITE_NAME_HINTS.search(self.name)


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_config(path: Path | None = None) -> list[MCPServerConfig]:
    """读取 .mcp.json；文件缺失或格式损坏时直接关闭 MCP 能力。

    参数：
        path: 配置文件路径，默认项目根目录下的 .mcp.json。
    返回：
        服务器配置列表；无法读取时返回空列表。
    """
    config_path = Path(path) if path else project_root() / ".mcp.json"
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    servers: list[MCPServerConfig] = []
    for name, entry in (payload.get("servers") or {}).items():
        if not isinstance(entry, dict):
            continue
        command = str(entry.get("command", "")).replace("${python}", sys.executable)
        args = tuple(
            str(item).replace("${root}", str(project_root())) for item in (entry.get("args") or ())
        )
        servers.append(
            MCPServerConfig(
                name=str(name),
                command=command or sys.executable,
                args=args,
                read_only=bool(entry.get("read_only", True)),
                description=str(entry.get("description", "")),
                env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
            )
        )
    return servers


def _text_of(result) -> str:
    """把 MCP 的工具返回结果压平成纯文本。

    参数：
        result: CallToolResult。
    返回：
        文本内容。
    """
    pieces: list[str] = []
    for item in getattr(result, "content", None) or ():
        text = getattr(item, "text", None)
        if text:
            pieces.append(str(text))
    if not pieces and getattr(result, "structuredContent", None):
        pieces.append(json.dumps(result.structuredContent, ensure_ascii=False))
    return "\n".join(pieces).strip()


async def _list_tools(config: MCPServerConfig) -> list[MCPTool]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    parameters = StdioServerParameters(
        command=config.command,
        args=list(config.args),
        env=config.env or None,
    )
    tools: list[MCPTool] = []
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            for tool in listed.tools:
                tools.append(
                    MCPTool(
                        server=config.name,
                        name=str(tool.name),
                        description=str(tool.description or ""),
                        read_only=config.read_only,
                        schema=getattr(tool, "inputSchema", {}) or {},
                    )
                )
    return tools


async def _call_tool(config: MCPServerConfig, tool: str, arguments: dict) -> str:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    parameters = StdioServerParameters(
        command=config.command,
        args=list(config.args),
        env=config.env or None,
    )
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool, arguments)
            return _text_of(result)


def discover(configs: list[MCPServerConfig] | None = None) -> list[MCPTool]:
    """列出所有已配置服务器提供的工具，连不上的服务器直接跳过。

    参数：
        configs: 服务器配置列表。
    返回：
        MCPTool 列表。
    """
    tools: list[MCPTool] = []
    for config in configs if configs is not None else load_config():
        try:
            tools.extend(asyncio.run(_list_tools(config)))
        except Exception:
            continue
    return tools


def call_tool(tool: MCPTool, arguments: dict, *, timeout: float = 20.0) -> str:
    """调用一个工具；生成子进程之前先按只读策略判定。

    参数：
        tool: 要调用的工具。
        arguments: 参数。
        timeout: 超时秒数。
    返回：
        工具输出的文本；被策略拒绝时返回拒绝说明。
    """
    if not tool.allowed():
        return f"拒绝调用：{tool.name} 看起来会修改数据，当前服务只允许只读操作。"
    configs = {config.name: config for config in load_config()}
    config = configs.get(tool.server)
    if config is None:
        return f"服务 {tool.server} 未在 .mcp.json 中配置。"

    async def runner() -> str:
        return await _call_tool(config, tool.name, arguments)

    return asyncio.run(asyncio.wait_for(runner(), timeout=timeout))


def describe_tools(tools: list[MCPTool], limit: int = 6) -> str:
    if not tools:
        return ""
    parts = [f"{tool.name}（{tool.description}）" for tool in tools[:limit]]
    return "；".join(parts)


TOOL_HINTS: dict[str, tuple[str, ...]] = {
    "list_data_files": ("目录", "文件夹", "有哪些文件", "列一下", "文件列表"),
    "read_csv_head": ("前几行", "读一下", "表头", "首行", "sample"),
    "fx_rate": ("汇率", "折算", "换算", "美元", "欧元", "usd", "eur", "brl"),
}


def guess_tool(question: str, tools: list[MCPTool]) -> str:
    """模型只给了意图、没给工具名时的兜底选择。

    参数：
        question: 用户原话。
        tools: 当前可用工具。
    返回：
        工具名；猜不到时返回空字符串。
    """
    lowered = question.casefold()
    available = {tool.name for tool in tools}
    for name, hints in TOOL_HINTS.items():
        if name in available and any(hint.casefold() in lowered for hint in hints):
            return name
    return ""


_CACHE: dict[str, tuple[float, list[MCPTool]]] = {}


def available_tools(ttl: float = 300.0) -> list[MCPTool]:
    """带缓存的工具发现；每个服务器都要起子进程，不能每次都做。

    参数：
        ttl: 缓存有效期（秒）。
    返回：
        MCPTool 列表。
    """
    import time

    configs = load_config()
    if not configs:
        return []
    cached = _CACHE.get("tools")
    now = time.monotonic()
    if cached is not None and now - cached[0] < ttl:
        return cached[1]
    tools = discover(configs)
    _CACHE["tools"] = (now, tools)
    return tools
