"""MCP client: discover and call tools from external servers over stdio.

The point is extension without editing this repository: a server is declared in
`.mcp.json`, its tools are discovered at runtime, and the supervisor may route a
question to one of them. Every tool is gated by a policy so a write-capable tool
cannot quietly bypass the read-only guarantee of the SQL path.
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
        """Write-looking names are refused unless the server is marked read-only."""
        if self.read_only:
            return True
        return not WRITE_NAME_HINTS.search(self.name)


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_config(path: Path | None = None) -> list[MCPServerConfig]:
    """Read `.mcp.json`; a missing or broken file simply disables MCP."""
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
    """Flatten an MCP CallToolResult into plain text."""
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
    """List every tool from every configured server. Unreachable servers are skipped."""
    tools: list[MCPTool] = []
    for config in configs if configs is not None else load_config():
        try:
            tools.extend(asyncio.run(_list_tools(config)))
        except Exception:
            continue
    return tools


def call_tool(tool: MCPTool, arguments: dict, *, timeout: float = 20.0) -> str:
    """Call one tool, enforcing the read-only policy before spawning anything."""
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
    """Deterministic fallback when the planner names an intent but not a tool."""
    lowered = question.casefold()
    available = {tool.name for tool in tools}
    for name, hints in TOOL_HINTS.items():
        if name in available and any(hint.casefold() in lowered for hint in hints):
            return name
    return ""


_CACHE: dict[str, tuple[float, list[MCPTool]]] = {}


def available_tools(ttl: float = 300.0) -> list[MCPTool]:
    """Discovery spawns a subprocess per server, so cache it and skip a missing config."""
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
