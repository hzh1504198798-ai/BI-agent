"""MCP: external tool discovery, the read-only policy, and supervisor routing."""

import pytest

from bi_agent.tools.mcp_client import (
    MCPTool,
    available_tools,
    call_tool,
    describe_tools,
    discover,
    load_config,
)


def test_config_is_read_from_the_repository():
    configs = load_config()
    assert configs, ".mcp.json 应该声明至少一个 server"
    server = configs[0]
    assert server.name == "datasource"
    assert server.read_only is True


def test_discovery_lists_the_demo_tools():
    tools = discover()
    names = {tool.name for tool in tools}
    assert {"list_data_files", "read_csv_head", "fx_rate"} <= names
    assert all(tool.read_only for tool in tools)
    assert "fx_rate" in describe_tools(tools)


def test_a_read_only_tool_can_be_called():
    tool = next(item for item in discover() if item.name == "fx_rate")
    output = call_tool(tool, {"currency": "USD", "amount": 100})
    assert "710.00 CNY" in output
    # The server confines paths to the project directory.
    listing = next(item for item in discover() if item.name == "list_data_files")
    assert "data/samples" in call_tool(listing, {"directory": "data/samples/shop"})


def test_write_looking_tools_are_refused():
    tool = MCPTool(server="datasource", name="delete_file", description="", read_only=False)
    assert tool.allowed() is False
    assert "拒绝调用" in call_tool(tool, {})
    safe = MCPTool(server="datasource", name="list_data_files", description="", read_only=False)
    assert safe.allowed() is True


def test_the_server_refuses_paths_outside_the_project():
    """A traversal attempt must come back as text, never as a file read or a crash."""
    tools = {tool.name: tool for tool in discover()}
    refused = call_tool(tools["read_csv_head"], {"path": "../../etc/passwd"})
    assert "找不到文件" in refused
    assert "root:" not in refused
    blocked = call_tool(tools["list_data_files"], {"directory": "../.."})
    assert "拒绝访问" in blocked


def test_available_tools_are_cached():
    first = available_tools()
    second = available_tools()
    assert first is second  # same list object: discovery did not run twice


def test_the_supervisor_routes_a_question_to_an_external_tool(hr_workspace):
    from bi_agent.agents.supervisor import run_assistant
    from bi_agent.models import ModelResponse

    class MCPModel:
        def __init__(self):
            self.prompts: list[str] = []

        def complete(self, prompt: str) -> ModelResponse:
            self.prompts.append(prompt)
            if prompt.startswith("You are the supervisor"):
                return ModelResponse(
                    payload={"intent": "mcp", "tool": "fx_rate", "arguments": {"currency": "USD", "amount": 10}}
                )
            raise AssertionError(f"unexpected prompt: {prompt[:50]}")

    config, build = hr_workspace
    response = run_assistant(
        "把 10 美元折算成人民币",
        workspace=build.workspace,
        model=MCPModel(),
        workspace_dir=config.workspace_dir,
    )
    assert response.status == "ok"
    assert response.intent == "mcp"
    assert "CNY" in response.answer


def test_the_supervisor_reports_an_unknown_tool(hr_workspace):
    from bi_agent.agents.supervisor import run_assistant
    from bi_agent.models import ModelResponse

    class BadModel:
        def complete(self, prompt: str) -> ModelResponse:
            return ModelResponse(payload={"intent": "mcp", "tool": "no_such_tool", "arguments": {}})

    config, build = hr_workspace
    response = run_assistant(
        "用一下外部工具", workspace=build.workspace, model=BadModel(), workspace_dir=config.workspace_dir
    )
    assert "没有找到外部工具" in response.answer
