"""Restricted pandas execution for open-ended statistics.

This is a *controlled* execution path, not a security boundary. AST filtering
plus a subprocess deadline stops accidents and casual abuse (importing ``os``,
reading ``.env``, infinite loops); it is not a jail against a determined
adversary. The plan and the README must say so plainly, and the analyst always
prefers the deterministic functions when they can answer the question.
"""

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_CODE = 4_000
DEFAULT_TIMEOUT = 6.0
MAX_ROWS_OUT = 200
ALLOWED_IMPORTS = {"pandas", "numpy", "math", "statistics"}
BANNED_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "input", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help",
    "memoryview", "object", "type", "super",
}
BANNED_ATTRIBUTES = {
    "system", "popen", "spawn", "fork", "remove", "unlink", "rmdir", "mkdir",
    "to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql", "read_csv",
    "read_excel", "read_pickle", "savefig", "write_text", "write_bytes", "dumps",
}


class SandboxError(RuntimeError):
    """The code was rejected, crashed or ran too long."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class SandboxOutput:
    kind: str                       # frame | series | scalar | none
    columns: tuple[str, ...] = ()
    rows: tuple[tuple, ...] = ()
    scalar: Any = None
    elapsed_ms: int = 0


RUNNER = r'''
import json
import sys

payload = json.load(sys.stdin)

import math
import statistics

import numpy as np
import pandas as pd

frame = pd.DataFrame(payload["rows"], columns=payload["columns"])
SAFE = {}
for name in ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len",
             "list", "max", "min", "range", "round", "set", "sorted", "str", "sum",
             "tuple", "zip"):
    SAFE[name] = __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
scope = {"df": frame, "pd": pd, "np": np, "math": math, "statistics": statistics,
         "__builtins__": SAFE}

exec(compile(payload["code"], "<analysis>", "exec"), scope)
value = scope.get("result")


def clean(item):
    if item is None:
        return None
    if isinstance(item, (np.integer,)):
        return int(item)
    if isinstance(item, (np.floating,)):
        return float(item)
    if isinstance(item, (np.bool_,)):
        return bool(item)
    if isinstance(item, (int, float, bool, str)):
        return item
    if isinstance(item, (pd.Timestamp,)):
        return item.isoformat()
    return str(item)


if isinstance(value, pd.DataFrame):
    head = value.head(200)
    out = {"kind": "frame", "columns": [str(c) for c in head.columns],
           "rows": [[clean(v) for v in row] for row in head.itertuples(index=False, name=None)]}
elif isinstance(value, pd.Series):
    out = {"kind": "series", "columns": [str(value.index.name or "index"), str(value.name or "value")],
           "rows": [[clean(i), clean(v)] for i, v in value.head(200).items()]}
elif value is None:
    out = {"kind": "none"}
else:
    out = {"kind": "scalar", "value": clean(value)}

sys.stdout.write(json.dumps(out, ensure_ascii=False, default=str))
'''


def check_code(code: str) -> str:
    """Static pre-flight. Raises :class:`SandboxError` on anything suspicious."""
    if not isinstance(code, str) or not code.strip():
        raise SandboxError("empty", "分析代码为空。")
    if len(code) > MAX_CODE:
        raise SandboxError("too_long", "分析代码超过长度上限。")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxError("syntax", f"分析代码语法错误：{exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise SandboxError("import", f"不允许导入 {alias.name}。")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                raise SandboxError("import", f"不允许导入 {node.module}。")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise SandboxError("name", f"不允许使用 {node.id}。")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxError("attribute", f"不允许访问 {node.attr}。")
            if node.attr in BANNED_ATTRIBUTES:
                raise SandboxError("attribute", f"不允许调用 {node.attr}。")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_NAMES:
                raise SandboxError("call", f"不允许调用 {node.func.id}。")
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal)):
            raise SandboxError("unsupported", "分析代码结构不受支持。")
        elif isinstance(node, ast.While):
            raise SandboxError("loop", "分析代码不能使用 while 循环。")
    return code


def _child_env() -> dict:
    env = {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("SYSTEMROOT", "PATH", "TEMP", "TMP"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def run_restricted_pandas(
    code: str,
    columns,
    rows,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> SandboxOutput:
    """Execute validated code in a child process and return its ``result``."""
    check_code(code)
    payload = {
        "code": code,
        "columns": [str(column) for column in columns],
        "rows": [list(row) for row in rows],
    }
    with tempfile.TemporaryDirectory(prefix="bi-analyst-") as scratch:
        try:
            completed = subprocess.run(
                [sys.executable, "-c", RUNNER],
                input=json.dumps(payload, ensure_ascii=False, default=str),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
                env=_child_env(),
                cwd=scratch,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxError("timeout", f"分析代码执行超过 {timeout:g} 秒，已终止。") from exc
        except OSError as exc:
            raise SandboxError("spawn", f"无法启动分析进程：{exc}") from exc

    if completed.returncode != 0:
        detail = (completed.stderr or "").strip().splitlines()
        message = detail[-1] if detail else "未知错误"
        raise SandboxError("runtime", f"分析代码执行失败：{message}")

    try:
        output = json.loads(completed.stdout)
    except (TypeError, ValueError) as exc:
        raise SandboxError("output", "分析结果无法解析。") from exc

    kind = output.get("kind", "none")
    return SandboxOutput(
        kind=kind,
        columns=tuple(output.get("columns") or ()),
        rows=tuple(tuple(row) for row in (output.get("rows") or ())),
        scalar=output.get("value"),
    )


def prompt_for_code(question: str, columns, sample_rows, *, previous_error: str = "") -> str:
    retry = ""
    if previous_error:
        retry = (
            "\nThe previous code failed. Fix it.\n"
            f"Error: {json.dumps(previous_error, ensure_ascii=False)}\n"
        )
    return (
        "Write Python that answers the question using the pandas DataFrame named `df`.\n"
        "Rules: no imports except pandas, numpy, math and statistics; no file or network access; "
        "no while loops; never call open/exec/eval. Assign the final answer to a variable named "
        "`result` (a DataFrame, a Series or a single number).\n"
        'Return exactly one JSON object: {"code": "<python>", "rationale": "<short Chinese reason>"}.\n'
        f"{retry}"
        f"DataFrame columns: {json.dumps([str(column) for column in columns], ensure_ascii=False)}\n"
        f"First rows: {json.dumps(sample_rows, ensure_ascii=False, default=str)}\n"
        f"Question as JSON string: {json.dumps(question, ensure_ascii=False)}"
    )


def result_to_rows(output: SandboxOutput) -> tuple[tuple[str, ...], tuple[tuple, ...], str]:
    """Normalise sandbox output into ``(columns, rows, summary)``.

    The summary is generated here, not by the model, so every number in it is a
    computed value that verification can trace.
    """
    from bi_agent.tools.analytics import fmt

    if output.kind in {"frame", "series"}:
        rows = tuple(tuple(row) for row in output.rows)
        return output.columns, rows, f"自定义分析返回 {len(rows)} 行结果。"
    if output.kind == "scalar":
        return ("结果",), ((output.scalar,),), f"自定义分析结果为 {fmt(output.scalar)}。"
    return (), (), "自定义分析没有返回结果。"


def read_output(data: Any) -> SandboxOutput:
    """Helper for tests that want to reuse the runner's JSON contract."""
    return SandboxOutput(
        kind=data.get("kind", "none"),
        columns=tuple(data.get("columns") or ()),
        rows=tuple(tuple(row) for row in (data.get("rows") or ())),
        scalar=data.get("value"),
    )
