"""Analyst + Viz specialist subgraph.

Preferred path: deterministic functions that are cheap, pure and provable.
Fallback path: model-written pandas executed in the restricted sandbox, used
only when the question needs a statistic we did not hardcode. Either way the
numbers are re-checked before the result leaves the subgraph.
"""

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from bi_agent.state import AnalysisResult, QueryResult
from bi_agent.telemetry import record_event
from bi_agent.tools.analytics import (
    AnalysisBundle,
    analyse,
    generate_plotly_chart,
    to_frame,
    verify_numbers,
)
from bi_agent.tools.sandbox import (
    SandboxError,
    prompt_for_code,
    result_to_rows,
    run_restricted_pandas,
)

OPEN_HINTS = re.compile(
    r"相关系数|相关性|分位数|中位数|标准差|方差|分布|回归|基尼|帕累托|去重|自定义|统计量|离散程度|异常值|四分位"
)
MAX_SANDBOX_ATTEMPTS = 2
SAMPLE_ROWS = 5


class Model(Protocol):
    def complete(self, prompt: str) -> Any: ...


class AnalystState(TypedDict, total=False):
    question: str
    trace_id: str
    columns: tuple[str, ...]
    rows: tuple[tuple, ...]
    route: str
    bundle: AnalysisBundle
    chart: dict
    status: str
    error: str
    notes: list[str]


@dataclass(frozen=True)
class AnalystResult:
    status: str                     # ok | error
    analysis: AnalysisResult | None
    route: str                      # deterministic | sandbox
    error: str = ""
    notes: tuple[str, ...] = ()


def _allowed_values(bundle: AnalysisBundle) -> list[float]:
    values: list[float] = list(bundle.chart_values)
    for row in bundle.rows:
        for cell in row:
            if isinstance(cell, (int, float)):
                values.append(float(cell))
    return values


def build_analyst_subgraph(model: Model | None = None, *, trace_path=None):
    """Compile route -> compute|sandbox -> chart -> verify."""

    def route_node(state: AnalystState) -> dict:
        question = state.get("question", "")
        if model is not None and OPEN_HINTS.search(question):
            return {"route": "sandbox"}
        return {"route": "deterministic"}

    def compute_node(state: AnalystState) -> dict:
        started = time.monotonic()
        frame = to_frame(state.get("columns", ()), state.get("rows", ()))
        bundle = analyse(frame, state.get("question", ""))
        record_event(
            trace_path, state.get("trace_id", ""), "analyst_compute", route="deterministic",
            kind=bundle.kind, rows=len(bundle.rows),
            elapsed_ms=round((time.monotonic() - started) * 1000),
        )
        return {"bundle": bundle, "status": "ok", "route": "deterministic"}

    def sandbox_node(state: AnalystState) -> dict:
        question = state.get("question", "")
        columns = list(state.get("columns", ()))
        rows = [list(row) for row in state.get("rows", ())]
        sample = rows[:SAMPLE_ROWS]
        error = ""
        for attempt in range(1, MAX_SANDBOX_ATTEMPTS + 1):
            started = time.monotonic()
            try:
                response = model.complete(prompt_for_code(question, columns, sample, previous_error=error))
                payload = response.payload if isinstance(response.payload, dict) else {}
                code = payload.get("code") or payload.get("python") or ""
                if not code:
                    raise SandboxError("empty", "模型没有返回分析代码。")
                output = run_restricted_pandas(code, columns, rows)
                chart_columns, chart_rows, summary = result_to_rows(output)
                if not chart_rows:
                    raise SandboxError("empty_result", "分析代码没有返回结果。")
                rationale = str(payload.get("rationale") or "").strip()
                values = [
                    float(cell)
                    for row in chart_rows
                    for cell in row
                    if isinstance(cell, (int, float)) and not isinstance(cell, bool)
                ]
                if isinstance(output.scalar, (int, float)) and not isinstance(output.scalar, bool):
                    values.append(float(output.scalar))
                values.append(float(len(chart_rows)))
                metrics = {"结果行数": str(len(chart_rows))}
                if rationale:
                    metrics["方法说明"] = rationale
                bundle = AnalysisBundle(
                    "table",
                    summary,
                    columns=tuple(str(column) for column in chart_columns),
                    rows=tuple(tuple(row) for row in chart_rows),
                    metrics=metrics,
                    verification=verify_numbers(summary, values),
                    chart_kind="",
                )
                record_event(
                    trace_path, state.get("trace_id", ""), "analyst_sandbox", status="ok",
                    attempt=attempt, rows=len(chart_rows),
                    elapsed_ms=round((time.monotonic() - started) * 1000),
                )
                return {"bundle": bundle, "status": "ok", "route": "sandbox"}
            except SandboxError as exc:
                error = exc.message
                record_event(
                    trace_path, state.get("trace_id", ""), "analyst_sandbox", status=exc.code,
                    attempt=attempt, elapsed_ms=round((time.monotonic() - started) * 1000),
                )
            except Exception as exc:  # provider or parsing failure
                error = str(exc)
                record_event(
                    trace_path, state.get("trace_id", ""), "analyst_sandbox", status="model_error", attempt=attempt,
                )
                break

        # Never fail the whole request over an optional path.
        frame = to_frame(state.get("columns", ()), state.get("rows", ()))
        bundle = analyse(frame, question)
        notes = list(state.get("notes", []))
        notes.append(f"自定义分析未完成，已改用确定性统计：{error}")
        record_event(trace_path, state.get("trace_id", ""), "analyst_fallback", error=error)
        return {"bundle": bundle, "status": "ok", "route": "deterministic", "notes": notes}

    def chart_node(state: AnalystState) -> dict:
        bundle: AnalysisBundle = state["bundle"]
        chart = None
        if bundle.chart_kind:
            chart = generate_plotly_chart(
                bundle.chart_kind, bundle.chart_labels, bundle.chart_values, title=bundle.chart_title
            )
        return {"chart": chart}

    def verify_node(state: AnalystState) -> dict:
        bundle: AnalysisBundle = state["bundle"]
        verification = dict(bundle.verification)
        if not verification.get("ok", True):
            notes = list(state.get("notes", []))
            notes.append("摘要中的数字与计算结果不一致，已标注以便复核。")
            record_event(
                trace_path, state.get("trace_id", ""), "analyst_verify",
                status="mismatch", unmatched=verification.get("unmatched", []),
            )
            return {"notes": notes}
        record_event(trace_path, state.get("trace_id", ""), "analyst_verify", status="ok")
        return {}

    def route_after_route(state: AnalystState) -> str:
        return "sandbox" if state.get("route") == "sandbox" else "compute"

    graph = StateGraph(AnalystState)
    graph.add_node("route", route_node)
    graph.add_node("compute", compute_node)
    graph.add_node("sandbox", sandbox_node)
    graph.add_node("chart", chart_node)
    graph.add_node("verify", verify_node)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", route_after_route, ["compute", "sandbox"])
    graph.add_edge("compute", "chart")
    graph.add_edge("sandbox", "chart")
    graph.add_edge("chart", "verify")
    graph.add_edge("verify", END)
    return graph.compile()


def _to_result(state: dict) -> AnalysisResult:
    bundle: AnalysisBundle = state["bundle"]
    return AnalysisResult(
        kind=bundle.kind,
        summary=bundle.summary,
        columns=bundle.columns,
        rows=bundle.rows,
        metrics=dict(bundle.metrics),
        verification=dict(bundle.verification),
        chart_spec=state.get("chart"),
        route=state.get("route", "deterministic"),
        measure=bundle.measure,
    )


def run_analyst(
    question: str,
    *,
    result: QueryResult,
    model: Model | None = None,
    trace_path=None,
    trace_id: str = "",
) -> AnalystResult:
    """Analyse one query result and return a chart-ready analysis."""
    if result is None or not result.rows:
        return AnalystResult("error", None, "deterministic", "没有可供分析的数据。")
    graph = build_analyst_subgraph(model, trace_path=trace_path)
    initial: AnalystState = {
        "question": question,
        "trace_id": trace_id,
        "columns": result.columns,
        "rows": result.rows,
        "notes": [],
    }
    try:
        final = graph.invoke(initial)
    except Exception as exc:
        record_event(trace_path, trace_id, "analyst_failed", error=str(exc))
        return AnalystResult("error", None, "deterministic", str(exc))
    return AnalystResult(
        status=final.get("status", "ok"),
        analysis=_to_result(final),
        route=final.get("route", "deterministic"),
        notes=tuple(final.get("notes", ())),
    )
