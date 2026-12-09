"""Deterministic analytics and Plotly charting for arbitrary result sets.

The analyst prefers these functions over generated code: they are pure, fast and
provable. Every headline number the summary mentions is produced by the same
formatter, so the verification step can match them back exactly.
"""

import re
from dataclasses import dataclass, field
from decimal import Decimal

import pandas as pd
import plotly.graph_objects as go

from bi_agent.analysis import compare_periods

TOTAL = "#5279ec"
POSITIVE = "#217d63"
NEGATIVE = "#cf5266"
TEXT = "#17233c"
MUTED = "#52617b"
GRID = "#e8edf7"
FONT = "Inter, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"

MONTH = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")
DATE_LIKE = re.compile(r"\d{4}-\d{2}(?:-\d{2})?")
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")
MAX_CHART_POINTS = 24
MAX_TABLE_ROWS = 200
MEASURE_HINTS = ("amount", "total", "sum", "sales", "revenue", "cost", "budget", "salary", "金额", "合计", "销售", "成本", "预算")


@dataclass(frozen=True)
class AnalysisBundle:
    """Everything the analyst produces before charting."""

    kind: str                                  # trend | contribution | table
    summary: str
    columns: tuple[str, ...] = ()
    rows: tuple[tuple, ...] = ()
    metrics: dict[str, str] = field(default_factory=dict)
    verification: dict[str, bool] = field(default_factory=dict)
    chart_kind: str = ""
    chart_labels: tuple[str, ...] = ()
    chart_values: tuple[float, ...] = ()
    chart_title: str = ""


# ---------------------------------------------------------------- formatting


def fmt(value) -> str:
    """Stable, human-readable numbers. ``None`` means 'not computable'."""
    if value is None:
        return "不可计算"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN
        return "不可计算"
    rounded = round(number, 6)
    if rounded.is_integer():
        return f"{rounded:,.0f}"
    return f"{rounded:,.2f}"


def fmt_percent(value: float | None) -> str:
    if value is None:
        return "不可计算"
    return f"{round(float(value), 4):+.2f}%"


def to_frame(columns, rows) -> pd.DataFrame:
    """Build a frame from a query result without pandas type guessing."""
    frame = pd.DataFrame(list(rows), columns=list(columns))
    for column in frame.columns:
        if frame[column].dtype == object:
            converted = pd.to_numeric(frame[column], errors="coerce")
            if converted.notna().sum() == frame[column].notna().sum() and converted.notna().any():
                frame[column] = converted
    return frame


def numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column]) and frame[column].notna().any()
    ]


def value_column(frame: pd.DataFrame) -> str | None:
    candidates = numeric_columns(frame)
    if not candidates:
        return None
    for column in candidates:
        lowered = str(column).casefold()
        if any(hint in lowered for hint in MEASURE_HINTS):
            return column
    return candidates[0]


def time_column(frame: pd.DataFrame) -> str | None:
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            continue
        values = frame[column].dropna().astype(str)
        if len(values) and values.str.match(MONTH).all():
            return column
    return None


def dimension_column(frame: pd.DataFrame, value_col: str | None) -> str | None:
    best = None
    for column in frame.columns:
        if column == value_col or pd.api.types.is_numeric_dtype(frame[column]):
            continue
        values = frame[column].dropna().astype(str)
        unique = values.unique()
        if 2 <= len(unique) <= 60 and len(unique) <= len(values):
            if best is None or len(unique) < len(frame[best].dropna().unique()):
                best = column
    return best


# ------------------------------------------------------------------ maths


def compute_change(previous, current) -> dict:
    """Percentage change with an honest zero-denominator answer."""
    return compare_periods(previous, current)


def compare_contributions(previous: dict[str, float], current: dict[str, float]) -> list[dict]:
    """Two-period group alignment: missing groups count as zero."""
    labels = set(previous) | set(current)
    rows = []
    total_delta = sum(current.values()) - sum(previous.values())
    for label in labels:
        old = float(previous.get(label, 0) or 0)
        new = float(current.get(label, 0) or 0)
        delta = new - old
        rows.append(
            {
                "label": str(label),
                "previous": old,
                "current": new,
                "delta": delta,
                "share": (delta / total_delta) if total_delta else None,
            }
        )
    rows.sort(key=lambda row: (row["delta"], row["label"]))
    return rows


def build_trend(frame: pd.DataFrame, time_col: str, value_col: str) -> list[dict]:
    series = (
        frame[[time_col, value_col]]
        .dropna(subset=[time_col])
        .assign(**{time_col: lambda data: data[time_col].astype(str)})
        .sort_values(time_col)
    )
    grouped = series.groupby(time_col, as_index=False)[value_col].sum()
    points = []
    previous = None
    for _, row in grouped.iterrows():
        value = float(row[value_col])
        change = compute_change(previous, value) if previous is not None else {"delta": None, "percent": None}
        points.append(
            {
                "label": str(row[time_col]),
                "value": value,
                "delta": float(change["delta"]) if change["delta"] is not None else None,
                "percent": float(change["percent"]) if change["percent"] is not None else None,
            }
        )
        previous = value
    return points


# ------------------------------------------------------------- verification


def verify_numbers(summary: str, allowed_values) -> dict:
    """Every number in the prose must trace back to a computed value.

    Comparison is numeric (rounded to display precision), so ``260`` and
    ``260.00`` match while a fabricated value never does. Dates are removed
    first so ``2024-01`` is not mistaken for a metric.
    """
    allowed: list[float] = []
    for value in allowed_values:
        if value is None or isinstance(value, bool):
            continue
        try:
            allowed.append(float(value))
        except (TypeError, ValueError):
            continue
    stripped = DATE_LIKE.sub(" ", summary)
    tokens = set(NUMBER.findall(stripped))

    def matches(token: str) -> bool:
        try:
            number = float(token.replace(",", ""))
        except ValueError:
            return False
        return any(round(number, 2) == round(value, 2) for value in allowed)

    unmatched = sorted(token for token in tokens if not matches(token))
    return {"checked": len(tokens), "unmatched": unmatched, "ok": not unmatched}


# ------------------------------------------------------------------ analyse


def _period_label(question: str) -> str:
    if "同比" in question:
        return "同比"
    if "环比" in question or "较上" in question or "比上" in question:
        return "环比"
    return "较上一期"


def analyse(frame: pd.DataFrame, question: str = "") -> AnalysisBundle:
    """Choose the deterministic view that fits the result's shape."""
    if frame.empty:
        return AnalysisBundle("table", "查询没有返回数据。", verification={"ok": True, "checked": 0, "unmatched": []})

    value_col = value_column(frame)
    time_col = time_column(frame)
    if value_col is None:
        rows = tuple(tuple(row) for row in frame.head(MAX_TABLE_ROWS).itertuples(index=False))
        return AnalysisBundle(
            "table",
            f"查询返回 {len(frame):,} 行、{len(frame.columns)} 列，没有可直接汇总的数值列。",
            columns=tuple(str(column) for column in frame.columns),
            rows=rows,
            verification={"ok": True, "checked": 0, "unmatched": []},
        )

    if time_col is not None and len(frame) >= 2:
        return _trend_bundle(frame, time_col, value_col, question)

    dimension = dimension_column(frame, value_col)
    if dimension is not None and 2 <= len(frame) <= 60:
        return _contribution_bundle(frame, dimension, value_col)

    return _table_bundle(frame, value_col, question)


def _trend_bundle(frame: pd.DataFrame, time_col: str, value_col: str, question: str) -> AnalysisBundle:
    points = build_trend(frame, time_col, value_col)
    values = [point["value"] for point in points]
    total = sum(values)
    first, last = points[0], points[-1]
    overall = compute_change(first["value"], last["value"])
    label = _period_label(question)
    highest = max(points, key=lambda point: point["value"])
    lowest = min(points, key=lambda point: point["value"])

    lines = [
        f"覆盖 {first['label']} 至 {last['label']} 共 {len(points)} 个周期，累计 {fmt(total)}。",
        f"最高为 {highest['label']}（{fmt(highest['value'])}），最低为 {lowest['label']}（{fmt(lowest['value'])}）。",
    ]
    if len(points) == 2:
        lines.append(
            f"{last['label']} 较 {first['label']} 变化 {fmt(overall['delta'])}（{fmt_percent(overall['percent'])}）。"
        )
    else:
        moves = [point for point in points if point["delta"] is not None]
        if moves:
            biggest = max(moves, key=lambda point: abs(point["delta"]))
            lines.append(
                f"最大单期变动出现在 {biggest['label']}（{fmt(biggest['delta'])}，{fmt_percent(biggest['percent'])}）。"
            )
        lines.append(f"末月较首月变化 {fmt(overall['delta'])}（{fmt_percent(overall['percent'])}）。")

    rows = tuple(
        (
            point["label"],
            fmt(point["value"]),
            "—" if point["delta"] is None else fmt(point["delta"]),
            "—" if point["percent"] is None else fmt_percent(point["percent"]),
        )
        for point in points
    )
    allowed = values + [total, overall["delta"], overall["percent"], len(points)]
    allowed += [point["delta"] for point in points if point["delta"] is not None]
    allowed += [point["percent"] for point in points if point["percent"] is not None]
    summary = " ".join(lines)
    return AnalysisBundle(
        "trend",
        summary,
        columns=("周期", "结果", "变化", label),
        rows=rows,
        metrics={
            "合计": fmt(total),
            "最高": f"{highest['label']} · {fmt(highest['value'])}",
            "最低": f"{lowest['label']} · {fmt(lowest['value'])}",
            "首末变化": fmt_percent(overall["percent"]),
        },
        verification=verify_numbers(summary, [value for value in allowed if value is not None]),
        chart_kind="line",
        chart_labels=tuple(point["label"] for point in points),
        chart_values=tuple(point["value"] for point in points),
        chart_title=f"{value_col} 趋势",
    )


def _contribution_bundle(frame: pd.DataFrame, dimension: str, value_col: str) -> AnalysisBundle:
    totals = (
        frame.groupby(dimension, dropna=False)[value_col]
        .sum()
        .sort_values(ascending=False)
    )
    total = float(totals.sum())
    shown = totals.head(MAX_CHART_POINTS)
    rows = tuple(
        (str(label), fmt(float(value)), f"{float(value) / total:.2%}" if total else "不可计算")
        for label, value in shown.items()
    )
    top_label = str(shown.index[0])
    top_value = float(shown.iloc[0])
    share = (top_value / total) if total else None
    lines = [f"共 {len(totals):,} 组，合计 {fmt(total)}。", f"最高为 {top_label}（{fmt(top_value)}）。"]
    if share is not None:
        lines.append(f"占比 {share * 100:.2f}%。")
    if len(totals) > 1:
        second = float(shown.iloc[1])
        lines.append(f"次高为 {shown.index[1]}（{fmt(second)}），两者相差 {fmt(top_value - second)}。")

    summary = " ".join(lines)
    allowed = [total, top_value, share * 100 if share is not None else None, len(totals), len(shown)]
    allowed += [float(value) for value in shown.values]
    if len(totals) > 1:
        allowed.append(top_value - float(shown.iloc[1]))
    return AnalysisBundle(
        "contribution",
        summary,
        columns=(dimension, "合计", "占比"),
        rows=rows,
        metrics={"合计": fmt(total), "组数": f"{len(totals):,}", "最高": f"{top_label} · {fmt(top_value)}"},
        verification=verify_numbers(summary, [value for value in allowed if value is not None]),
        chart_kind="bar",
        chart_labels=tuple(str(label) for label in shown.index),
        chart_values=tuple(float(value) for value in shown.values),
        chart_title=f"{dimension} 对比",
    )


def _table_bundle(frame: pd.DataFrame, value_col: str, question: str = "") -> AnalysisBundle:
    values = [float(value) for value in frame[value_col].dropna()]
    total = sum(values)
    label_col = next(
        (column for column in frame.columns if not pd.api.types.is_numeric_dtype(frame[column])), None
    )
    if len(values) == 1:
        # A single scalar is the whole answer: name the row when there is one, and
        # never print the SQL alias, which reads like internal state.
        prefix = ""
        if label_col is not None and len(frame) == 1:
            prefix = f"「{frame.iloc[0][label_col]}」"
        summary = f"{prefix}结果为 {fmt(values[0])}。"
        allowed = values
        source = "结果"
        shown_columns = tuple(str(column) for column in frame.columns)
        shown_rows = tuple(
            tuple(str(value) for value in row) for row in frame.head(MAX_TABLE_ROWS).itertuples(index=False)
        )
        return AnalysisBundle(
            "table",
            summary,
            columns=shown_columns,
            rows=shown_rows,
            metrics={source: fmt(values[0])},
            verification=verify_numbers(summary, allowed),
            chart_kind="",
            chart_title="",
        )

    summary = f"查询返回 {len(frame):,} 行，{value_col} 合计 {fmt(total)}，平均 {fmt(total / len(values))}。"
    allowed = values + [total, total / len(values), len(frame), len(values)]
    rows = tuple(
        tuple(str(value) for value in row) for row in frame.head(MAX_TABLE_ROWS).itertuples(index=False)
    )
    return AnalysisBundle(
        "table",
        summary,
        columns=tuple(str(column) for column in frame.columns),
        rows=rows,
        metrics={value_col: fmt(total) if len(values) > 1 else fmt(values[0])},
        verification=verify_numbers(summary, allowed),
        chart_kind="",
        chart_title="",
    )


# ------------------------------------------------------------------- charts


def _style(figure: go.Figure, height: int = 300) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=MUTED, size=12),
        title=dict(font=dict(family=FONT, color=TEXT, size=14), x=0, xanchor="left"),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, tickcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickcolor=GRID)
    return figure


def generate_plotly_chart(chart_kind: str, labels, values, *, title: str = "") -> dict | None:
    """Build a themed Plotly figure spec; ``None`` when there is nothing to draw."""
    labels = [str(label) for label in labels]
    values = [float(value) for value in values]
    if not labels or not values:
        return None
    if chart_kind == "line":
        figure = go.Figure(
            go.Scatter(
                x=labels, y=values, mode="lines+markers",
                line=dict(color=TOTAL, width=2.4),
                marker=dict(color=TOTAL, size=6),
                hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>",
            )
        )
        figure.update_xaxes(type="category", tickangle=0 if len(labels) <= 12 else -30)
        _style(figure, 300)
    elif chart_kind == "bar":
        ordered = sorted(zip(labels, values), key=lambda pair: pair[1], reverse=True)[:MAX_CHART_POINTS]
        labels = [pair[0] for pair in ordered]
        values = [pair[1] for pair in ordered]
        colors = [NEGATIVE if value < 0 else TOTAL for value in values]
        figure = go.Figure(
            go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                   hovertemplate="%{y}<br>%{x:,.2f}<extra></extra>")
        )
        figure.update_yaxes(autorange="reversed")
        _style(figure, max(180, 26 * len(labels) + 70))
    elif chart_kind == "delta":
        colors = [NEGATIVE if value < 0 else POSITIVE for value in values]
        figure = go.Figure(
            go.Bar(x=labels, y=values, marker_color=colors, hovertemplate="%{x}<br>%{y:+,.2f}<extra></extra>")
        )
        figure.update_xaxes(tickangle=0 if len(labels) <= 12 else -30)
        _style(figure, 280)
    else:
        return None
    figure.update_layout(title=dict(text=title))
    return figure.to_plotly_json()


def to_decimal(value) -> Decimal:
    return Decimal(str(value))
