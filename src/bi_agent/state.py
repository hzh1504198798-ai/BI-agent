from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator


class QueryPlan(BaseModel):
    intent: Literal["query", "compare", "overview", "explain", "advise", "clarify", "reject"]
    metric: Literal["sales", "orders", "aov", "payments"] | None = None
    start_month: str | None = None
    end_month: str | None = None
    dimension: Literal["total", "month", "state", "category"] = "total"
    state: str | None = Field(default=None, min_length=1, max_length=80)
    limit: int = Field(default=20, ge=1, le=100)
    comparison: Literal["previous_month", "previous_year"] = "previous_month"

    @field_validator("start_month", "end_month")
    @classmethod
    def validate_month(cls, value: str | None) -> str | None:
        if value is not None:
            parsed = date.fromisoformat(value + "-01")
            if parsed.year < 1900 or parsed.year >= 9999 or len(value) != 7:
                raise ValueError("Use a supported YYYY-MM month.")
        return value


def shift_month(month: str, delta: int) -> str:
    year, number = map(int, month.split("-"))
    target_year, target_month = divmod(year * 12 + number - 1 + delta, 12)
    return f"{target_year:04}-{target_month + 1:02}"


@dataclass(frozen=True)
class Evidence:
    sql: str
    params: tuple


@dataclass(frozen=True)
class ReportRow:
    label: str
    value: str


@dataclass(frozen=True)
class MonthlyChange:
    month: str
    value: str
    delta: str | None = None
    percent: str | None = None
    order_count: int | None = None
    aov: str | None = None
    factors: dict[str, str] | None = None


@dataclass(frozen=True)
class AdviceCard:
    id: str
    title: str
    source: str
    use_when: str
    steps: tuple[str, ...]
    measure: str


@dataclass
class AgentResponse:
    status: Literal["ok", "clarify", "no_data", "rejected", "error"]
    message: str
    trace_id: str
    evidence: list[Evidence] = field(default_factory=list)
    rows: list[ReportRow] = field(default_factory=list)
    metric: str | None = None
    period: tuple[str, str] | None = None
    analysis: dict | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    monthly_changes: list[MonthlyChange] = field(default_factory=list)
    scope_note: str | None = None
    advice: list[AdviceCard] = field(default_factory=list)
    sales_period_factors: dict[str, str] | None = None
    is_explanation: bool = False
    reference_trace_id: str | None = None
    query_plan: dict | None = None
    currency: str = "BRL"
    source_type: str = "olist"
    definition: str | None = None


# --------------------------------------------------------------------------
# Universal workspace contracts (ingestion, retrieval, multi-agent states)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnProfile:
    """One column of an ingested table, described well enough to plan SQL."""

    name: str
    declared_type: str              # INTEGER | REAL | TEXT
    logical_type: str               # integer | number | date | identifier | text
    null_rate: float
    distinct_count: int
    samples: tuple[str, ...] = ()
    minimum: str | None = None
    maximum: str | None = None


@dataclass(frozen=True)
class TableProfile:
    """A profiled table inside one workspace database."""

    table_name: str
    source: str
    row_count: int
    columns: tuple[ColumnProfile, ...]
    original_name: str | None = None
    join_hints: tuple[str, ...] = ()


@dataclass(frozen=True)
class JoinHint:
    """A candidate association inferred from a shared identifier column."""

    left_table: str
    left_column: str
    right_table: str
    right_column: str
    reason: str


@dataclass(frozen=True)
class DocPassage:
    """A retrievable slice of a business document."""

    doc_id: str
    source: str
    location: str
    text: str


@dataclass(frozen=True)
class RagTableHit:
    table_name: str
    source: str
    score: float
    profile: TableProfile | None = None


@dataclass(frozen=True)
class RagDocHit:
    doc_id: str
    source: str
    location: str
    text: str
    score: float


@dataclass(frozen=True)
class RagContext:
    """Retrieved ground truth handed to the agents.

    ``tables`` and ``docs`` carry only references and short text so the value
    stays serialisable and small; bulk rows never travel inside the graph state.
    """

    tables: tuple[RagTableHit, ...] = ()
    docs: tuple[RagDocHit, ...] = ()
    embedder: str = "local"
    degraded: bool = False
    note: str | None = None

    def table_names(self) -> list[str]:
        return [hit.table_name for hit in self.tables]

    def render(self, *, max_chars: int = 3000) -> str:
        """Compact prompt-ready text. Deterministic and truncated by budget."""
        blocks: list[str] = []
        if self.tables:
            lines = ["匹配到的数据表："]
            for hit in self.tables:
                lines.extend(_render_table(hit))
            blocks.append("\n".join(lines))
        if self.docs:
            lines = ["匹配到的业务文档："]
            for hit in self.docs:
                lines.append(f"[{hit.doc_id}] {hit.source} · {hit.location}")
                lines.append(hit.text.strip())
            blocks.append("\n".join(lines))
        text = "\n\n".join(blocks)
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 20].rstrip() + "\n…（已截断）"


def _render_table(hit: RagTableHit, *, max_columns: int = 24) -> list[str]:
    profile = hit.profile
    title = f"- {hit.table_name}（来源 {hit.source}"
    if profile is not None:
        title += f"，{profile.row_count:,} 行"
    title += "）"
    lines = [title]
    if profile is None:
        return lines
    shown = profile.columns[:max_columns]
    for column in shown:
        detail = f"  · {column.name} {column.logical_type}"
        if column.null_rate:
            detail += f"，空值 {column.null_rate:.0%}"
        if column.minimum is not None and column.maximum is not None:
            detail += f"，范围 {column.minimum}~{column.maximum}"
        if column.samples and column.logical_type in {"text", "identifier"}:
            detail += "，样例 " + "、".join(str(value) for value in column.samples[:4])
        lines.append(detail)
    if len(profile.columns) > len(shown):
        lines.append(f"  · …其余 {len(profile.columns) - len(shown)} 列")
    for hint in profile.join_hints[:4]:
        lines.append(f"  · 候选关联 {hint}")
    return lines


@dataclass(frozen=True)
class QueryResult:
    """Tabular result of one read-only query. Rows stay tuples, not DataFrames."""

    columns: tuple[str, ...]
    rows: tuple[tuple, ...]
    row_count: int
    sql: str = ""
    params: tuple = ()
    truncated: bool = False
    elapsed_ms: int = 0

    def as_dicts(self) -> list[dict]:
        return [dict(zip(self.columns, row)) for row in self.rows]


@dataclass(frozen=True)
class AnalysisResult:
    """Outcome of the analyst subgraph, including number verification."""

    kind: str                                   # trend | attribution | contribution | custom | table
    summary: str
    columns: tuple[str, ...] = ()
    rows: tuple[tuple, ...] = ()
    metrics: dict[str, str] = field(default_factory=dict)
    verification: dict[str, bool] = field(default_factory=dict)
    chart_spec: dict | None = None
    route: str = "deterministic"                # deterministic | sandbox
    measure: str = ""


class GlobalState(TypedDict, total=False):
    """Shared contract across agents.

    Only references, decisions and small summaries live here. Retrieved rows are
    capped tuples so the state stays serialisable and cheap to copy.
    """

    trace_id: str
    workspace_id: str
    user_query: str
    latest_query: str
    intent: str
    plan: list[str]
    next_agent: str
    rag_context: RagContext
    sql_query: str
    sql_params: tuple
    query_result: QueryResult
    analysis_result: AnalysisResult
    chart_spec: dict[str, Any]
    final_answer: str
    status: str
    errors: list[str]
    steps: list[dict[str, Any]]
    sql_attempts: int
    analysis_route: str
    reference: Any
    answer_rows: tuple[tuple, ...]
    answer_columns: tuple[str, ...]
    evidence_notes: list[str]

