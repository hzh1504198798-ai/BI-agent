from dataclasses import dataclass, field
from datetime import date
from typing import Literal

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
