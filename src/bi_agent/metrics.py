import json
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path

from bi_agent.state import Evidence, QueryPlan, shift_month


KNOWLEDGE = Path(__file__).with_name("knowledge")


@lru_cache
def metric_catalog() -> dict:
    return json.loads((KNOWLEDGE / "metrics.json").read_text(encoding="utf-8"))


def retrieve_context(question: str, *, fallback: bool = True) -> dict:
    metrics = metric_catalog()["metrics"]
    question = question.casefold()
    matches = {
        name: entry for name, entry in metrics.items()
        if any(alias.casefold() in question for alias in entry["aliases"])
    }
    return metrics if fallback and not matches else matches


def resolve_metric(metric: str) -> dict:
    return metric_catalog()["metrics"][metric]


def supported_dimension(plan: QueryPlan) -> bool:
    return plan.dimension == "total" or plan.dimension in resolve_metric(plan.metric)["dimensions"]


def generate_sql(plan: QueryPlan, *, use_order_view: bool = False) -> Evidence:
    """Compile a validated business plan into parameterized SQLite SQL."""
    item_grain = plan.metric != "payments" and not use_order_view
    view = "bi_items" if item_grain else "bi_orders"
    label = {
        "total": "'全部'",
        "month": "substr(purchased_at, 1, 7)",
        "category": "category",
        "state": "state",
    }[plan.dimension]
    count = "COUNT(DISTINCT order_id)" if item_grain else "COUNT(*)"
    payment = ", SUM(payment_cents) AS payment_cents" if plan.metric == "payments" else ""
    sql = (
        f"SELECT {label} AS label, SUM(sales_cents) AS sales_cents, "
        f"{count} AS order_count{payment} FROM {view} "
        "WHERE purchased_at >= ? AND purchased_at < ?"
    )
    params = (f"{plan.start_month}-01", f"{shift_month(plan.end_month or plan.start_month, 1)}-01")
    if plan.state:
        sql += " AND state = ?"
        params += (plan.state,)
    if plan.dimension != "total":
        sql += f" GROUP BY {label} ORDER BY {label}"
    return Evidence(sql, params)


def format_money(cents: int | Decimal) -> str:
    amount = (Decimal(cents) / 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{amount:.2f}"


def result_value(metric: str, row: dict) -> Decimal | int | None:
    if metric == "orders":
        return row["order_count"]
    if metric == "sales":
        return row["sales_cents"]
    if metric == "payments":
        return row["payment_cents"]
    if row["order_count"]:
        return Decimal(row["sales_cents"]) / row["order_count"]
    return None
