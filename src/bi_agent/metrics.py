"""电商 BI 的固定指标目录（历史基线）。

这里的指标口径来自 `knowledge/metrics.json`，是**预先写死**的：销售额、订单量、
客单价、支付金额各有一条固定定义与固定的可拆解维度，因此问答只能覆盖这几种问法。

它与通用工作台不是同一套机制，两者**刻意不合并**：
- 本模块：口径固定、维度固定，问题必须落到目录里的指标上；
- 通用台：`tools/analytics.measure_label` 负责把任意列名翻译成可读指标名，
  口径由 `memory.py` 在第一次取数后冻结（每个数据集可以不同）。

合并会让"任意数据集"重新依赖一张预设词表，从而失去通用性，所以这里只做职责标注。
"""

import json
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path

from bi_agent.state import Evidence, QueryPlan, shift_month


KNOWLEDGE = Path(__file__).with_name("knowledge")


@lru_cache
def metric_catalog() -> dict:
    return json.loads((KNOWLEDGE / "metrics.json").read_text(encoding="utf-8"))


def dataset_currency(profile: dict) -> str:
    return profile.get("currency", metric_catalog()["currency"])


def available_metrics(profile: dict) -> dict:
    metrics = metric_catalog()["metrics"]
    if profile.get("source_type") != "uploaded_orders":
        return metrics
    definitions = {
        "sales": "按映射的订单日期汇总销售额列，纳入导入文件中的全部订单。",
        "orders": "统计导入文件中的订单行数，每行对应一笔订单。",
        "payments": "汇总映射的实付金额列，空值保留为缺失。",
        "aov": metrics["aov"]["definition"],
    }
    return {
        name: {**entry, "definition": definitions[name],
               "dimensions": [dimension for dimension in entry["dimensions"] if dimension in profile["dimensions"]]}
        for name, entry in metrics.items() if name != "payments" or profile["has_payments"]
    }


def retrieve_context(question: str, *, fallback: bool = True, profile: dict | None = None) -> dict:
    metrics = available_metrics(profile or {})
    question = question.casefold()
    matches = {
        name: entry for name, entry in metrics.items()
        if any(alias.casefold() in question for alias in entry["aliases"])
    }
    return metrics if fallback and not matches else matches


def resolve_metric(metric: str) -> dict:
    return metric_catalog()["metrics"][metric]


def supported_dimension(plan: QueryPlan, profile: dict | None = None) -> bool:
    metric = available_metrics(profile or {}).get(plan.metric)
    return bool(metric and (plan.dimension == "total" or plan.dimension in metric["dimensions"]))


def generate_sql(plan: QueryPlan, *, use_order_view: bool = False) -> Evidence:
    """把已经校验过的业务查询计划编译成带参数的 SQLite 语句。

    参数：
        plan: 查询计划（指标、维度、时间范围、过滤条件）。
    返回：
        可执行的 SQL 与参数字典。
    """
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
