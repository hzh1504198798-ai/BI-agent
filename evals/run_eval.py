"""把查询与对比结果同「直接从原始表算出的参照值」逐项比对打分。"""

import argparse
import json
import math
import sqlite3
import time
from contextlib import closing
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from bi_agent.agents.sql_agent import run_sql_agent
from bi_agent.analysis import compare_periods, decompose_order_value
from bi_agent.models import DeepSeekModel, ModelError, load_config
from bi_agent.state import Evidence, shift_month
from bi_agent.tools.analytics import compare_contributions


ROOT = Path(__file__).parent


def reference_rows(db, plan, dimension, start, end):
    expressions = {
        "total": "'全部'", "state": "COALESCE(NULLIF(c.customer_state, ''), '未知')",
        "category": "COALESCE(NULLIF(p.product_category_name, ''), '未知')",
        "month": "substr(o.order_purchase_timestamp, 1, 7)",
    }
    label = expressions[dimension]
    start_end = (start + "-01", shift_month(end, 1) + "-01")
    state = plan.get("state")
    if state:
        start_end += (state,)
    conditions = "AND c.customer_state = ?" if state else ""
    rowset = db.execute(
        f"""SELECT {label}, SUM(i.price), COUNT(DISTINCT o.order_id)
        FROM orders o
        JOIN customers c ON c.customer_id = o.customer_id
        JOIN order_items i ON i.order_id = o.order_id
        JOIN products p ON p.product_id = i.product_id
        WHERE o.order_status = 'delivered' AND o.order_purchase_timestamp >= ?
              AND o.order_purchase_timestamp < ? {conditions}
        GROUP BY 1 ORDER BY 1""",
        start_end,
    ).fetchall()
    if plan["metric"] == "payments":
        rowset = db.execute(
            f"""SELECT {label}, SUM(p.payment_value), COUNT(DISTINCT o.order_id)
            FROM orders o JOIN customers c ON c.customer_id = o.customer_id
            LEFT JOIN order_payments p ON p.order_id = o.order_id
            WHERE o.order_status = 'delivered' AND o.order_purchase_timestamp >= ?
                  AND o.order_purchase_timestamp < ? {conditions}
                  AND EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = o.order_id)
            GROUP BY 1 ORDER BY 1""",
            start_end,
        ).fetchall()
    return rowset


def _value(metric, amount, count):
    if metric == "orders":
        return count
    if amount is None:
        return None
    return Decimal(amount) / (count if metric == "aov" else 1)


def _fixed(value):
    return f"{Decimal(value).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"


def _display(metric, value):
    if value is None:
        return "不可计算"
    return str(value) if metric == "orders" else _fixed(Decimal(value) / 100)


class SnapshotPlan(BaseModel):
    """旧题库的输入协议，仅限评测，模型不能指定 SQL 或视图名。"""

    intent: Literal["query", "compare", "clarify", "reject"]
    metric: Literal["sales", "orders", "aov", "payments"] | None = None
    start_month: str | None = Field(default=None, pattern=r"^(19|20)\d\d-(0[1-9]|1[0-2])$")
    end_month: str | None = Field(default=None, pattern=r"^(19|20)\d\d-(0[1-9]|1[0-2])$")
    dimension: Literal["total", "month", "state", "category"] = "total"
    state: str | None = Field(default=None, min_length=1, max_length=80)
    limit: int = Field(default=20, ge=1, le=100)
    comparison: Literal["previous_month", "previous_year"] = "previous_month"


def _prompt(question):
    return (
        "把问题转换为一个 JSON 对象。写操作 reject，缺指标或时间 clarify，查询 query，"
        "两期对比 compare。start_month 为查询起月或对比的当前月，end_month 仅用于范围查询，"
        "格式 YYYY-MM。同比 previous_year，环比 previous_month。指定客户州用 state。"
        "同时分析州和品类时 dimension 取 total。只输出符合以下约束的 JSON。\n"
        + json.dumps(SnapshotPlan.model_json_schema(), ensure_ascii=False)
        + "\n问题：" + json.dumps(question, ensure_ascii=False)
    )


def _query(db_path, plan, start, end, dimension, trace_path, trace_id):
    """针对整数分快照构造固定查询，执行、超时、只读检查复用当前取数专员。"""
    label = {"total": "'全部'", "state": "state", "category": "category",
             "month": "substr(purchased_at, 1, 7)"}[dimension]
    payment = plan.metric == "payments"
    view = "bi_orders" if payment else "bi_items"
    amount = "payment_cents" if payment else "sales_cents"
    sql = (f"SELECT {label} AS label, SUM({amount}) AS cents, COUNT(DISTINCT order_id) AS n "
           f"FROM {view} WHERE purchased_at >= ? AND purchased_at < ?")
    params = (start + "-01", shift_month(end, 1) + "-01")
    if plan.state:
        sql += " AND state = ?"
        params += (plan.state,)
    if dimension != "total":
        sql += " GROUP BY 1 ORDER BY 1"
    result = run_sql_agent(
        "Olist 快照核验", model=None, workspace_id="olist", workspace_dir=db_path.parent,
        db_path=db_path, prepared_query=Evidence(sql, params), trace_id=trace_id, trace_path=trace_path,
    )
    if not result.ok or result.result is None or result.result.truncated:
        raise ValueError(result.error_message or "快照查询失败或被截断")
    return [(label, cents, n) for label, cents, n in result.result.rows if n]


def _check_plan(db, db_path, case, plan, months, trace_path, trace_id):
    """在快照视图执行计划，与独立原表 SQL 比对。返回实际状态及差异。"""
    if plan.intent in {"clarify", "reject"}:
        return ("clarify" if plan.intent == "clarify" else "rejected"), None
    metric, start = plan.metric, plan.start_month
    end = plan.end_month or start
    if not metric or not start or end < start or (metric == "payments" and plan.dimension == "category"):
        return "clarify", None
    compare = plan.intent == "compare"
    old = shift_month(start, -12 if plan.comparison == "previous_year" else -1) if compare else start

    def run(first, last, dim):
        return _query(db_path, plan, first, last, dim, trace_path, trace_id)

    def reference(first, last, dim):
        return reference_rows(db, case["plan"], dim, first, last)

    expected = SnapshotPlan.model_validate(case["plan"])
    if (plan.intent, metric, start, end, plan.dimension, plan.state, plan.comparison, plan.limit) != (
        expected.intent, expected.metric, expected.start_month, expected.end_month or expected.start_month,
        expected.dimension, expected.state, expected.comparison, expected.limit,
    ):
        return "error", "metric, period, dimension or filter"
    if any(m not in months for m in (old, start, end)):
        return "no_data", None
    if not compare:
        def values(rows, limit):
            data = [(label, _value(metric, amount, count)) for label, amount, count in rows]
            if plan.dimension in {"state", "category"}:
                data.sort(key=lambda row: (row[1] is None, -(row[1] or 0), row[0]))
            return [(label, _display(metric, value)) for label, value in data[:limit]]

        observed = run(start, end, plan.dimension)
        if not observed:
            return "no_data", None
        actual = values(observed, plan.limit)
        target = values(reference(start, end, plan.dimension), expected.limit)
        return "ok", None if actual == target else "query values or limit"

    previous, current = run(old, old, "total"), run(start, start, "total")
    if not previous or not current:
        return "no_data", None
    _, amount0, n0 = previous[0]
    _, amount1, n1 = current[0]
    a, b = _value(metric, amount0, n0), _value(metric, amount1, n1)
    if a is None or b is None:
        return "no_data", None
    _, ref0, count0 = reference(old, old, "total")[0]
    _, ref1, count1 = reference(start, start, "total")[0]
    x, y = _value(metric, ref0, count0), _value(metric, ref1, count1)
    change = compare_periods(a, b)
    rate = Decimal(y - x) * 100 / x if x else None
    if (a, b, change["delta"], change["percent"]) != (x, y, y - x, rate):
        return "ok", "comparison values"
    if metric == "sales":
        factors = decompose_order_value(amount0, n0, amount1, n1)
        volume = Decimal(ref0) * (count1 - count0) / count0
        if (_fixed(factors["order_count"]), _fixed(factors["order_value"])) != (
            _fixed(volume), _fixed(y - x - volume)
        ):
            return "ok", "order quantity and value contributions"
        dims = [plan.dimension] if plan.dimension in {"state", "category"} else ["state", "category"]
        for dim in dims:
            left, right = [{k: v for k, v, _ in run(m, m, dim)} for m in (old, start)]
            actual = {r["label"]: r["delta"] for r in compare_contributions(left, right)}
            before, after = [{k: v for k, v, _ in reference(m, m, dim)} for m in (old, start)]
            if actual != {k: after.get(k, 0) - before.get(k, 0) for k in before.keys() | after.keys()}:
                return "ok", f"{dim} contributions"
    return "ok", None


def evaluate(cases, db_path, backend, *, model=None, trace_path=None):
    if backend not in {"deepseek", "replay"} or (backend == "deepseek" and model is None):
        raise ValueError("评测需要合法的后端及对应的模型配置")
    db_path = Path(db_path).resolve()
    runs = []
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as reference:
        profile = json.loads(reference.execute("SELECT profile_json FROM dataset_profile").fetchone()[0])
        months = set(profile["complete_months"])
        for case in cases:
            started = time.monotonic()
            trace_id = uuid4().hex
            usage = None
            try:
                if backend == "deepseek":
                    usage = model.complete(_prompt(case["question"]))
                plan = SnapshotPlan.model_validate(usage.payload if backend == "deepseek" else case["plan"])
                status, reason = _check_plan(reference, db_path, case, plan, months, trace_path, trace_id)
                expected = case.get("expected_status", "ok")
                if status != expected:
                    reason = f"status: expected {expected}, got {status}"
            except (ModelError, ValueError, sqlite3.Error) as exc:
                status, reason = "error", str(exc)
            runs.append({
                "id": case["id"], "category": case["category"], "status": status,
                "passed": reason is None, "reason": reason,
                "latency_ms": round((time.monotonic() - started) * 1000),
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
                "trace_id": trace_id,
            })

    times = sorted(run["latency_ms"] for run in runs)
    return {
        "backend": backend, "model": getattr(model, "model", None),
        "model_settings": {
            "thinking": "disabled", "max_output_tokens": model.max_output_tokens,
        } if isinstance(model, DeepSeekModel) else None,
        "protocol": "snapshot-sql-v2", "snapshot_hashes": profile["sha256"], "total": len(runs),
        "passed": sum(run["passed"] for run in runs),
        "p50_ms": median(times) if times else None,
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1] if times else None,
        "cases": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["v1"], default="v1")
    parser.add_argument("--split", choices=["dev", "acceptance", "smoke"], default="dev")
    parser.add_argument("--backend", choices=["replay", "deepseek"], default="replay")
    parser.add_argument("--max-calls", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config()
    source = ROOT / ("dev.json" if args.split == "dev" else "acceptance.json")
    cases = json.loads(source.read_text(encoding="utf-8"))
    if args.split == "smoke":
        cases = [case for case in cases if case["id"] in {"Q01", "A01", "M05"}]
    model = None
    if args.backend == "deepseek":
        if len(cases) > args.max_calls:
            parser.error(f"Evaluation requires up to {len(cases)} calls. Pass --max-calls after checking budget.")
        try:
            model = DeepSeekModel(config)
        except ModelError as error:
            parser.exit(1, f"{error}\n")
    report = evaluate(cases, config.db_path, args.backend, model=model, trace_path=config.trace_path)
    report.update({"variant": args.variant, "split": args.split})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{args.backend} {args.split}: {report['passed']}/{report['total']} | p50={report['p50_ms']} ms | p95={report['p95_ms']} ms")
    for case in report["cases"]:
        if not case["passed"]:
            print(f"{case['id']}: {case['reason']}")
    minimum = 27 if args.split == "acceptance" and args.backend == "deepseek" else report["total"]
    return int(report["passed"] < minimum)


if __name__ == "__main__":
    raise SystemExit(main())
