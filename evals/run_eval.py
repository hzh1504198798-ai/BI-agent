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

from bi_agent.db import read_profile
from bi_agent.models import DeepSeekModel, FakeModel, ModelError, load_config
from bi_agent.workflow import run_agent


ROOT = Path(__file__).parent


def _shift(month, count):
    year, value = map(int, month.split("-"))
    adjusted_year, adjusted_month = divmod(12 * year + value - 1 + count, 12)
    return f"{adjusted_year:04}-{adjusted_month + 1:02}"


def reference_rows(db, plan, dimension, start, end):
    expressions = {
        "total": "'全部'", "state": "COALESCE(NULLIF(c.customer_state, ''), '未知')",
        "category": "COALESCE(NULLIF(p.product_category_name, ''), '未知')",
        "month": "substr(o.order_purchase_timestamp, 1, 7)",
    }
    label = expressions[dimension]
    start_end = (start + "-01", _shift(end, 1) + "-01")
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


def check_case(db, case, response):
    """返回第一个观察到的不一致；用例通过时返回 None。

    参数：
        case: 评测用例。
        metrics: 被测系统算出的指标。

    返回：
        不一致说明，或 None。
    """
    expected_status = case.get("expected_status", "ok")
    if response.status != expected_status:
        return f"status: expected {expected_status}, got {response.status}"
    if expected_status != "ok":
        return None
    plan = case["plan"]
    metric, start = plan["metric"], plan["start_month"]
    end = plan.get("end_month", start)
    dimension = plan.get("dimension", "total")
    if response.metric != metric or not response.evidence:
        return "metric or evidence"
    if plan["intent"] == "query":
        source = reference_rows(db, plan, dimension, start, end)
        values = [(label, _value(metric, cents, count)) for label, cents, count in source]
        if dimension in {"state", "category"}:
            values.sort(key=lambda row: (row[1] is None, -(row[1] or 0), row[0]))
        expected = [(label, _display(metric, value)) for label, value in values[:plan.get("limit", 20)]]
        actual = [(row.label, row.value) for row in response.rows]
        return None if expected == actual and response.period == (start, end) else "query values or period"
    old_month = _shift(start, -12 if plan.get("comparison") == "previous_year" else -1)
    _, old_cents, old_count = reference_rows(db, plan, "total", old_month, old_month)[0]
    _, new_cents, new_count = reference_rows(db, plan, "total", start, start)[0]
    old_value = _value(metric, old_cents, old_count)
    new_value = _value(metric, new_cents, new_count)
    delta = new_value - old_value
    expected = {
        "previous": _display(metric, old_value), "current": _display(metric, new_value),
        "delta": _display(metric, delta),
        "percent": _fixed(Decimal(delta) * 100 / old_value) if old_value else None,
    }
    actual = response.analysis or {}
    if response.period != (old_month, start) or any(actual.get(key) != value for key, value in expected.items()):
        return "comparison values or period"
    if metric == "sales":
        difference_count = (new_count - old_count) * Decimal(old_cents) / old_count
        expected_factors = {
            "order_count": _display(metric, difference_count),
            "order_value": _display(metric, delta - difference_count),
        }
        if actual.get("factors") != expected_factors:
            return "order quantity and value contributions"
        dims = [dimension] if dimension in {"state", "category"} else ["state", "category"]
        if set(actual.get("dimensions", {})) != set(dims):
            return "analysis dimensions"
        for name in dims:
            old = {label: amount for label, amount, _ in reference_rows(db, plan, name, old_month, old_month)}
            new = {label: amount for label, amount, _ in reference_rows(db, plan, name, start, start)}
            expected_changes = {label: new.get(label, 0) - old.get(label, 0) for label in set(old) | set(new)}
            observed = actual["dimensions"][name]
            if len(observed) != len(expected_changes) or any(
                expected_changes.get(row["label"]) != row["delta_cents"] for row in observed
            ):
                return f"{name} contributions"
    return None


def evaluate(cases, db_path, backend, *, model=None, trace_path=None):
    profile = read_profile(db_path)
    runs = []
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as reference:
        for case in cases:
            selected_model = FakeModel([case["plan"]]) if backend == "replay" else model
            started = time.monotonic()
            response = run_agent(case["question"], model=selected_model, db_path=db_path, trace_path=trace_path)
            latency = round((time.monotonic() - started) * 1000)
            reason = check_case(reference, case, response)
            runs.append({
                "id": case["id"], "category": case["category"], "status": response.status,
                "passed": reason is None, "reason": reason, "latency_ms": latency,
                "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                "trace_id": response.trace_id,
            })
    times = sorted(run["latency_ms"] for run in runs)
    return {
        "backend": backend, "model": getattr(model, "model", None),
        "model_settings": {
            "thinking": "disabled", "max_output_tokens": model.max_output_tokens,
        } if isinstance(model, DeepSeekModel) else None,
        "snapshot_hashes": profile["sha256"], "total": len(runs),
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
