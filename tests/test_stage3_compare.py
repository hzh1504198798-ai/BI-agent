import pytest

from bi_agent.metrics import generate_sql
from bi_agent.state import QueryPlan
from evals.compare_runs import compare_runs


def report(passes, *, latency=100, snapshots=None):
    return {
        "backend": "replay", "split": "acceptance", "snapshot_hashes": snapshots or {"orders": "same"},
        "cases": [
            {
                "id": f"A{i:02}", "category": "analysis", "passed": passed,
                "latency_ms": latency, "input_tokens": None, "output_tokens": None,
            }
            for i, passed in enumerate(passes)
        ],
    }


def test_improvement_requires_no_regression():
    baseline = report([True, False, False])
    assert compare_runs(baseline, report([True, True, True]))["recommended"]
    compared = compare_runs(baseline, report([False, True, True]))
    assert not compared["recommended"]
    assert compared["regressions"] == ["A00"]


def test_different_snapshot_is_not_comparable():
    with pytest.raises(ValueError, match="snapshot"):
        compare_runs(report([True]), report([True], snapshots={"orders": "different"}))


def test_sales_queries_can_apply_the_date_filter_before_full_order_aggregation():
    plan = QueryPlan(intent="query", metric="sales", start_month="2017-01")
    assert "FROM bi_items" in generate_sql(plan).sql
    payment = plan.model_copy(update={"metric": "payments"})
    assert "FROM bi_orders" in generate_sql(payment).sql
