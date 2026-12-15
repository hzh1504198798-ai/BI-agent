import pytest

from bi_agent.ingestion.profiler import read_profiles
from bi_agent.skills.ecommerce import order_source, plan_ecommerce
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


def test_sales_and_payments_use_separate_grains_and_bound_dates(shop):
    source = order_source(read_profiles(shop[0].db_path), {})
    sales = plan_ecommerce("2017年1月销售额", source, {}).evidence
    payments = plan_ecommerce("2017年1月支付金额", source, {}).evidence
    assert sales.params == payments.params == ("2017-01-01", "2017-02-01")
    assert source.items in sales.sql and source.payments not in sales.sql
    assert source.payments in payments.sql and "IN (SELECT order_id" in payments.sql



def test_old_agent_timings_are_not_compared_to_snapshot_sql_timings():
    with pytest.raises(ValueError, match="protocol"):
        compare_runs(report([True]), dict(report([True]), protocol="snapshot-sql-v2"))
