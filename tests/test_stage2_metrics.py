from decimal import Decimal

from bi_agent.analysis import compare_periods, decompose_order_value
from bi_agent.tools.analytics import compare_contributions


def test_sales_change_and_order_value_contributions():
    assert compare_periods(1_000_000, 880_000) == {
        "delta": Decimal("-120000"), "percent": Decimal("-12"),
    }
    assert decompose_order_value(1_000_000, 100, 880_000, 80) == {
        "order_count": Decimal("-200000"), "order_value": Decimal("80000"),
    }
    assert decompose_order_value(0, 0, 880_000, 80) is None
    assert compare_periods(0, 880_000)["percent"] is None


def test_dimension_sums_reconcile_with_missing_groups():
    rows = compare_contributions({"SP": 7000, "RJ": 3000}, {"SP": 5000, "MG": 3500})
    assert [{"label": row["label"], "delta_cents": row["delta"]} for row in rows] == [
        {"label": "RJ", "delta_cents": -3000},
        {"label": "SP", "delta_cents": -2000},
        {"label": "MG", "delta_cents": 3500},
    ]
    assert sum(row["delta"] for row in rows) == -1500
