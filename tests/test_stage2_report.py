from bi_agent.data import load_olist_to_sqlite
from bi_agent.models import FakeModel
from bi_agent.report import build_chart_data
from bi_agent.workflow import run_agent


def test_report_totals_match_both_breakdowns(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    result = run_agent(
        "2017-02销售额环比为什么下降",
        model=FakeModel([{"intent": "compare", "metric": "sales", "start_month": "2017-02"}]),
        db_path=db,
    )
    assert result.status == "ok", result.message
    assert result.analysis["delta"] == "-90.00"
    assert result.analysis["percent"] == "-45.00"
    assert result.analysis["factors"] == {"order_count": "-100.00", "order_value": "10.00"}
    assert sum(row["delta_cents"] for row in result.analysis["dimensions"]["state"]) == -9000
    assert sum(row["delta_cents"] for row in result.analysis["dimensions"]["category"]) == -9000
    assert build_chart_data(result)[0]["values"] == [200.0, 110.0]
    assert "−" in result.message or "-45.00%" in result.message
