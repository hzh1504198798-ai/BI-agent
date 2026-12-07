import pytest

from bi_agent.data import load_olist_to_sqlite
from bi_agent.models import FakeModel
from bi_agent.workflow import run_agent


@pytest.mark.parametrize(
    ("metric", "dimension", "month", "state", "expected"),
    [
        ("sales", "total", "2017-01", None, [("全部", "200.00")]),
        ("orders", "total", "2017-01", None, [("全部", "2")]),
        ("aov", "total", "2017-01", None, [("全部", "100.00")]),
        ("payments", "total", "2017-01", None, [("全部", "211.00")]),
        ("sales", "state", "2017-01", None, [("RJ", "100.00"), ("SP", "100.00")]),
        ("sales", "category", "2017-01", None, [("未知", "130.00"), ("tech", "70.00")]),
        ("orders", "category", "2017-01", None, [("未知", "2"), ("tech", "1")]),
        ("sales", "total", "2017-02", None, [("全部", "110.00")]),
        ("sales", "total", "2017-01", "SP", [("全部", "100.00")]),
        ("sales", "month", "2017-02", None, [("2017-02", "110.00")]),
    ],
)
def test_query_matches_reference(csv_dir, tmp_path, metric, dimension, month, state, expected):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    model = FakeModel([{
        "intent": "query", "metric": metric, "start_month": month, "end_month": month,
        "dimension": dimension, "state": state,
    }])
    result = run_agent("查询 Olist 指标", model=model, db_path=db)
    assert result.status == "ok", result.message
    assert [(row.label, row.value) for row in result.rows] == expected
    assert result.evidence[0].params[0].startswith(month)


def test_missing_business_scope_prompts_for_clarification(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    model = FakeModel([{"intent": "query", "metric": "sales"}])
    result = run_agent("销售额怎么样？", model=model, db_path=db)
    assert result.status == "clarify"
    assert not result.evidence


def test_incomplete_historical_period_returns_no_data(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    model = FakeModel([{"intent": "query", "metric": "sales", "start_month": "2017-03"}])
    result = run_agent("看 2017 年 3 月销售额", model=model, db_path=db)
    assert result.status == "no_data"
