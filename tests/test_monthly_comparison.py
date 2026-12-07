from bi_agent.data import load_olist_to_sqlite
from bi_agent.models import FakeModel
from bi_agent.workflow import run_agent


def test_explicit_monthly_range_overrides_truncated_model_period(csv_dir, tmp_path):
    with (csv_dir / "olist_orders_dataset.csv").open("a", encoding="utf-8") as raw:
        raw.write("apr,a,delivered,2017-04-01 12:00:00\n")
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    response = run_agent(
        "请按月列出 2017 年 1 月至 2017 年 3 月的商品销售额，并分别计算 2 月比 1 月、3 月比 2 月的变化",
        model=FakeModel([{"intent": "compare", "metric": "sales", "start_month": "2017-02"}]),
        db_path=db,
    )
    assert response.status == "ok"
    assert [(r.month, r.value, r.delta, r.percent) for r in response.monthly_changes] == [
        ("2017-01", "200.00", None, None),
        ("2017-02", "110.00", "-90.00", "-45.00"),
        ("2017-03", "120.00", "10.00", "9.09"),
    ]
    assert response.evidence[0].params == ("2017-01-01", "2017-04-01")
    assert "2017-03" in response.message and "9.09%" in response.message


def test_out_of_range_month_and_unanchored_three_months_are_not_silently_dropped(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    model = FakeModel([{"intent": "compare", "metric": "sales", "start_month": "2017-02"}] * 2)
    incomplete = run_agent("按月列出 2017 年 1 月至 2017 年 3 月销售额环比变化", model=model, db_path=db)
    assert incomplete.status == "no_data"
    assert not incomplete.evidence
    missing_year = run_agent("11月和12月和1月销售额的具体变化", model=model, db_path=db)
    assert missing_year.status == "clarify"
    assert "年份" in missing_year.message
