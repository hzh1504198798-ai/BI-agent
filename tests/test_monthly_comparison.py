from bi_agent.data import load_olist_to_sqlite
from bi_agent.db import QueryFailure, execute_readonly_sql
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


def test_full_history_trend_uses_bounded_queries_and_keeps_cross_window_changes(csv_dir, tmp_path, monkeypatch):
    with (csv_dir / "olist_orders_dataset.csv").open("a", encoding="utf-8") as orders, (
        csv_dir / "olist_order_items_dataset.csv"
    ).open("a", encoding="utf-8") as items:
        for index in range(3, 20):
            year, month = 2017 + index // 12, index % 12 + 1
            order_id = f"series{index}"
            orders.write(f"{order_id},a,delivered,{year}-{month:02}-01 12:00:00\n")
            items.write(f"{order_id},1,p1,150.00,0.00\n")
        orders.write("after,a,delivered,2018-09-01 12:00:00\n")
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)

    def enforce_query_window(db_path, sql, params):
        start, stop = params[:2]
        first = int(start[:4]) * 12 + int(start[5:7])
        end = int(stop[:4]) * 12 + int(stop[5:7])
        if end - first > 3:
            raise QueryFailure("query_timeout")
        return execute_readonly_sql(db_path, sql, params)

    monkeypatch.setattr("bi_agent.workflow.execute_readonly_sql", enforce_query_window)
    model = FakeModel([{"intent": "compare", "metric": "sales", "start_month": "2017-01", "end_month": "2018-08"}])
    result = run_agent("从2017年1月年至2018年8月总结销售额变化并解释原因", model=model, db_path=db)

    assert result.status == "ok", result.message
    assert len(result.monthly_changes) == 20
    assert result.monthly_changes[3].delta == "30.00"
    assert result.monthly_changes[3].percent == "25.00"
    assert result.monthly_changes[3].factors == {"order_count": "0.00", "order_value": "30.00"}
    assert result.monthly_changes[3].order_count == 1
    assert result.monthly_changes[3].aov == "150.00"
    assert result.sales_period_factors == {"order_count": "-100.00", "order_value": "50.00"}
    assert result.evidence[0].params == ("2017-01-01", "2017-04-01")
    assert result.evidence[-1].params[-1] == "2018-09-01"
    assert all(left.params[1] == right.params[0] for left, right in zip(result.evidence, result.evidence[1:]))
    assert "累计销售额 2,980.00 BRL" in result.message
    assert "2017-01 为最高月" in result.message
    assert "最大环比下跌" in result.message and "订单量贡献 -100.00 BRL" in result.message
