from bi_agent.agents.supervisor import run_assistant
from bi_agent.models import FakeModel
from bi_agent.workspaces import create_workspace


def test_explicit_monthly_range_overrides_truncated_model_period(ask_shop):
    model = FakeModel([{"intent": "analysis", "question": "2017年2月销售额"}])
    response = ask_shop("2017年1月至3月各月商品销售额变化", model)
    assert response.status == "ok" and len(model.responses) == 1
    assert response.rows.rows == (("2017-01", 200, 2), ("2017-02", 110, 1), ("2017-03", 120, 1))
    assert response.rows.params == ("2017-01-01", "2017-04-01")
    assert [r[3] for r in response.analysis.rows] == ["—", "-45.00%", "+9.09%"]


def test_out_of_range_and_unanchored_months_do_not_produce_a_trend(ask_shop):
    result = ask_shop("2026年1月至3月销售额趋势")
    assert result.status == "clarify" and not result.analysis
    missing = ask_shop("11月和12月和1月销售额的具体变化")
    assert missing.status == "clarify" and not missing.sql


def test_full_history_trend_keeps_all_months_and_changes(csv_dir, workspace_config):
    with (csv_dir / "olist_orders_dataset.csv").open("a", encoding="utf-8") as orders, (
        csv_dir / "olist_order_items_dataset.csv"
    ).open("a", encoding="utf-8") as items:
        for index in range(3, 20):
            year, month = 2017 + index // 12, index % 12 + 1
            order_id = f"series{index}"
            orders.write(f"{order_id},a,delivered,{year}-{month:02}-01 12:00:00\n")
            items.write(f"{order_id},1,p1,150.00,0.00\n")
        orders.write("after,a,delivered,2018-09-01 12:00:00\n")
    files = [(p.name, p.read_bytes()) for p in sorted(csv_dir.glob("*.csv"))]
    build = create_workspace(files, workspace_config, index=False)
    result = run_assistant("2017年1月至2018年8月销售额变化及原因", model=None,
                           workspace=build.workspace, workspace_dir=workspace_config.workspace_dir)
    assert result.status == "ok", result.answer
    assert len(result.rows.rows) == 20 and not result.rows.truncated
    assert result.rows.params == ("2017-01-01", "2018-09-01")
    assert result.rows.rows[3] == ("2017-04", 150, 1)
    assert result.analysis.rows[3][-1] == "+25.00%"
    assert sum(row[1] for row in result.rows.rows) == 2980
    assert "2017-01" in result.analysis.metrics["最高"]
    assert "-100.00" in result.answer and "+10.00" in result.answer
