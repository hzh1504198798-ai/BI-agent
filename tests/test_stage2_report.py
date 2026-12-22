from bi_agent.models import FakeModel
from bi_agent.tools.analytics import compare_contributions


def test_report_totals_match_both_breakdowns(ask_shop, shop_tables):
    result = ask_shop("2017-02销售额环比及原因")
    assert result.status == "ok", result.answer
    assert "-45.00%" in result.answer and "-100.00" in result.answer and "+10.00" in result.answer
    assert list(result.analysis.chart_spec["data"][0]["y"]) == [200.0, 110.0]
    for label, key, join in [
        ("c.customer_state", "customers", "o.customer_id=c.customer_id"),
        ("c.product_category_name", "products", "i.product_id=c.product_id"),
    ]:
        sql = (f"SELECT COALESCE(NULLIF({label}, ''), '未知') AS label, "
               f"substr(o.order_purchase_timestamp,1,7) AS month, SUM(i.price) AS sales "
               f"FROM {shop_tables['orders']} o JOIN {shop_tables['order_items']} i ON o.order_id=i.order_id "
               f"JOIN {shop_tables[key]} c ON {join} WHERE o.order_status='delivered' GROUP BY 1,2")
        grouped = ask_shop("按分组和月份统计金额", FakeModel([{"intent": "query"}, {"sql": sql}]))
        assert grouped.status == "ok", grouped.answer
        old, new = [{k: v for k, m, v in grouped.rows.rows if m == month} for month in ("2017-01", "2017-02")]
        assert sum(row["delta"] for row in compare_contributions(old, new)) == -90
