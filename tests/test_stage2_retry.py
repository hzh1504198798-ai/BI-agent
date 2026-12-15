from bi_agent.models import FakeModel
from bi_agent.telemetry import read_trace


def test_query_recovers_from_missing_column_with_original_filter(ask_shop, shop, shop_tables):
    sql = (f"SELECT SUM(i.price) AS sales FROM {shop_tables['orders']} o "
           f"JOIN {shop_tables['order_items']} i ON i.order_id=o.order_id "
           f"JOIN {shop_tables['customers']} c ON c.customer_id=o.customer_id "
           "WHERE o.order_status='delivered' AND substr(o.order_purchase_timestamp,1,7)=? "
           "AND c.customer_state=?")
    model = FakeModel([{"intent": "query"}, {"sql": sql.replace("i.price", "i.missing_price")},
                       {"sql": sql, "params": ["2017-01", "SP"]}])
    result = ask_shop("2017-01 SP 销售额", model)
    assert result.status == "ok", result.answer
    assert result.rows.rows == ((100,),) and result.rows.params == ("2017-01", "SP")
    events = read_trace(shop[1].trace_path, "shop")
    assert [event["attempt"] for event in events if event["step"] == "sql_generate"] == [1, 2]
    assert [event["status"] for event in events if event["step"] == "sql_check"] == ["retry", "ok"]
