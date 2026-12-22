import pytest

from bi_agent.models import FakeModel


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
def test_query_matches_reference(ask_shop, shop_tables, metric, dimension, month, state, expected):
    labels = {"sales": "销售额", "orders": "订单量", "aov": "客单价", "payments": "支付金额"}
    question = f"{month}{labels[metric]}"
    if dimension == "total" and not state:
        result = ask_shop(question)
        rows = [("全部", result.rows.rows[0][0])]
    else:
        # 按州、品类等自由分组走通用取数专员，预设模型响应，只对真实 SQL 结果断言。
        label = {"state": "c.customer_state", "category": "COALESCE(NULLIF(p.product_category_name,''),'未知')",
                 "month": "substr(o.order_purchase_timestamp,1,7)", "total": "'全部'"}[dimension]
        measure = "COUNT(DISTINCT o.order_id)" if metric == "orders" else "SUM(i.price)"
        sql = (f"SELECT {label} AS label, {measure} AS value FROM {shop_tables['orders']} o "
               f"JOIN {shop_tables['order_items']} i ON o.order_id=i.order_id "
               f"JOIN {shop_tables['customers']} c ON c.customer_id=o.customer_id "
               f"JOIN {shop_tables['products']} p ON p.product_id=i.product_id "
               "WHERE o.order_status='delivered' AND substr(o.order_purchase_timestamp,1,7)=?")
        params = [month]
        if state:
            sql += " AND c.customer_state=?"
            params.append(state)
        sql += " GROUP BY 1 ORDER BY 2 DESC,1"
        model = FakeModel([{"intent": "query"}, {"sql": sql, "params": params}])
        result = ask_shop(f"{question} 按{state or dimension}统计", model)
        assert result.status == "ok", result.answer
        rows = result.rows.rows
    assert result.status == "ok", result.answer
    assert [(k, str(v) if metric == "orders" else f"{v:.2f}") for k, v in rows] == expected
    assert result.rows.params[0].startswith(month)


def test_missing_business_scope_prompts_for_clarification(ask_shop):
    result = ask_shop("销售额怎么样？", FakeModel([{"intent": "clarify"}]))
    assert result.status == "clarify" and not result.sql


def test_missing_historical_period_does_not_invent_sales(ask_shop):
    result = ask_shop("2026年3月销售额")
    assert result.status == "clarify" and result.rows.rows == ((None,),)
    assert "缺少" in result.answer
