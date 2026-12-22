import pytest

from bi_agent.models import FakeModel, ModelResponse
from bi_agent.telemetry import read_trace


def test_explains_metric_without_asking_for_a_month(ask_shop):
    result = ask_shop("商品销售额口径是什么？")
    assert result.status == "ok" and not result.sql
    assert "SUM(price)" in result.answer and "order_status = 'delivered'" in result.answer
    assert "freight_value" not in result.answer and "电商技能" in result.answer


def test_metric_followup_retains_prior_evidence_without_new_sql(ask_shop, shop):
    prior = ask_shop("2017年1月订单量")
    entries = read_trace(shop[1].trace_path, "shop")
    followup = ask_shop("这个数怎么算出来的？", history=[{"question": "2017年1月订单量", "answer": prior.answer}])
    assert followup.status == "ok" and "COUNT(DISTINCT order_id)" in followup.answer
    assert prior.rows.params == ("2017-01-01", "2017-02-01")
    assert "delivered" in prior.sql and not followup.sql
    assert all(e["step"] != "sql_execute" for e in read_trace(shop[1].trace_path, "shop")[len(entries):])


def test_explicit_overview_and_unanchored_time(ask_shop):
    overview = ask_shop("2017年1月至2月销售额趋势")
    recent = ask_shop("最近销售额怎么样？")
    assert overview.status == "ok"
    assert len(overview.rows.rows) == 2 and "310" in overview.answer
    assert ask_shop("2017年1月至2月客单价").rows.rows == ((103.33,),)
    assert recent.status == "clarify" and not recent.sql


def test_short_month_followup_keeps_the_previous_metric_year_and_state(ask_shop, shop_tables):
    question = "2017年1月SP州有多少有效订单？"
    sql = (f"SELECT COUNT(DISTINCT o.order_id) AS order_count FROM {shop_tables['orders']} o "
           f"JOIN {shop_tables['customers']} c ON c.customer_id=o.customer_id "
           "WHERE o.order_status='delivered' AND substr(o.order_purchase_timestamp,1,7)=? AND c.customer_state=?")
    prior = ask_shop(question, FakeModel([{"intent": "query"}, {"sql": sql, "params": ["2017-01", "SP"]}]))
    assert prior.rows.rows == ((1,),)

    class Followup:
        def complete(self, prompt):
            if prompt.startswith("You are the supervisor"):
                self.history = prompt
                return ModelResponse({"intent": "query", "question": "2017年2月SP州有多少有效订单？"})
            self.query = prompt
            return ModelResponse({"sql": sql, "params": ["2017-02", "SP"]})

    model = Followup()
    result = ask_shop("那2月呢？", model, history=[{"question": question, "answer": prior.answer}])
    assert question in model.history and "2017年2月SP州" in model.query
    assert result.rows.params == ("2017-02", "SP") and result.rows.rows == ((1,),)
    assert ask_shop("那2月呢？").status == "clarify"


def test_mixed_question_keeps_the_comparison_and_adds_advice(ask_shop):
    result = ask_shop("2017年2月销售额环比及改善建议")
    assert result.status == "ok" and result.sql
    assert "-45.00%" in result.answer and "改善建议" in result.answer
    assert "订单量" in result.answer and "客单价" in result.answer


def test_promotion_effect_is_not_inferred_from_sales_alone(ask_shop):
    result = ask_shop("2017年2月销售额环比及原因")
    assert "无法判断是否由促销" in result.answer
    assert "对照" in ask_shop("怎么提高销售额？").answer


@pytest.mark.parametrize(("previous", "expected"), [
    ("2017年1月的订单量合计是多少？", ((2,),)),
    ("2017年1月至3月各月订单量分别是多少？", (("2017-02", 1), ("2017-03", 1))),
])
def test_month_range_followup_keeps_metric_and_granularity(ask_shop, previous, expected):
    earlier = ask_shop(previous)
    assert earlier.status == "ok"
    first = ask_shop("02-03月的", history=[{"question": previous, "answer": earlier.answer}])
    assert first.status == "ok" and first.rows.rows == expected
    assert first.rows.params == ("2017-02-01", "2017-04-01")
    assert "2017 年 2 月 至 2017 年 3 月的有效订单量" in first.answer
    assert bool(first.analysis.chart_spec) == (len(expected) > 1)
    second = ask_shop("01-02月的", history=[{
        "question": "02-03月的", "resolved_question": first.resolved_question, "answer": first.answer,
    }])
    assert second.rows.params == ("2017-01-01", "2017-03-01")
    assert len(second.rows.rows) == len(expected)


@pytest.mark.parametrize("history", [
    [],
    [{"question": "2017年11月至2018年1月各月订单量"}],
])
def test_month_shorthand_asks_when_year_is_ambiguous(ask_shop, history):
    response = ask_shop("02-04月的", history=history)
    assert response.status == "clarify" and not response.sql
    assert "年份" in response.answer
