from bi_agent.advice import retrieve_sales_advice
from bi_agent.models import FakeModel
from bi_agent.telemetry import read_trace


def test_sales_advice_cites_retrieved_cards_without_running_sql(ask_shop, shop):
    question = "给我提出几个可以执行的提高销售额的办法"
    cards = retrieve_sales_advice(question)
    model = FakeModel([{"intent": "advise"}, {"source_ids": ["invented-citation"]}])
    response = ask_shop(question, model)
    assert response.status == "ok" and not response.sql
    assert len({card.id for card in cards}) == len(cards) == 3
    assert cards[0].id == "stock-recovery"
    assert all(card.title in response.answer and card.measure in response.answer for card in cards)
    assert "invented-citation" not in response.answer and len(model.responses) == 1
    steps = [event["step"] for event in read_trace(shop[1].trace_path, "shop")]
    assert "supervisor_classify" in steps and "sql_execute" not in steps


def test_advice_search_targets_bundling_when_question_mentions_bundles(ask_shop):
    question = "搭配销售和套餐怎么做？"
    response = ask_shop(question, FakeModel([{"intent": "advise"}]))
    assert response.status == "ok"
    assert [card.id for card in retrieve_sales_advice(question)] == ["bundle-test"]
    assert "互补商品" in response.answer and "库存" not in response.answer


def test_advice_does_not_supply_sources_for_unrelated_questions(ask_shop):
    response = ask_shop("有提升招聘效率的建议吗？", FakeModel([{"intent": "advise"}]))
    assert response.status == "clarify" and not response.sql
    assert "畅销商品" not in response.answer
