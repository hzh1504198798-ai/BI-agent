import json

from bi_agent.data import load_olist_to_sqlite
from bi_agent.models import FakeModel
from bi_agent.workflow import run_agent


def test_sales_advice_cites_retrieved_cards_without_running_sql(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    trace = tmp_path / "trace.jsonl"
    load_olist_to_sqlite(csv_dir, db)
    model = FakeModel([
        {"intent": "advise"},
        {"source_ids": ["stock-recovery", "invented-citation", "stock-recovery"]},
    ])
    response = run_agent("给我提出几个可以执行的提高销售额的办法", model=model, db_path=db, trace_path=trace)

    assert response.status == "ok", response.message
    assert len(response.advice) == 3
    assert response.advice[0].id == "stock-recovery"
    assert len({card.id for card in response.advice}) == 3
    assert "invented-citation" not in {card.id for card in response.advice}
    assert all(card.steps and card.measure for card in response.advice)
    assert not response.evidence
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert any(event["step"] == "advice_retrieval" for event in events)
    assert all(event["step"] != "query" for event in events)


def test_advice_search_targets_bundling_when_question_mentions_bundles(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    model = FakeModel([{"intent": "advise"}, {"source_ids": ["stock-recovery", "bundle-test"]}])
    response = run_agent("搭配销售和套餐怎么做？", model=model, db_path=db)

    assert response.status == "ok"
    assert [card.id for card in response.advice] == ["bundle-test"]


def test_advice_does_not_supply_sources_for_unrelated_questions(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    response = run_agent("有提升招聘效率的建议吗？", model=FakeModel([{"intent": "advise"}]), db_path=db)

    assert response.status == "clarify"
    assert not response.advice
