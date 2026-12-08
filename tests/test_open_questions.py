import json

from bi_agent.data import load_olist_to_sqlite
from bi_agent.models import FakeModel
from bi_agent.workflow import run_agent


def test_explains_reliability_without_asking_for_a_month(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    response = run_agent(
        "解释一下该数据是如何进行统计的，是否具有可靠性",
        model=FakeModel([{"intent": "clarify"}]), db_path=db,
    )

    assert response.status == "ok"
    assert response.is_explanation
    assert "商品销售额" in response.message and "排除运费" in response.message
    assert "对账" in response.message and "历史快照" in response.message
    assert not response.evidence


def test_explains_previous_result_with_its_filters_and_sql(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    trace = tmp_path / "trace.jsonl"
    load_olist_to_sqlite(csv_dir, db)
    prior = run_agent(
        "2017 年 1 月 SP 州有多少有效订单？", db_path=db,
        model=FakeModel([{"intent": "query", "metric": "orders", "start_month": "2017-01", "state": "SP"}]),
    )
    response = run_agent(
        "解释一下该数据是如何进行统计的，是否具有可靠性", reference=prior,
        model=FakeModel([{"intent": "explain"}]), db_path=db, trace_path=trace,
    )

    assert response.status == "ok"
    assert response.reference_trace_id == prior.trace_id
    assert response.evidence == prior.evidence
    assert "SP" in response.message and "2017-01" in response.message
    assert "有效订单量" in response.message and "商品销售额除以" not in response.message
    assert all(json.loads(line)["step"] != "query" for line in trace.read_text(encoding="utf-8").splitlines())


def test_broad_overview_uses_complete_snapshot_and_relative_time_asks_for_range(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    model = FakeModel([{"intent": "clarify"}, {"intent": "clarify"}])
    overview = run_agent("概括一下整体销售表现", model=model, db_path=db)
    recent = run_agent("最近销售额怎么样？", model=model, db_path=db)

    assert overview.status == "ok", overview.message
    assert overview.period == ("2017-01", "2017-02")
    assert "310.00 BRL" in overview.message and "103.33 BRL" in overview.message
    assert len(overview.monthly_changes) == 2
    assert recent.status == "clarify" and "2017-02" in recent.message
    assert not recent.evidence


def test_short_month_followup_keeps_the_previous_metric_year_and_state(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    prior = run_agent(
        "2017 年 1 月 SP 州的有效订单", model=FakeModel([
            {"intent": "query", "metric": "orders", "start_month": "2017-01", "state": "SP"},
        ]), db_path=db,
    )
    model = FakeModel([{"intent": "clarify"}] * 3)
    response = run_agent("那2月呢？", model=model, db_path=db, reference=prior)
    missing_context = run_agent("那2月呢？", model=model, db_path=db)
    ambiguous_year = run_agent("那12月呢？", model=model, db_path=db, reference=prior)

    assert response.status == "ok" and response.metric == "orders"
    assert response.evidence[0].params == ("2017-02-01", "2017-03-01", "SP")
    assert "客户州 SP" in response.scope_note
    assert missing_context.status == ambiguous_year.status == "clarify"


def test_mixed_question_keeps_the_comparison_and_adds_playbook_advice(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    response = run_agent(
        "先看2017年2月销售额比1月跌了多少，再给出改善办法。", db_path=db,
        model=FakeModel([
            {"intent": "compare", "metric": "sales", "start_month": "2017-02"},
            {"source_ids": ["stock-recovery"]},
        ]),
    )

    assert response.status == "ok" and response.analysis["delta"] == "-90.00"
    assert response.evidence and len(response.advice) == 3


def test_promotion_effect_question_explains_missing_evidence(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    response = run_agent(
        "这份订单数据能看出哪次促销最有效吗？", db_path=db, model=FakeModel([{"intent": "clarify"}]),
    )

    assert response.is_explanation and "对照组" in response.message
    assert not response.evidence
