import sqlite3
from contextlib import closing

from bi_agent.models import FakeModel
from evals.run_eval import evaluate
from scripts.init_db import load_olist_to_sqlite


def test_eval_compares_application_to_independent_sql(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    cases = [
        {
            "id": "q", "category": "query", "question": "2017-01 SP 销售额",
            "plan": {"intent": "query", "metric": "sales", "start_month": "2017-01", "state": "SP"},
        },
        {
            "id": "a", "category": "analysis", "question": "2017-02 销售额环比",
            "plan": {"intent": "compare", "metric": "sales", "start_month": "2017-02"},
        },
        {
            "id": "r", "category": "boundary", "question": "修改销售额",
            "plan": {"intent": "reject"}, "expected_status": "rejected",
        },
    ]
    before = db.read_bytes()
    result = evaluate(cases, db, backend="replay")
    assert db.read_bytes() == before
    assert result["protocol"] == "snapshot-sql-v2"
    assert result["passed"] == 3
    assert result["backend"] == "replay"
    assert all(case["input_tokens"] is None for case in result["cases"])



def test_reference_does_not_trust_the_view_being_tested(csv_dir, tmp_path):
    path = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, path)
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            DROP VIEW bi_items;
            CREATE VIEW bi_items AS SELECT order_id, order_purchase_timestamp AS purchased_at,
                1 AS sales_cents FROM orders;
        """)
    plan = {"intent": "query", "metric": "sales", "start_month": "2017-01"}
    case = {"id": "bad", "category": "query", "question": "2017年1月销售额", "plan": plan}
    report = evaluate([case], path, "replay")
    assert not report["passed"] and "values" in report["cases"][0]["reason"]


def test_model_plan_cannot_change_period_or_invent_metrics(csv_dir, tmp_path):
    path = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, path)
    plan = {"intent": "query", "metric": "orders", "start_month": "2017-01"}
    case = {"id": "jan", "category": "query", "question": "2017年1月订单量", "plan": plan}
    model = FakeModel([plan, dict(plan, start_month="2017-02"), dict(plan, metric="bogus")])
    report = evaluate([case] * 3, path, "deepseek", model=model)
    assert [entry["passed"] for entry in report["cases"]] == [True, False, False]
