from evals.run_eval import evaluate
from bi_agent.data import load_olist_to_sqlite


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
    result = evaluate(cases, db, backend="replay")
    assert result["passed"] == 3
    assert result["backend"] == "replay"
    assert all(case["input_tokens"] is None for case in result["cases"])
