import json
import sqlite3
from contextlib import closing

from bi_agent.data import load_olist_to_sqlite
from bi_agent.models import FakeModel
from bi_agent.workflow import run_agent


def test_equivalent_query_can_recover_from_missing_order_view(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    log = tmp_path / "trace.jsonl"
    load_olist_to_sqlite(csv_dir, db)
    with closing(sqlite3.connect(db)) as admin:
        admin.execute("DROP VIEW bi_orders")
    result = run_agent(
        "2017-01 SP 销售额",
        model=FakeModel([{"intent": "query", "metric": "sales", "start_month": "2017-01", "state": "SP"}]),
        db_path=db, trace_path=log,
    )
    assert result.status == "ok"
    assert result.rows[0].value == "100.00"
    assert result.evidence[0].params[-1] == "SP"
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [event["attempt"] for event in events if event["step"] == "query"] == [1, 2]
