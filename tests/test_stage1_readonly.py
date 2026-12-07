import pytest

from bi_agent.data import load_olist_to_sqlite
from bi_agent.db import QueryRejected, execute_readonly_sql, validate_sql


@pytest.mark.parametrize("statement", [
    "UPDATE bi_orders SET sales_cents = 0",
    "DELETE FROM bi_orders",
    "DROP VIEW bi_orders",
    "PRAGMA user_version",
    "SELECT COUNT(*) FROM orders",
    "SELECT COUNT(*) FROM bi_orders; SELECT COUNT(*) FROM bi_items",
])
def test_reads_are_limited_to_one_approved_query(statement):
    with pytest.raises(QueryRejected):
        validate_sql(statement)


def test_execute_and_detect_truncation(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    snapshot = db.read_bytes()
    rows = execute_readonly_sql(
        db, "SELECT sales_cents FROM bi_orders ORDER BY order_id", (), max_rows=2,
    )
    assert rows.truncated
    assert len(rows.rows) == 2
    assert db.read_bytes() == snapshot
