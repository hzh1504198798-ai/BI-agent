import pytest

from bi_agent.ingestion.profiler import read_profiles
from bi_agent.tools.sql_guard import SqlRejected, execute_readonly_sql, validate_sql


@pytest.mark.parametrize("statement", [
    "UPDATE bi_orders SET sales_cents = 0",
    "DELETE FROM bi_orders",
    "DROP VIEW bi_orders",
    "PRAGMA user_version",
    "SELECT COUNT(*) FROM orders",
    "SELECT COUNT(*) FROM bi_orders; SELECT COUNT(*) FROM bi_items",
])
def test_reads_are_limited_to_one_approved_query(statement):
    with pytest.raises(SqlRejected):
        validate_sql(statement, {"bi_orders", "bi_items"})


def test_execute_and_detect_truncation(shop):
    db = shop[0].db_path
    items = next(t.table_name for t in read_profiles(db) if "order_items" in t.source)
    snapshot = db.read_bytes()
    rows = execute_readonly_sql(
        db, f'SELECT price FROM "{items}" ORDER BY order_id', (), max_rows=2,
    )
    assert rows.truncated
    assert len(rows.rows) == 2
    assert db.read_bytes() == snapshot
