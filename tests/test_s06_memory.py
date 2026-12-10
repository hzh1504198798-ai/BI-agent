"""Metric memory: the definition that makes repeated questions agree."""

import sqlite3
from pathlib import Path

from bi_agent.memory import (
    MetricMemory,
    detect_terms,
    extract_measure,
    forget,
    hint_text,
    load,
    save,
)


def _db(tmp_path: Path) -> Path:
    path = tmp_path / "workspace.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE t (a INTEGER)")
    return path


def test_metric_memory_round_trip(tmp_path):
    db = _db(tmp_path)
    assert load(db) == {}
    assert save(db, MetricMemory("销售额", "SUM(price)", source="user", version=2))
    stored = load(db)
    assert stored["销售额"].expression == "SUM(price)"
    assert stored["销售额"].source == "user"
    assert stored["销售额"].version == 2
    assert forget(db, "销售额")
    assert load(db) == {}


def test_memory_survives_a_missing_database(tmp_path):
    missing = tmp_path / "nope.db"
    assert load(missing) == {}
    assert save(missing, MetricMemory("销售额", "SUM(price)")) is False


def test_extract_measure_keeps_only_unambiguous_aggregations():
    assert extract_measure('SELECT SUM("price") FROM t', "销售额") == "SUM(price)"
    assert extract_measure('SELECT SUM(o."payment_value") FROM t o', "销售额") == "SUM(payment_value)"
    # price * quantity needs the intent, so it is skipped rather than guessed
    assert extract_measure("SELECT SUM(price * quantity) FROM t", "销售额") is None
    assert extract_measure("SELECT COUNT(DISTINCT order_id) FROM t", "订单量") == "COUNT(DISTINCT order_id)"
    assert extract_measure("SELECT COUNT(*) FROM t", "订单量") == "COUNT(*)"
    assert extract_measure("", "销售额") is None
    assert extract_measure("not sql", "销售额") is None


def test_detect_terms_matches_synonyms():
    assert detect_terms("2017 年的销售额是多少") == ["销售额"]
    assert detect_terms("营收和订单量") == ["销售额", "订单量"]
    assert detect_terms("GMV 趋势") == ["销售额"]
    assert detect_terms("今天天气不错") == []


def test_filter_is_part_of_the_definition(tmp_path):
    db = _db(tmp_path)
    save(db, MetricMemory("销售额", "SUM(price)", source="user", filter="order_status = 'delivered'"))
    stored = load(db)["销售额"]
    assert stored.filter == "order_status = 'delivered'"
    assert stored.describe() == "销售额 = SUM(price) WHERE order_status = 'delivered'"
    assert stored.hint == "SUM(price) WHERE order_status = 'delivered'"


def test_extract_filter_ignores_dates_and_returns_adoption_candidates():
    from bi_agent.memory import extract_filter

    sql = (
        "SELECT SUM(i.price) FROM items i JOIN orders o ON o.order_id = i.order_id "
        "WHERE substr(o.order_purchase_timestamp, 1, 7) BETWEEN '2017-08' AND '2018-01' "
        "AND o.order_status = 'delivered'"
    )
    # Only the status survives; the date range belongs to one question.
    assert extract_filter(sql) == "order_status = 'delivered'"
    assert extract_filter("SELECT SUM(price) FROM t") == ""
    assert extract_filter("not sql") == ""


def test_hint_text_is_readable():
    text = hint_text(
        {"销售额": MetricMemory("销售额", "SUM(price)"), "订单量": MetricMemory("订单量", "COUNT(*)")}
    )
    assert text == "销售额 = SUM(price)；订单量 = COUNT(*)"
    assert hint_text({}) == ""
