import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from scripts.init_db import load_olist_to_sqlite
from bi_agent.models import FakeModel, load_config


def test_profile_and_sales_reconcile(csv_dir, tmp_path):
    db_path = tmp_path / "fixture.db"
    profile = load_olist_to_sqlite(csv_dir, db_path)
    assert profile["row_counts"] == {
        "customers": 2, "products": 2, "orders": 6, "order_items": 7, "order_payments": 3,
    }
    assert profile["complete_months"] == ["2017-01", "2017-02"]
    assert all(len(value) == 64 for value in profile["sha256"].values())
    reference = Path("evals/reference/monthly_sales.sql").read_text(encoding="utf-8")
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute(reference, ("2017-01-01", "2017-03-01")).fetchall() == [
            ("2017-01", 20000, 2), ("2017-02", 11000, 1),
        ]
        assert db.execute(
            "SELECT sales_cents, payment_cents FROM bi_orders WHERE order_id = 'jan1'"
        ).fetchone() == (10000, 11000)
        assert db.execute(
            "SELECT SUM(sales_cents) FROM bi_items WHERE category = '未知'"
        ).fetchone() == (13000,)
    assert load_olist_to_sqlite(csv_dir, db_path) == profile


def test_bad_import_preserves_prior_snapshot(csv_dir, tmp_path):
    db_path = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db_path)
    original = db_path.read_bytes()
    orders = csv_dir / "olist_orders_dataset.csv"
    with orders.open("a", encoding="utf-8") as stream:
        stream.write("invalid,missing,delivered,2017-01-02 00:00:00\n")
    with pytest.raises(ValueError, match="foreign key"):
        load_olist_to_sqlite(csv_dir, db_path)
    assert db_path.read_bytes() == original


def test_models_are_configured_without_network(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    assert load_config(env_file=None).model == "deepseek-flash"
    assert not load_config(env_file=None).api_key
    model = FakeModel([{"sql": "SELECT 1"}])
    assert model.complete("test").payload == {"sql": "SELECT 1"}
