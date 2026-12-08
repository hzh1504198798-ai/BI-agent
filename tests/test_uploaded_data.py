from decimal import Decimal

import pytest

from bi_agent.db import read_profile
from bi_agent.models import FakeModel
from bi_agent.uploaded_data import CsvMapping, load_order_csv
from bi_agent.workflow import run_agent


SALES_CSV = "编号,日期,净额,地区,分类,应付\nA,2025/1/8,100.20,华东,配件,102.20\nB,2025-02-07,150.00,华北,配件,\nC,2025-03-05,70.00,华东,家居,70.00\n".encode("utf-8-sig")


def test_uploaded_csv_is_queryable_outside_olist_months(tmp_path):
    db = tmp_path / "uploaded.db"
    profile = load_order_csv(SALES_CSV, db, CsvMapping("日期", "净额", order_id="编号", region="地区", category="分类", payment="应付"), currency="CNY")
    assert profile == read_profile(db)
    assert profile["complete_months"] == ["2025-01", "2025-02", "2025-03"]
    assert profile["eligible_orders"] == 3 and profile["sales_cents"] == 32020

    result = run_agent("概括一下整体销售表现", db_path=db, model=FakeModel([{"intent": "overview"}]))
    assert result.status == "ok" and result.currency == "CNY"
    assert "320.20 CNY" in result.message and "106.73 CNY" in result.message
    assert sum(Decimal(row.value) for row in result.monthly_changes) == Decimal("320.20")

    region = run_agent("2025年1月华东销售额", db_path=db, model=FakeModel([
        {"intent": "query", "metric": "sales", "start_month": "2025-01", "state": "华东"},
    ]))
    assert region.status == "ok" and region.rows[0].value == "100.20"
    assert region.evidence[0].params[-1] == "华东"


def test_payment_without_a_mapped_column_gives_targeted_clarification(tmp_path):
    db = tmp_path / "uploaded.db"
    load_order_csv(SALES_CSV, db, CsvMapping("日期", "净额"), currency="CNY")
    result = run_agent("2025年1月实付金额", db_path=db, model=FakeModel([
        {"intent": "query", "metric": "payments", "start_month": "2025-01"},
    ]))
    assert result.status == "clarify" and "实付" in result.message
    assert not result.evidence


def test_bad_reimport_preserves_active_snapshot(tmp_path):
    db = tmp_path / "uploaded.db"
    mapping = CsvMapping("日期", "净额", order_id="编号")
    load_order_csv(SALES_CSV, db, mapping, currency="CNY")
    prior = db.read_bytes()
    invalid = "编号,日期,净额\nA,2025-01-01,1.00\nA,2025-01-02,2.00\n".encode()

    with pytest.raises(ValueError, match="订单编号重复"):
        load_order_csv(invalid, db, mapping, currency="CNY")
    assert db.read_bytes() == prior


def test_overview_does_not_compare_across_a_missing_month(tmp_path):
    db = tmp_path / "uploaded.db"
    load_order_csv(b"date,amount\n2025-01-09,10\n2025-03-01,20\n", db, CsvMapping("date", "amount"), currency="USD")
    result = run_agent("概括一下整体销售表现", db_path=db, model=FakeModel([{"intent": "overview"}]))

    assert result.status == "ok" and "30.00 USD" in result.message
    assert [row.delta for row in result.monthly_changes] == [None, None]
