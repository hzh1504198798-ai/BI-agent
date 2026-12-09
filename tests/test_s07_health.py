"""Data health audit and the skills that expose it."""

from bi_agent.ingestion.health import MetricSuggestion, audit, format_report
from bi_agent.ingestion.profiler import ColumnProfile, TableProfile
from bi_agent.memory import MetricMemory, save
from bi_agent.skills import run_health_skill, run_metric_skill


def _column(name, logical_type="number", null_rate=0.0, distinct=10, samples=("1", "2"), minimum=None, maximum=None):
    return ColumnProfile(
        name=name,
        declared_type="REAL",
        logical_type=logical_type,
        null_rate=null_rate,
        distinct_count=distinct,
        samples=samples,
        minimum=minimum,
        maximum=maximum,
    )


def _table(name, rows, columns, joins=()):
    return TableProfile(
        table_name=name,
        source=f"{name}.csv",
        row_count=rows,
        columns=tuple(columns),
        original_name="",
        join_hints=tuple(joins),
    )


def test_audit_flags_nulls_and_suggests_the_measure():
    profiles = [
        _table(
            "orders",
            100,
            [
                _column("order_id", "identifier", distinct=100, samples=("A1", "A2")),
                _column("order_date", "date", distinct=30, samples=("2024-01-01",), minimum="2024-01-01", maximum="2024-06-30"),
                _column("amount"),
                _column("payment_value", null_rate=0.4),
                _column("category", "text", distinct=3, samples=("家居", "数码")),
            ],
        )
    ]
    report = audit(profiles)
    assert report.row_total == 100
    assert report.warn_count >= 1
    assert any("payment_value" in issue.message for issue in report.issues)
    terms = {item.term for item in report.suggestions}
    assert "销售额" in terms and "订单量" in terms
    sales = next(item for item in report.suggestions if item.term == "销售额")
    assert sales.expression.startswith("SUM(")
    assert "2024-01-01" in " ".join(report.coverage)


def test_identifier_columns_are_never_treated_as_measures():
    """payment_sequential and zip codes are not money."""
    profiles = [
        _table(
            "payments",
            50,
            [
                _column("payment_sequential", logical_type="integer", distinct=4),
                _column("payment_installments", logical_type="integer", distinct=12),
                _column("customer_zip_code_prefix", "text", distinct=40, samples=("1037", "2040")),
            ],
        )
    ]
    report = audit(profiles)
    assert not report.suggestions
    assert not any("文本列但样本都是数字" in issue.message for issue in report.issues)


def test_ambiguous_measure_lists_the_alternatives():
    profiles = [
        _table(
            "orders",
            10,
            [_column("price"), _column("payment_value")],
        )
    ]
    report = audit(profiles)
    sales = next(item for item in report.suggestions if item.term == "销售额")
    assert sales.ambiguous or sales.score > 0


def test_report_text_is_readable():
    report = audit([_table("orders", 3, [_column("amount")])])
    text = format_report(report)
    assert "数据体检" in text
    assert "建议口径" in text


def test_health_skill_answers_from_the_profile(tmp_path):
    import sqlite3

    db = tmp_path / "workspace.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE orders (order_id TEXT, amount REAL)")
    text = run_health_skill(db)
    assert "数据体检" in text


def test_metric_skill_lists_what_was_remembered(tmp_path):
    import sqlite3

    db = tmp_path / "workspace.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE orders (amount REAL)")
    assert "还没有记住" in run_metric_skill(db)
    save(db, MetricMemory("销售额", "SUM(amount)", source="user", version=2))
    text = run_metric_skill(db)
    assert "销售额 = SUM(amount)" in text
    assert "人工" in text
