"""Data health check.

Runs right after a workspace is built and turns the profile into three things:
what is wrong with the data, which columns could serve as a metric, and which
tables can be joined. The metric suggestions are the first thing the memory layer
needs, and the ambiguities are exactly the questions worth asking the user once.
"""

from dataclasses import dataclass, field

from bi_agent.ingestion.profiler import ColumnProfile, TableProfile

NUMERIC_TYPES = {"integer", "number", "real"}

# These tokens mark identifiers, sequence numbers and codes: they never serve as
# a measure, and a "text column holding numbers" warning on a zip code is noise.
IDENTIFIER_TOKENS = {
    "id", "code", "zip", "prefix", "sequential", "installment", "installments",
    "number", "num", "no", "count", "year", "month", "day", "latitude", "longitude",
}

MEASURE_HINTS: dict[str, tuple[str, ...]] = {
    "销售额": ("销售额", "销售", "sales", "revenue", "gmv", "amount", "金额", "price", "价格", "payment_value", "支付", "成交"),
    "成本": ("成本", "cost"),
    "毛利": ("毛利", "profit", "margin", "利润"),
}

# Higher score wins when several columns look like the same measure.
NAME_PRIORITY = {
    "sales": 5, "销售额": 5, "total_sales": 5, "revenue": 5, "gmv": 5,
    "amount": 4, "total_amount": 4, "金额": 4, "payment_value": 3, "payment": 3,
    "price": 2, "unit_price": 2,
}


@dataclass(frozen=True)
class HealthIssue:
    severity: str          # info | warn
    table: str
    message: str


@dataclass(frozen=True)
class MetricSuggestion:
    term: str
    expression: str
    table: str
    column: str
    score: int = 0
    alternatives: tuple[str, ...] = ()

    @property
    def ambiguous(self) -> bool:
        return bool(self.alternatives)

    def describe(self) -> str:
        if self.ambiguous:
            return f"{self.term} 建议用 {self.expression}（另有候选：{'、'.join(self.alternatives)}）"
        return f"{self.term} 建议用 {self.expression}"


@dataclass(frozen=True)
class HealthReport:
    tables: tuple[str, ...] = ()
    row_total: int = 0
    issues: tuple[HealthIssue, ...] = ()
    suggestions: tuple[MetricSuggestion, ...] = ()
    joins: tuple[str, ...] = ()
    coverage: tuple[str, ...] = ()

    @property
    def warn_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "warn")

    def headline(self) -> str:
        bits = [f"{len(self.tables)} 张表", f"{self.row_total:,} 行"]
        if self.warn_count:
            bits.append(f"{self.warn_count} 个需要注意的问题")
        else:
            bits.append("没有明显质量问题")
        return " · ".join(bits)


def _score(column: ColumnProfile) -> int:
    name = column.name.casefold()
    if name in NAME_PRIORITY:
        return NAME_PRIORITY[name]
    return 1 + sum(1 for token in NAME_PRIORITY if token in name)


def _is_identifier(name: str) -> bool:
    return bool(set(name.casefold().split("_")) & IDENTIFIER_TOKENS)


def _suggests_null_rate(column: ColumnProfile) -> bool:
    return (column.null_rate or 0) >= 0.3


def _looks_numeric(column: ColumnProfile) -> bool:
    samples = [str(item).strip() for item in (column.samples or ())]
    samples = [item for item in samples if item and item.casefold() not in {"none", "null", "nan"}]
    if not samples:
        return False
    numeric = 0
    for item in samples:
        try:
            float(item.replace(",", ""))
        except ValueError:
            continue
        numeric += 1
    return numeric == len(samples) and numeric > 0


def audit(profiles: list[TableProfile]) -> HealthReport:
    issues: list[HealthIssue] = []
    coverage: list[str] = []
    joins: list[str] = []
    candidates: dict[str, list[MetricSuggestion]] = {}
    order_tables: list[str] = []

    for table in profiles:
        name = table.source or table.table_name
        for column in table.columns:
            if _suggests_null_rate(column):
                issues.append(
                    HealthIssue("warn", name, f"「{column.name}」有 {column.null_rate:.0%} 为空，聚合时会被跳过")
                )
            if column.distinct_count == 1:
                issues.append(HealthIssue("info", name, f"「{column.name}」所有行同值，分组时没有信息量"))
            if (
                (column.logical_type or "") == "text"
                and _looks_numeric(column)
                and not _is_identifier(column.name)
            ):
                issues.append(
                    HealthIssue("warn", name, f"「{column.name}」是文本列但样本都是数字，求和前需要转换")
                )
            if (column.logical_type or "") in {"date", "datetime"} and column.minimum and column.maximum:
                coverage.append(f"{name}.{column.name}：{column.minimum} ~ {column.maximum}")
            if column.name.casefold() in {"order_id", "订单号", "订单id"}:
                order_tables.append((table.row_count, name))
            if _is_identifier(column.name):
                continue
            for term, hints in MEASURE_HINTS.items():
                if (column.logical_type or "") not in NUMERIC_TYPES:
                    continue
                if any(hint in column.name.casefold() for hint in hints):
                    candidates.setdefault(term, []).append(
                        MetricSuggestion(term, f"SUM({column.name})", name, column.name, _score(column))
                    )
            if column.name.casefold() in {"order_id", "订单号", "订单id"}:
                order_tables.append((table.row_count, name))

        if table.join_hints:
            for hint in table.join_hints:
                joins.append(str(hint))

    suggestions: list[MetricSuggestion] = []
    for term, found in candidates.items():
        ranked = sorted(found, key=lambda item: -item.score)
        best = ranked[0]
        others = tuple(f"{item.column}" for item in ranked[1:4] if item.column != best.column)
        suggestions.append(
            MetricSuggestion(term, best.expression, best.table, best.column, best.score, others)
        )
    biggest = max(order_tables, default=None)
    if biggest:
        suggestions.append(
            MetricSuggestion("订单量", "COUNT(DISTINCT order_id)", biggest[1], "order_id", 3)
        )

    return HealthReport(
        tables=tuple(table.original_name or table.table_name for table in profiles),
        row_total=sum(table.row_count for table in profiles),
        issues=tuple(issues),
        suggestions=tuple(suggestions),
        joins=tuple(dict.fromkeys(joins)),
        coverage=tuple(coverage),
    )


def format_report(report: HealthReport) -> str:
    """Render the audit as the short, scannable text shown in the UI and answers."""
    lines = [f"数据体检：{report.headline()}。"]
    problems = [issue for issue in report.issues if issue.severity == "warn"]
    notes = [issue for issue in report.issues if issue.severity == "info"]
    if problems:
        lines.append("需要注意：")
        lines.extend(f"- {issue.table}：{issue.message}" for issue in problems[:6])
    if notes:
        lines.append("提示：")
        lines.extend(f"- {issue.table}：{issue.message}" for issue in notes[:4])
    if report.coverage:
        lines.append("时间覆盖：" + "；".join(report.coverage[:3]))
    if report.suggestions:
        lines.append("建议口径：")
        lines.extend(f"- {item.describe()}" for item in report.suggestions[:4])
    if report.joins:
        lines.append("可关联：" + "；".join(report.joins[:3]))
    return "\n".join(lines)
