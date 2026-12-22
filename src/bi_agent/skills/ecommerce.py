"""把明确的电商问题编译为工作区查询。未覆盖的条件交回通用取数流程。"""

import re
from dataclasses import dataclass
from pathlib import Path

from bi_agent.ingestion.profiler import quote_ident
from bi_agent.memory import MetricMemory, TERM_ALIASES
from bi_agent.metrics import metric_catalog, resolve_metric
from bi_agent.state import Evidence, QueryResult, TableProfile, shift_month


@dataclass(frozen=True)
class Orders:
    table: str
    key: str
    date: str
    amount: str
    currency: str
    items: str = ""
    payments: str = ""

    def metrics(self) -> dict[str, MetricMemory]:
        condition = "order_status = 'delivered'" if self.items else ""
        sales = f"SUM({self.amount})"
        count = f"COUNT(DISTINCT {self.key})"
        expressions = {"销售额": sales, "订单量": count, "客单价": f"{sales} / {count}"}
        if self.payments:
            expressions["支付金额"] = "SUM(payment_value)"
        return {
            term: MetricMemory(term, expr, source="skill", filter=condition)
            for term, expr in expressions.items()
        }

    def describe(self) -> str:
        if self.items:
            return (f"Olist · {self.table} 关联 {self.items}，按购买月汇总已送达订单的商品金额"
                    f"（{self.currency}），不含运费，按订单号去重。")
        return (f"{self.table} · 按 {self.date} 汇总 {self.amount}（{self.currency}），"
                f"每个 {self.key} 一笔，纳入表中全部订单。")


def order_source(profiles: list[TableProfile], mapping: dict) -> Orders | None:
    """只自动匹配唯一的标准 Olist 数据源。自有订单表由用户确认列及粒度。"""
    if not isinstance(mapping, dict) or mapping.get("disabled"):
        return None
    tables = {t.table_name: t for t in profiles}
    if mapping:
        if not all(isinstance(mapping.get(k), str) for k in ("table", "key", "date", "amount", "currency")):
            return None
        table = tables.get(mapping["table"])
        key, date, amount = (mapping.get(k) for k in ("key", "date", "amount"))
        currency = mapping.get("currency", "")
        if not table or len({key, date, amount}) != 3 or not re.fullmatch("[A-Z]{3}", currency):
            return None
        items = payments = ""
        price_table = table
    else:
        def unique(name: str) -> TableProfile | None:
            found = [t for t in profiles if Path(t.source).stem.casefold() == f"olist_{name}_dataset"]
            return found[0] if len(found) == 1 else None

        table, price_table = unique("orders"), unique("order_items")
        if not table or not price_table:
            return None
        key, date, amount = "order_id", "order_purchase_timestamp", "price"
        currency = metric_catalog()["currency"]
        if "order_status" not in {c.name for c in table.columns}:
            return None
        if not {"order_id", "order_item_id"} <= {c.name for c in price_table.columns}:
            return None
        items = price_table.table_name
        paid = unique("order_payments")
        payments = ""
        if paid:
            columns = {c.name: c for c in paid.columns}
            if ({"order_id", "payment_value"} <= columns.keys()
                    and columns["payment_value"].declared_type in {"REAL", "INTEGER"}):
                payments = paid.table_name

    cols = {c.name: c for c in table.columns}
    prices = {c.name: c for c in price_table.columns}
    if not {key, date} <= cols.keys() or amount not in prices:
        return None
    if not table.row_count or cols[key].null_rate or cols[key].distinct_count != table.row_count:
        return None
    if cols[date].logical_type != "date" or cols[date].null_rate:
        return None
    if prices[amount].declared_type not in {"REAL", "INTEGER"} or prices[amount].null_rate:
        return None
    return Orders(table.table_name, key, date, amount, currency, items, payments)


@dataclass(frozen=True)
class EcommerceQuery:
    metric: str
    monthly: bool
    evidence: Evidence
    definition: str
    period: str
    comparison: bool = False

    def result_issue(self, result: QueryResult) -> str:
        """缺失支付额与零支付分开处理，残缺的序列不能交给图表层求和。"""
        if result.truncated:
            return "月份结果已截断，请缩小时间范围。"
        value_index = 1 if self.monthly else 0
        if not result.rows or any(row[value_index] is None for row in result.rows):
            return f"{self.period} 缺少可用的{resolve_metric(self.metric)['label']}数据，请核对数据和时间范围。"
        if self.monthly and result.row_count < 2:
            return "当前范围不足两个月的有效数据，无法比较变化。请扩大日期范围或核对筛选条件。"
        return ""


MONTH_NUMBER = r"(?:1[0-2]|0?[1-9])(?!\d)"
MONTH = rf"(?:19|20)\d{{2}}(?:年|-){MONTH_NUMBER}月?"
PERIOD = re.compile(
    rf"(?P<start>{MONTH})(?:(?:至|到|~|～|—|-)(?P<end>{MONTH}|{MONTH_NUMBER}月))?"
    r"|(?P<year>(?:19|20)\d{2})年"
)
TREND = re.compile(r"按月|每月|逐月|各月|月度|趋势|走势|折线图|环比|变化|分别")
# 完整匹配剩余文字，避免把地区、商品、日期等限定条件静默丢掉。
REQUEST = re.compile(
    r"请问|请|帮我|看一下|看看|查询|统计|分析|展示|画出|从|期间|的|总计|合计|累计|总|一共|多少|为多少|情况|如何|是|有|[，,。？！?、]"
)
EXPLANATION = re.compile(r"为什么|为何|会|出现|这样|这种|原因|下降|回落|接下来|该|怎么|进行|改善|改进|优化|建议|给出|以及|及|并")


def _month(value: str, year: str = "") -> str:
    parts = re.findall(r"\d+", value)
    return f"{parts[0] if len(parts) == 2 else year}-{int(parts[-1]):02}"


def _request(question: str) -> tuple[str, bool, str, str, bool] | None:
    text = re.sub(r"\s+", "", question).casefold()
    aliases = {
        alias.replace(" ", "").casefold(): name
        for name, item in metric_catalog()["metrics"].items()
        for alias in item["aliases"]
    }
    for term, name in (("销售额", "sales"), ("订单量", "orders"), ("客单价", "aov"), ("支付金额", "payments")):
        aliases.update(dict.fromkeys(TERM_ALIASES[term], name))
    match = re.search("|".join(map(re.escape, sorted(aliases, key=len, reverse=True))), text)
    if not match:
        return None
    metric = aliases[match.group()]
    text = text[:match.start()] + text[match.end():]
    period = PERIOD.search(text)
    start = end = ""
    if period:
        if period["year"]:
            start, end = period["year"] + "-01", period["year"] + "-12"
        else:
            start = _month(period["start"])
            end = _month(period["end"], start[:4]) if period["end"] else start
        if end < start:
            return None
        text = text[:period.start()] + text[period.end():]
    comparison = "环比" in text
    if comparison:
        if not start or start != end:
            return None
        start = shift_month(start, -1)
    monthly = bool(TREND.search(text))
    rest = TREND.sub("", text)
    if metric == "sales" and monthly:
        rest = EXPLANATION.sub("", rest)
    if REQUEST.sub("", rest):
        return None
    return metric, monthly, start, end, comparison


def _compatible(source: Orders, metric: str, monthly: bool, memory: dict[str, MetricMemory]) -> bool:
    # 量价拆解要同时尊重销售额、订单量和客单价的人工口径。
    expected = source.metrics()
    terms = {"sales": ["销售额"], "orders": ["订单量"], "payments": ["支付金额"], "aov": ["销售额", "订单量", "客单价"]}
    check = terms["aov"] if metric == "sales" and monthly else terms[metric]
    for term in check:
        known = memory.get(term)
        if not known:
            continue
        if re.sub(r"\s+", "", known.expression).casefold() != expected[term].expression.replace(" ", "").casefold():
            return False
        condition = expected[term].filter.replace(" ", "")
        if (known.source == "user" or known.filter) and re.sub(r"\s+", "", known.filter) != condition:
            return False
    return True


def plan_ecommerce(question: str, source: Orders | None, memory: dict[str, MetricMemory]) -> EcommerceQuery | None:
    if source is None or not (request := _request(question)):
        return None
    metric, monthly, start, end, comparison = request
    if metric == "payments" and not source.payments:
        return None
    if not _compatible(source, metric, monthly, memory):
        return None
    key, date = "o." + quote_ident(source.key), "o." + quote_ident(source.date)
    tables = f"{quote_ident(source.table)} AS o"
    filters = []
    price = "o." + quote_ident(source.amount)
    if source.items:
        filters.append("o.order_status = 'delivered'")
        if metric == "payments":
            # 用半连接限制有效订单，避免商品明细和支付明细相乘。
            tables += f" JOIN {quote_ident(source.payments)} AS p ON p.order_id = {key}"
            filters.append(f"{key} IN (SELECT order_id FROM {quote_ident(source.items)})")
            price = "p.payment_value"
        else:
            tables += f" JOIN {quote_ident(source.items)} AS i ON i.order_id = {key}"
            price = "i.price"
    params = ()
    if start:
        filters.extend([f"{date} >= ?", f"{date} < ?"])
        # 自有订单允许日期精度混用 YYYY-MM 和 YYYY-MM-DD，用月前缀作半开边界。
        suffix = "-01" if source.items else ""
        params = (start + suffix, shift_month(end, 1) + suffix)
    count = f"COUNT(DISTINCT {key})"
    cents = f"SUM(CAST(ROUND({price} * 100) AS INTEGER))"
    measure = {
        "sales": f"{cents} / 100.0 AS sales",
        "orders": f"{count} AS order_count",
        "aov": f"ROUND({cents} / 100.0 / NULLIF({count}, 0), 2) AS aov",
        "payments": f"{cents} / 100.0 AS payments",
    }[metric]
    if monthly and metric == "sales":
        measure += f", {count} AS order_count"
    prefix = f"substr({date}, 1, 7) AS month, " if monthly else ""
    sql = f"SELECT {prefix}{measure}\nFROM {tables}"
    if filters:
        sql += "\nWHERE " + " AND ".join(filters)
    if monthly:
        sql += "\nGROUP BY 1 ORDER BY 1"
    period = (start if start == end else f"{start} 至 {end}") or "全部月份"
    definition = source.describe()
    if metric == "payments":
        definition = resolve_metric(metric)["definition"] + f"按购买月统计已送达且有明细的订单（{source.currency}）。"
    if metric == "aov":
        definition += "客单价按当期销售额除以去重订单量计算。"
    return EcommerceQuery(metric, monthly, Evidence(sql, params), definition, period, comparison)
