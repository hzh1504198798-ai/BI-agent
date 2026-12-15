"""工作区记忆：已确认的指标口径。

同一个业务词（例如「销售额」）可能对应多个金额列。如果每次都让模型
重新决定，同一个问题就会给出不同的数；所以第一次用到的定义会被冻结，
并在之后的每次查询里作为硬约束注入。人工修改永远优先于自动捕获。
"""

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp

TABLE = "_bi_memory"

TERM_ALIASES: dict[str, tuple[str, ...]] = {
    "销售额": ("销售额", "销售收入", "营收", "营业额", "成交额", "销售金额", "商品金额", "gmv", "revenue"),
    "订单量": ("订单量", "订单数", "单量", "有效订单", "订单笔数"),
    "客单价": ("客单价", "aov", "平均订单金额", "平均客单"),
    "支付金额": ("支付金额", "实付金额", "实付"),
    "成本": ("成本", "采购成本", "进价"),
    "毛利": ("毛利", "毛利润", "利润"),
}


@dataclass(frozen=True)
class MetricMemory:
    term: str
    expression: str
    source: str = "auto"     # 来源：auto（自动捕获）｜user（人工确认）
    version: int = 1
    filter: str = ""         # 例如 "order_status = 'delivered'"

    def describe(self) -> str:
        if self.filter:
            return f"{self.term} = {self.expression} WHERE {self.filter}"
        return f"{self.term} = {self.expression}"

    @property
    def hint(self) -> str:
        """返回不含指标名的定义文本，可直接粘进提示词。"""
        if self.filter:
            return f"{self.expression} WHERE {self.filter}"
        return self.expression


def _connect(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(Path(db_path))


def load(db_path: Path) -> dict[str, MetricMemory]:
    path = Path(db_path)
    if not path.is_file():
        return {}
    try:
        with closing(_connect(path)) as db:
            rows = db.execute(f"SELECT term, value FROM {TABLE}").fetchall()
    except sqlite3.DatabaseError:
        return {}
    memory: dict[str, MetricMemory] = {}
    for term, value in rows:
        try:
            data = json.loads(value)
            memory[term] = MetricMemory(
                term=term,
                expression=str(data.get("expression", "")),
                source=str(data.get("source", "auto")),
                version=int(data.get("version", 1)),
                filter=str(data.get("filter", "")),
            )
        except (TypeError, ValueError):
            continue
    return memory


def save(db_path: Path, metric: MetricMemory) -> bool:
    path = Path(db_path)
    if not path.is_file() or not metric.expression.strip():
        return False
    payload = json.dumps({k: v for k, v in asdict(metric).items() if k != "term"}, ensure_ascii=False)
    try:
        with closing(_connect(path)) as db:
            db.execute(
                f"CREATE TABLE IF NOT EXISTS {TABLE} (term TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            db.execute(f"INSERT OR REPLACE INTO {TABLE} VALUES (?, ?)", (metric.term, payload))
            db.commit()
    except sqlite3.DatabaseError:
        return False
    return True


def forget(db_path: Path, term: str) -> bool:
    path = Path(db_path)
    if not path.is_file():
        return False
    try:
        with closing(_connect(path)) as db:
            db.execute(f"DELETE FROM {TABLE} WHERE term = ?", (term,))
            db.commit()
    except sqlite3.DatabaseError:
        return False
    return True


def detect_terms(question: str) -> list[str]:
    """找出问题里提到的标准业务词，并按固定顺序返回。

    参数：
        question: 用户原话。
    返回：
        标准词列表，例如 ["销售额", "订单量"]。
    """
    lowered = question.casefold()
    found = [term for term, aliases in TERM_ALIASES.items() if any(alias.casefold() in lowered for alias in aliases)]
    return found


def _first_column(node) -> str | None:
    if isinstance(node, exp.Column):
        return node.name
    if isinstance(node, (exp.Mul, exp.Div, exp.Add, exp.Sub)):
        for value in node.args.values():
            if isinstance(value, exp.Expression):
                found = _first_column(value)
                if found:
                    return found
    return None


def extract_measure(sql: str, term: str) -> str | None:
    """从实际执行的 SQL 里，反推该指标用的聚合算法并冻结。

    只记录「对一个普通列做聚合」的情况；像 SUM(价格×数量) 这种
    需要业务语义才能写成一行的表达式，宁可跳过也不猜。

    参数：
        sql: 已执行的查询。
        term: 业务词，决定找 SUM 还是 COUNT。
    返回：
        形如 "SUM(price)" 的表达式；无法确定时返回 None。
    """
    if not sql or not sql.strip():
        return None
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return None

    if term == "订单量":
        for count in tree.find_all(exp.Count):
            inner = count.this
            if isinstance(inner, exp.Distinct):
                columns = [item for item in inner.expressions if isinstance(item, exp.Column)]
                if columns:
                    return f"COUNT(DISTINCT {columns[0].name})"
            elif isinstance(inner, exp.Column):
                return f"COUNT({inner.name})"
            elif isinstance(inner, exp.Star):
                return "COUNT(*)"
        return None

    for aggregation in tree.find_all(exp.Sum):
        if isinstance(aggregation.this, exp.Column):
            return f"SUM({aggregation.this.name})"
    if term == "客单价":
        for aggregation in tree.find_all(exp.Avg):
            if isinstance(aggregation.this, exp.Column):
                return f"AVG({aggregation.this.name})"
    return None


def hint_text(memory: dict[str, MetricMemory]) -> str:
    return "；".join(metric.describe() for metric in memory.values())


DATE_LIKE = re.compile(r"date|time|_at$|timestamp", re.IGNORECASE)
DATE_VALUE = re.compile(r"^\d{4}[-/]\d{1,2}")


def extract_filter(sql: str, question: str = "") -> str:
    """找出模型自己加的过滤条件，作为「可固化为口径」的建议。

    这里故意不自动固化：问题里的「已送达」与 SQL 里的 delivered 无法
    可靠对应，静默钉住一个错误范围比不钉住更糟。调用方把它作为提示，
    由用户点一下确认。

    日期条件属于具体问题，永远不作为建议返回。

    参数：
        sql: 已执行的查询。
        question: 保留参数，便于将来做同义判断。
    返回：
        形如 "order_status = 'delivered'" 的过滤条件；没有则返回空字符串。
    """
    if not sql or not sql.strip():
        return ""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return ""
    where = tree.find(exp.Where)
    if where is None:
        return ""
    predicates: list[str] = []
    for node in where.this.find_all(exp.EQ):
        left, right = node.left, node.right
        if not isinstance(left, exp.Column) or not isinstance(right, exp.Literal):
            continue
        column = left.name
        value = str(right.this)
        if DATE_LIKE.search(column) or DATE_VALUE.match(value) or not value:
            continue
        predicates.append(f"{column} = '{value}'")
    return " AND ".join(predicates)
