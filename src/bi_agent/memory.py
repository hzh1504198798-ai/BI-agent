"""Workspace memory: confirmed metric definitions.

The same business word ("销售额") can be computed from several columns. If the
model re-decides on every question the same question yields different totals, so
the first successful definition is frozen in the workspace database and injected
into every later query plan. A user edit always wins over automatic capture.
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
    "销售额": ("销售额", "销售收入", "营收", "营业额", "成交额", "销售金额", "gmv"),
    "订单量": ("订单量", "订单数", "单量", "有效订单", "订单笔数"),
    "客单价": ("客单价", "aov", "平均订单金额", "平均客单"),
    "成本": ("成本", "采购成本", "进价"),
    "毛利": ("毛利", "毛利润", "利润"),
}


@dataclass(frozen=True)
class MetricMemory:
    term: str
    expression: str
    source: str = "auto"     # auto | user
    version: int = 1
    filter: str = ""         # e.g. "order_status = 'delivered'"

    def describe(self) -> str:
        if self.filter:
            return f"{self.term} = {self.expression} WHERE {self.filter}"
        return f"{self.term} = {self.expression}"

    @property
    def hint(self) -> str:
        """The definition without the term, ready to paste into a prompt."""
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
    """Canonical business terms mentioned in the question, in a stable order."""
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
    """Freeze the aggregation the query actually used for ``term``.

    Only plain-column aggregations are captured: ``SUM(price * quantity)`` cannot be
    written as a single expression without knowing the intent, so it is skipped
    rather than guessed.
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
    """Find a status-like filter the model applied, as an adoption suggestion.

    This is deliberately never applied automatically: "已送达" in the question and
    ``delivered`` in the SQL cannot be matched reliably, so a silent pin would be
    guessing. The caller offers it to the user as one click instead.

    Date predicates are always question-specific and never returned.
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
