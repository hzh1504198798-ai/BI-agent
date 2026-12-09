"""Read-only SQL guard for arbitrary workspace databases.

Three independent layers protect the data:

1. ``sqlglot`` parses the statement and rejects anything that is not a single
   read-only query over the workspace's own tables.
2. SQLite is opened with ``mode=ro`` plus ``PRAGMA query_only``.
3. An authorizer callback re-checks every table, column and function at prepare
   time, and a progress handler aborts anything that runs too long.

Rejecting is always the safe direction: an unknown table is a rejection rather
than "no such table", so a malformed plan cannot probe the schema.
"""

import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp

MAX_SQL_LENGTH = 12_000
MAX_ROWS = 1_000
DEFAULT_TIMEOUT = 3.0
RESERVED_PREFIX = "_bi_"

# Scalar, aggregate and date functions that generated SQL may legitimately use.
ALLOWED_FUNCTIONS = frozenset(
    name.casefold()
    for name in (
        "abs", "avg", "cast", "ceil", "ceiling", "char_length", "coalesce", "count",
        "date", "datetime", "exp", "floor", "format", "group_concat", "hex", "ifnull",
        "iif", "instr", "julianday", "length", "ln", "log", "log10", "lower", "ltrim",
        "max", "min", "mod", "nullif", "pow", "power", "printf", "quote", "replace",
        "round", "rtrim", "sign", "sqrt", "strftime", "string_agg", "substr", "substring",
        "sum", "time", "total", "trim", "typeof", "unixepoch", "upper",
    )
)

# Definitions that are never allowed, even though sqlglot would parse them.
FORBIDDEN = (
    exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Transaction,
    exp.Commit, exp.Rollback, exp.Pragma, exp.Attach, exp.Detach, exp.Into, exp.Command,
    exp.LoadData, exp.Grant, exp.TruncateTable,
)


class SqlRejected(ValueError):
    """The statement is not an allowed read-only query. Never retried."""

    code = "security_blocked"


class SqlSyntaxError(ValueError):
    """The statement could not be parsed. Safe to ask the model to rewrite it."""

    code = "fixable_syntax"


class SqlSchemaError(ValueError):
    """The statement references a column that does not exist.

    SQLite treats an unknown double-quoted identifier as a *string literal*
    (its legacy DQS behaviour), so ``SUM("salary")`` returns 0.0 instead of
    failing. That silently produces wrong numbers, therefore the guard checks
    every column against the real catalog before execution.
    """

    code = "fixable_schema"


class SqlFailure(RuntimeError):
    """Execution failed after the statement passed validation."""

    def __init__(self, category: str, detail: str = ""):
        super().__init__(category)
        self.category = category
        self.detail = detail


@dataclass(frozen=True)
class SqlRows:
    columns: tuple[str, ...]
    rows: tuple[tuple, ...]
    truncated: bool
    elapsed_ms: int
    sql: str
    params: tuple = ()

    @property
    def row_count(self) -> int:
        return len(self.rows)


def user_tables(db_path: Path) -> set[str]:
    """Every addressable table in the workspace, excluding internal metadata."""
    with closing(sqlite3.connect(Path(db_path))) as db:
        names = [
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')").fetchall()
        ]
    return {name for name in names if not name.casefold().startswith(RESERVED_PREFIX)}


def column_catalog(db_path: Path) -> dict[str, set[str]]:
    """Real column names per workspace table, used to defeat SQLite's DQS."""
    catalog: dict[str, set[str]] = {}
    with closing(sqlite3.connect(Path(db_path))) as db:
        for name in user_tables(db_path):
            catalog[name] = {
                str(row[1]).casefold()
                for row in db.execute(f'PRAGMA table_info("{name}")').fetchall()
            }
    return catalog


def validate_sql(sql: str, allowed_tables: set[str], columns: dict[str, set[str]] | None = None) -> exp.Expression:
    """Parse and authorise one statement; raise when it is not a safe read."""
    if not isinstance(sql, str) or not sql.strip():
        raise SqlSyntaxError("SQL 为空。")
    if len(sql) > MAX_SQL_LENGTH:
        raise SqlRejected("SQL 超过长度上限。")
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.SqlglotError as exc:
        raise SqlSyntaxError(f"SQL 无法解析：{exc}") from exc
    statements = [statement for statement in statements if statement is not None]
    if len(statements) != 1:
        raise SqlRejected("只允许一条 SELECT 语句。")
    statement = statements[0]
    if not isinstance(statement, exp.Query):
        raise SqlRejected("只允许 SELECT 查询。")
    for node in statement.find_all(*FORBIDDEN):
        raise SqlRejected(f"不允许 {type(node).__name__} 操作。")
    if any(node.args.get("recursive") for node in statement.find_all(exp.With)):
        raise SqlRejected("不允许递归 CTE。")

    allowed = {name.casefold() for name in allowed_tables}
    cte_names = {
        str(cte.alias_or_name).casefold()
        for cte in statement.find_all(exp.CTE)
        if cte.alias_or_name
    }
    for name in cte_names:
        if name.startswith(RESERVED_PREFIX):
            raise SqlRejected("CTE 名称不能使用系统前缀。")
    tables = [table for table in statement.find_all(exp.Table)]
    if not tables:
        raise SqlRejected("查询未引用任何数据表。")
    referenced: set[str] = set()
    for table in tables:
        if not isinstance(table.this, exp.Identifier):
            raise SqlRejected("数据表名必须是普通标识符。")
        if table.db or table.catalog:
            raise SqlRejected("不允许跨库访问。")
        name = table.name.casefold()
        if name in cte_names:
            continue
        if name.startswith(RESERVED_PREFIX):
            raise SqlRejected("不允许读取系统元数据表。")
        if name not in allowed:
            raise SqlRejected(f"未授权的数据表：{table.name}")
        referenced.add(name)

    if columns is not None:
        known: set[str] = set()
        for name in referenced:
            known |= columns.get(name, set())
        aliases = {
            str(alias.alias).casefold()
            for alias in statement.find_all(exp.Alias)
            if alias.alias
        }
        for column in statement.find_all(exp.Column):
            name = str(column.name).casefold()
            if not name or name in known or name in aliases:
                continue
            raise SqlSchemaError(f"未知列：{column.name}")
    return statement


def _authorizer_factory(allowed: set[str]):
    def authorise(action, name, column, database, source):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            candidate = (name or "").casefold()
            origin = (source or "").casefold()
            if candidate in allowed or origin in allowed:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_OK if (column or "").casefold() in ALLOWED_FUNCTIONS else sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    return authorise


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=1)


def execute_readonly_sql(
    db_path: Path,
    sql: str,
    params: tuple | list = (),
    *,
    allowed_tables: set[str] | None = None,
    max_rows: int = MAX_ROWS,
    timeout: float = DEFAULT_TIMEOUT,
) -> SqlRows:
    """Validate, execute and return a bounded result set."""
    allowed = {name.casefold() for name in (allowed_tables or user_tables(db_path))}
    catalog = column_catalog(db_path)
    validate_sql(sql, allowed, catalog)
    if max_rows < 1 or timeout <= 0:
        raise ValueError("A query requires positive time and result limits.")
    started = time.monotonic()
    try:
        with closing(_open_readonly(db_path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only = ON")
            db.set_authorizer(_authorizer_factory(allowed))
            deadline = time.monotonic() + timeout
            db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            cursor = db.execute(sql, tuple(params))
            columns = tuple(description[0] for description in (cursor.description or ()))
            fetched = cursor.fetchmany(max_rows + 1)
    except sqlite3.DatabaseError as exc:
        code = getattr(exc, "sqlite_errorcode", 0)
        if code == sqlite3.SQLITE_AUTH:
            raise SqlRejected("数据库拒绝了该操作。") from exc
        if code == sqlite3.SQLITE_INTERRUPT:
            raise SqlFailure("timeout", "查询超时。") from exc
        message = str(exc)
        if message.startswith(("no such column:", "no such table:", "misuse of", "ambiguous column")):
            raise SqlFailure("schema", message) from exc
        if message.startswith(("near ", "incomplete input", "syntax error")):
            raise SqlFailure("syntax", message) from exc
        raise SqlFailure("service", message) from exc
    except ValueError as exc:  # wrong parameter count
        raise SqlFailure("schema", str(exc)) from exc

    elapsed = round((time.monotonic() - started) * 1000)
    truncated = len(fetched) > max_rows
    rows = tuple(tuple(record) for record in fetched[:max_rows])
    return SqlRows(
        columns=columns,
        rows=rows,
        truncated=truncated,
        elapsed_ms=elapsed,
        sql=sql,
        params=tuple(params),
    )


def classify(exc: Exception) -> tuple[str, str]:
    """Map an exception to ``(status, code)`` for the agent's routing."""
    if isinstance(exc, SqlRejected):
        return "rejected", "security_blocked"
    if isinstance(exc, SqlSchemaError):
        return "retry", "fixable_schema"
    if isinstance(exc, SqlSyntaxError):
        return "retry", "fixable_syntax"
    if isinstance(exc, SqlFailure):
        if exc.category == "timeout":
            return "error", "timeout"
        if exc.category == "syntax":
            return "retry", "fixable_syntax"
        if exc.category == "schema":
            return "retry", "fixable_schema"
        return "error", "service"
    return "error", "service"


REPAIRABLE = {"fixable_syntax", "fixable_schema"}
