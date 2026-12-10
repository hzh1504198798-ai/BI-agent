"""只读 SQL 护栏：保证任意工作区的数据库只能被查询，不能被修改。

三层防护依次生效：语法树白名单 → 只读连接（mode=ro + query_only）
→ 授权回调与执行超时。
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

# 生成 SQL 时允许使用的标量、聚合与日期函数白名单。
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

# 即使 sqlglot 能解析，也一律禁止的语句类型。
FORBIDDEN = (
    exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Transaction,
    exp.Commit, exp.Rollback, exp.Pragma, exp.Attach, exp.Detach, exp.Into, exp.Command,
    exp.LoadData, exp.Grant, exp.TruncateTable,
)


class SqlRejected(ValueError):
    """语句不属于允许的只读查询。属于策略拒绝，不会重试。"""

    code = "security_blocked"


class SqlSyntaxError(ValueError):
    """语句无法解析。可以让模型改写后重试。"""

    code = "fixable_syntax"


class SqlSchemaError(ValueError):
    """语句引用了不存在的列，通常说明模型编了列名。"""

    code = "fixable_schema"


class SqlFailure(RuntimeError):
    """语句通过了校验，但执行阶段失败。"""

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
    """列出工作区里所有可被查询的表，排除内部元数据表。

    参数：
        db_path: 工作区数据库路径。
    返回：
        表名集合。
    """
    with closing(sqlite3.connect(Path(db_path))) as db:
        names = [
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')").fetchall()
        ]
    return {name for name in names if not name.casefold().startswith(RESERVED_PREFIX)}


def column_catalog(db_path: Path) -> dict[str, set[str]]:
    """记录每张表的真实列名，用来识破 SQLite 的双引号陷阱。

    SQLite 会把不存在的 "列名" 当成字符串常量，导致 SUM("不存在")
    静默返回 0。这里用真实列名做对照，才能报出错误。

    参数：
        db_path: 工作区数据库路径。
    返回：
        {表名: {列名}} 的字典。
    """
    catalog: dict[str, set[str]] = {}
    with closing(sqlite3.connect(Path(db_path))) as db:
        for name in user_tables(db_path):
            catalog[name] = {
                str(row[1]).casefold()
                for row in db.execute(f'PRAGMA table_info("{name}")').fetchall()
            }
    return catalog


def validate_sql(sql: str, allowed_tables: set[str], columns: dict[str, set[str]] | None = None) -> exp.Expression:
    """解析并校验一条语句；不是安全的只读查询就抛异常。

    参数：
        sql: 待校验的 SQL。
        allowed_tables: 允许访问的表名集合。
        columns: 真实列名目录，用于识破伪列名。
    返回：
        None；通过校验时正常返回。
    异常：
        SqlSyntaxError / SqlSchemaError / SqlRejected。
    """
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
    """校验、执行，并返回有行数上限的结果集。

    参数：
        db_path: 工作区数据库路径。
        sql: 已通过的查询。
        params: 绑定参数。
    返回：
        含列名、行、行数与耗时的结果对象。
    异常：
        SqlFailure（执行失败或超时）。
    """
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
    except ValueError as exc:  # 参数个数不对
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
    """把异常映射成「状态 + 错误码」，供上层决定是否重试。

    参数：
        exc: 捕获到的异常。
    返回：
        (status, code) 二元组。
    """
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
