import json
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp


VIEWS = {"bi_orders", "bi_items"}
VIEW_SOURCES = VIEWS | {"item_totals", "payment_totals"}
FUNCTIONS = {"coalesce", "count", "nullif", "substr", "sum"}


class QueryRejected(ValueError):
    pass


class QueryFailure(RuntimeError):
    def __init__(self, category: str):
        super().__init__(category)
        self.category = category


@dataclass(frozen=True)
class QueryRows:
    rows: list[dict]
    truncated: bool


def validate_sql(sql: str) -> None:
    if len(sql) > 12_000:
        raise QueryRejected("Query exceeds the length limit.")
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.SqlglotError as exc:
        raise QueryRejected("Invalid SQL.") from exc
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise QueryRejected("Expected one SELECT statement.")
    statement = statements[0]
    tables = list(statement.find_all(exp.Table))
    if (
        len(tables) != 1
        or not isinstance(tables[0].this, exp.Identifier)
        or tables[0].name.lower() not in VIEWS
        or tables[0].db
        or tables[0].catalog
        or any(statement.find_all(exp.Subquery, exp.CTE, exp.Join, exp.Into))
    ):
        raise QueryRejected("Only the approved analysis views can be queried.")


def _authorize(action, name, column_or_function, database, source):
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and database == "main":
        if name in VIEWS or source in VIEW_SOURCES:
            return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and column_or_function in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _connect(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=1)


def read_profile(db_path: Path) -> dict:
    with closing(_connect(db_path)) as db:
        entry = db.execute("SELECT profile_json FROM dataset_profile").fetchone()
    if not entry:
        raise QueryFailure("missing_data_profile")
    return json.loads(entry[0])


def execute_readonly_sql(
    db_path: Path, sql: str, params: tuple, *, max_rows: int = 500, timeout: float = 3,
) -> QueryRows:
    validate_sql(sql)
    if max_rows < 1 or timeout <= 0:
        raise ValueError("A query requires positive time and result limits.")
    try:
        with closing(_connect(db_path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only = ON")
            db.set_authorizer(_authorize)
            deadline = time.monotonic() + timeout
            db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            cursor = db.execute(sql, params)
            records = cursor.fetchmany(max_rows + 1)
    except sqlite3.DatabaseError as exc:
        code = getattr(exc, "sqlite_errorcode", 0)
        if code == sqlite3.SQLITE_AUTH:
            raise QueryRejected("The database denied this operation.") from exc
        if code == sqlite3.SQLITE_INTERRUPT:
            raise QueryFailure("query_timeout") from exc
        if str(exc).startswith(("no such column:", "no such table:", "near ")):
            raise QueryFailure("sql_shape") from exc
        raise QueryFailure("database_unavailable") from exc
    return QueryRows(rows=[dict(record) for record in records[:max_rows]], truncated=len(records) > max_rows)
