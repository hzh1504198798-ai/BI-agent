"""Automatic schema profiling and relationship inference.

The profile is what the model actually sees instead of raw rows: types, blank
rates, value ranges, a few samples and candidate joins. It is persisted into the
workspace database so retrieval can run without rescanning every table.
"""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from bi_agent.state import ColumnProfile, JoinHint, TableProfile

SAMPLE_LIMIT = 5
IDENTIFIER = re.compile(r"(?:^|_)(?:id|no|code|key)$|编号|编码|代码|单号", re.IGNORECASE)
DATE_LIKE = re.compile(r"^\d{4}-\d{2}-\d{2}")
RESERVED_TABLE_PREFIX = "_bi_"


def quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def is_reserved(table_name: str) -> bool:
    return table_name.casefold().startswith(RESERVED_TABLE_PREFIX)


def connect(db_path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(Path(db_path))
    db.row_factory = sqlite3.Row
    return db


def _column_catalog(db: sqlite3.Connection) -> dict[str, dict]:
    """Read the ingest-time column catalog written by the table loader."""
    try:
        rows = db.execute("SELECT table_name, source, original_name, columns_json, row_count FROM _bi_tables").fetchall()
    except sqlite3.DatabaseError:
        return {}
    catalog: dict[str, dict] = {}
    for row in rows:
        try:
            columns = json.loads(row["columns_json"])
        except (TypeError, ValueError):
            columns = []
        catalog[row["table_name"]] = {
            "source": row["source"],
            "original_name": row["original_name"],
            "columns": columns,
            "row_count": row["row_count"],
        }
    return catalog


def _logical_type(kind: str | None, declared: str, name: str) -> str:
    """Carry the ingest-time kind through, because dates are stored as TEXT."""
    kind = (kind or "").casefold()
    if kind == "date":
        return "date"
    if kind == "integer" or declared == "INTEGER":
        return "identifier" if IDENTIFIER.search(name) else "integer"
    if kind == "real" or declared == "REAL":
        return "number"
    return "identifier" if IDENTIFIER.search(name) else "text"


def _short(value) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= 48 else text[:45] + "…"


def _profile_table(db: sqlite3.Connection, table_name: str, declared: list[dict], source: str, original: str) -> TableProfile:
    total = db.execute(f"SELECT COUNT(*) FROM {quote_ident(table_name)}").fetchone()[0]
    columns: list[ColumnProfile] = []
    quoted_table = quote_ident(table_name)
    for entry in declared:
        name = entry["name"]
        declared_type = entry.get("declared_type", "TEXT")
        column = quote_ident(name)
        blank = (
            "CASE WHEN {c} IS NULL OR CAST({c} AS TEXT) = '' THEN 1 ELSE 0 END".format(c=column)
        )
        row = db.execute(
            f"SELECT SUM({blank}), COUNT(DISTINCT {column}), MIN({column}), MAX({column}) FROM {quoted_table}"
        ).fetchone()
        null_count = row[0] or 0
        samples = tuple(
            str(item[0])
            for item in db.execute(
                f"SELECT DISTINCT {column} FROM {quoted_table} "
                f"WHERE {column} IS NOT NULL AND CAST({column} AS TEXT) <> '' "
                f"ORDER BY {column} LIMIT ?",
                (SAMPLE_LIMIT,),
            )
        )
        columns.append(
            ColumnProfile(
                name=name,
                declared_type=declared_type,
                logical_type=_logical_type(entry.get("kind"), declared_type, name),
                null_rate=(null_count / total) if total else 0.0,
                distinct_count=row[1] or 0,
                samples=tuple(_short(value) or "" for value in samples),
                minimum=_short(row[2]),
                maximum=_short(row[3]),
            )
        )
    return TableProfile(
        table_name=table_name,
        source=source,
        row_count=total,
        columns=tuple(columns),
        original_name=original or None,
    )


def _overlaps(db: sqlite3.Connection, left: str, left_column: str, right: str, right_column: str) -> bool:
    """Cheap existence probe: do the two columns actually share a value?"""
    try:
        found = db.execute(
            f"SELECT 1 FROM {quote_ident(left)} AS a "
            f"JOIN {quote_ident(right)} AS b ON a.{quote_ident(left_column)} = b.{quote_ident(right_column)} "
            f"LIMIT 1"
        ).fetchone()
    except sqlite3.DatabaseError:
        return False
    return found is not None


def infer_joins(db: sqlite3.Connection, profiles: list[TableProfile]) -> list[JoinHint]:
    """Join candidates: identical identifier-shaped column names across tables."""
    by_name: dict[str, list[tuple[str, ColumnProfile]]] = {}
    for profile in profiles:
        for column in profile.columns:
            if column.logical_type != "identifier":
                continue
            if column.distinct_count < 2:
                continue
            by_name.setdefault(column.name.casefold(), []).append((profile.table_name, column))

    hints: list[JoinHint] = []
    for entries in by_name.values():
        if len(entries) < 2:
            continue
        for index, (left_table, left_column) in enumerate(entries):
            for right_table, right_column in entries[index + 1:]:
                if left_table == right_table:
                    continue
                verified = _overlaps(db, left_table, left_column.name, right_table, right_column.name)
                hints.append(
                    JoinHint(
                        left_table=left_table,
                        left_column=left_column.name,
                        right_table=right_table,
                        right_column=right_column.name,
                        reason="同名列且样本可关联" if verified else "同名列，尚未验证取值重叠",
                    )
                )
    hints.sort(key=lambda hint: (hint.left_table, hint.left_column, hint.right_table))
    return hints


def attach_join_hints(profiles: list[TableProfile], hints: list[JoinHint]) -> list[TableProfile]:
    by_table: dict[str, list[str]] = {}
    for hint in hints:
        text = f"{hint.left_table}.{hint.left_column} = {hint.right_table}.{hint.right_column}（{hint.reason}）"
        by_table.setdefault(hint.left_table, []).append(text)
        counterpart = (
            f"{hint.right_table}.{hint.right_column} = {hint.left_table}.{hint.left_column}（{hint.reason}）"
        )
        by_table.setdefault(hint.right_table, []).append(counterpart)
    merged = []
    for profile in profiles:
        text = tuple(by_table.get(profile.table_name, ()))
        merged.append(
            TableProfile(
                table_name=profile.table_name,
                source=profile.source,
                row_count=profile.row_count,
                columns=profile.columns,
                original_name=profile.original_name,
                join_hints=text,
            )
        )
    return merged


def profile_database(db_path: Path) -> list[TableProfile]:
    """Profile every ingested user table of a workspace database."""
    with closing(connect(db_path)) as db:
        catalog = _column_catalog(db)
        names = [
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            if not is_reserved(row[0])
        ]
        profiles = []
        for table_name in names:
            entry = catalog.get(table_name, {})
            profiles.append(
                _profile_table(
                    db,
                    table_name,
                    entry.get("columns", []),
                    entry.get("source", table_name),
                    entry.get("original_name", ""),
                )
            )
        hints = infer_joins(db, profiles)
        profiles = attach_join_hints(profiles, hints)
        _persist(db, profiles)
        db.commit()
    return profiles


def _persist(db: sqlite3.Connection, profiles: list[TableProfile]) -> None:
    db.execute("CREATE TABLE IF NOT EXISTS _bi_profile (table_name TEXT PRIMARY KEY, profile_json TEXT NOT NULL)")
    for profile in profiles:
        db.execute(
            "INSERT OR REPLACE INTO _bi_profile VALUES (?, ?)",
            (profile.table_name, json.dumps(_as_json(profile), ensure_ascii=False)),
        )


def _as_json(profile: TableProfile) -> dict:
    return {
        "table_name": profile.table_name,
        "source": profile.source,
        "row_count": profile.row_count,
        "original_name": profile.original_name,
        "join_hints": list(profile.join_hints),
        "columns": [
            {
                "name": column.name,
                "declared_type": column.declared_type,
                "logical_type": column.logical_type,
                "null_rate": column.null_rate,
                "distinct_count": column.distinct_count,
                "samples": list(column.samples),
                "minimum": column.minimum,
                "maximum": column.maximum,
            }
            for column in profile.columns
        ],
    }


def read_profiles(db_path: Path) -> list[TableProfile]:
    """Read persisted profiles. Recomputes when an older workspace lacks them.

    A workspace can disappear while a browser session still points at it, so a
    missing database is "no tables" rather than an exception.
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        return []
    try:
        with closing(connect(db_path)) as db:
            try:
                rows = db.execute("SELECT profile_json FROM _bi_profile ORDER BY table_name").fetchall()
            except sqlite3.DatabaseError:
                rows = []
    except sqlite3.DatabaseError:
        return []
    if not rows:
        return profile_database(db_path)
    profiles = []
    for row in rows:
        data = json.loads(row[0])
        profiles.append(
            TableProfile(
                table_name=data["table_name"],
                source=data["source"],
                row_count=data["row_count"],
                original_name=data.get("original_name"),
                join_hints=tuple(data.get("join_hints", ())),
                columns=tuple(
                    ColumnProfile(
                        name=column["name"],
                        declared_type=column["declared_type"],
                        logical_type=column["logical_type"],
                        null_rate=column["null_rate"],
                        distinct_count=column["distinct_count"],
                        samples=tuple(column.get("samples", ())),
                        minimum=column.get("minimum"),
                        maximum=column.get("maximum"),
                    )
                    for column in data.get("columns", [])
                ),
            )
        )
    return profiles


def schema_text(profile: TableProfile) -> str:
    """High-density text used both for embedding and for prompt context."""
    lines = [f"表 {profile.table_name}（来源 {profile.source}，{profile.row_count} 行）"]
    if profile.original_name and profile.original_name != profile.source:
        lines.append(f"原始名称：{profile.original_name}")
    for column in profile.columns[:32]:
        detail = f"{column.name} {column.declared_type}"
        if column.logical_type in {"identifier", "date"}:
            detail += f"（{column.logical_type}）"
        if column.null_rate:
            detail += f"，空值 {column.null_rate:.0%}"
        if column.minimum is not None and column.maximum is not None:
            detail += f"，范围 {column.minimum}~{column.maximum}"
        if column.samples and column.logical_type != "number":
            detail += "，样例 " + "、".join(column.samples[:3])
        lines.append("列：" + detail)
    for hint in profile.join_hints[:4]:
        lines.append(f"候选关联：{hint}")
    return "\n".join(lines)
