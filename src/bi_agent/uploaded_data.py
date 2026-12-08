import csv
import hashlib
import io
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from decimal import InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

from bi_agent.data import money_cents, purchase_time


SCHEMA = """
CREATE TABLE imported_orders (
    order_id TEXT PRIMARY KEY NOT NULL, purchased_at TEXT NOT NULL,
    sales_cents INTEGER NOT NULL, state TEXT NOT NULL, category TEXT NOT NULL,
    payment_cents INTEGER
);
CREATE INDEX imported_orders_purchase ON imported_orders(purchased_at);
CREATE VIEW bi_items AS
SELECT order_id, 1 AS order_item_id, purchased_at, state, category, sales_cents FROM imported_orders;
CREATE VIEW bi_orders AS
SELECT order_id, purchased_at, state, sales_cents, payment_cents FROM imported_orders;
CREATE TABLE dataset_profile (profile_json TEXT NOT NULL);
"""


@dataclass(frozen=True)
class CsvMapping:
    purchased_at: str
    sales: str
    order_id: str | None = None
    region: str | None = None
    category: str | None = None
    payment: str | None = None


def _reader(payload: bytes) -> csv.DictReader:
    if len(payload) > 15 * 1024 * 1024:
        raise ValueError("CSV 文件上限为 15 MB。")
    try:
        content = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            content = payload.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise ValueError("请使用 UTF-8 或 GB18030 编码的 CSV 文件。") from exc
    return csv.DictReader(io.StringIO(content, newline=""), strict=True)


def _columns(reader: csv.DictReader) -> list[str]:
    try:
        columns = [name.strip() for name in reader.fieldnames or []]
    except csv.Error as exc:
        raise ValueError("CSV 表头无效。") from exc
    if len(columns) < 2 or not all(columns) or len(set(columns)) != len(columns):
        raise ValueError("CSV 首行至少需要两个不同的非空列名。")
    reader.fieldnames = columns
    return columns


def csv_columns(payload: bytes) -> list[str]:
    return _columns(_reader(payload))


def _date(value: str) -> str:
    try:
        timestamp = purchase_time(value)
    except ValueError:
        for pattern in ("%Y/%m/%d", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d"):
            try:
                timestamp = datetime.strptime(value, pattern).isoformat(sep=" ", timespec="seconds")
                break
            except ValueError:
                continue
        else:
            raise ValueError("日期请使用 YYYY-MM-DD 或 YYYY/MM/DD 格式。") from None
    if not 1900 <= int(timestamp[:4]) < 9999:
        raise ValueError("日期年份超出支持范围。")
    return timestamp


def _amount(value: str) -> int:
    try:
        amount = money_cents(value)
    except (ValueError, InvalidOperation) as exc:
        raise ValueError("金额需为非负数字，最多保留两位小数。") from exc
    if amount > 10**12:
        raise ValueError("单笔金额过大。")
    return amount


def load_order_csv(payload: bytes, db_path: Path, mapping: CsvMapping, *, currency: str) -> dict:
    currency = currency.strip().upper()
    if not re.fullmatch(r"[A-Z]{3}", currency):
        raise ValueError("请输入三位币种代码，例如 CNY、BRL 或 USD。")
    reader = _reader(payload)
    column_names = _columns(reader)
    mapped = (mapping.purchased_at, mapping.sales, mapping.order_id, mapping.region, mapping.category, mapping.payment)
    if mapping.purchased_at == mapping.sales or any(column and column not in column_names for column in mapped):
        raise ValueError("请选择有效且不同的日期和销售额列。")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=db_path.parent) as scratch:
        staged = Path(scratch) / "orders.db"
        with closing(sqlite3.connect(staged)) as db:
            db.executescript(SCHEMA)
            try:
                for number, row in enumerate(reader, start=1):
                    if number > 150_000:
                        raise ValueError("CSV 最多支持 150,000 行订单。")
                    if None in row or any(value is None for value in row.values()):
                        raise ValueError(f"第 {reader.line_num} 行的列数与表头不同。")
                    order_id = row[mapping.order_id].strip() if mapping.order_id else str(number)
                    if not order_id:
                        raise ValueError(f"第 {reader.line_num} 行缺少订单编号。")
                    region = row[mapping.region].strip() if mapping.region else ""
                    category = row[mapping.category].strip() if mapping.category else ""
                    payment = row[mapping.payment].strip() if mapping.payment else ""
                    try:
                        db.execute("INSERT INTO imported_orders VALUES (?, ?, ?, ?, ?, ?)", (
                            order_id, _date(row[mapping.purchased_at].strip()), _amount(row[mapping.sales].strip()),
                            region or "未知", category or "未知", _amount(payment) if payment else None,
                        ))
                    except ValueError as exc:
                        raise ValueError(f"第 {reader.line_num} 行。{exc}") from exc
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"第 {reader.line_num} 行订单编号重复，请先整理为每行一笔订单。") from exc
            except csv.Error as exc:
                raise ValueError(f"第 {reader.line_num} 行 CSV 格式无效。") from exc
            count, total, paid, start, end = db.execute(
                "SELECT COUNT(*), SUM(sales_cents), COUNT(payment_cents), MIN(purchased_at), MAX(purchased_at) FROM imported_orders"
            ).fetchone()
            if not count:
                raise ValueError("CSV 没有订单记录。")
            months = [row[0] for row in db.execute("SELECT DISTINCT substr(purchased_at, 1, 7) FROM imported_orders ORDER BY 1")]
            profile = {
                "source_type": "uploaded_orders", "currency": currency, "complete_months": months,
                "source_start": start, "source_end": end, "row_counts": {"orders": count},
                "eligible_orders": count, "sales_cents": total, "orders_without_payments": count - paid,
                "dimensions": ["month", *(["state"] if mapping.region else []), *(["category"] if mapping.category else [])],
                "has_payments": bool(paid), "sha256": {"upload": hashlib.sha256(payload).hexdigest()},
            }
            db.execute("INSERT INTO dataset_profile VALUES (?)", (json.dumps(profile, ensure_ascii=False),))
            db.commit()
        staged.replace(db_path)
    return profile
