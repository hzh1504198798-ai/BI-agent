"""构建供离线评测与对账使用的 Olist 整数分快照，不参与工作台建库。"""

import argparse
import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory


OLIST_FIRST_ANALYSIS_MONTH = "2017-01"
OLIST_LAST_ANALYSIS_MONTH = "2018-08"


def money_cents(value: str) -> int:
    amount = Decimal(value) * 100
    if not amount.is_finite() or amount != amount.to_integral_value() or amount < 0:
        raise ValueError(f"Invalid currency amount: {value}")
    return int(amount)


def purchase_time(value: str) -> str:
    return datetime.fromisoformat(value).isoformat(sep=" ", timespec="seconds")


TABLES = {
    "customers": {
        "customer_id": str, "customer_unique_id": str, "customer_state": str,
    },
    "products": {
        "product_id": str, "product_category_name": str,
    },
    "orders": {
        "order_id": str, "customer_id": str, "order_status": str,
        "order_purchase_timestamp": purchase_time,
    },
    "order_items": {
        "order_id": str, "order_item_id": int, "product_id": str,
        "price": money_cents, "freight_value": money_cents,
    },
    "order_payments": {
        "order_id": str, "payment_sequential": int, "payment_value": money_cents,
    },
}

RAW_SCHEMA = """
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY NOT NULL CHECK (customer_id <> ''),
    customer_unique_id TEXT NOT NULL, customer_state TEXT NOT NULL
);
CREATE TABLE products (
    product_id TEXT PRIMARY KEY NOT NULL CHECK (product_id <> ''),
    product_category_name TEXT NOT NULL
);
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY NOT NULL CHECK (order_id <> ''),
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    order_status TEXT NOT NULL CHECK (order_status <> ''),
    order_purchase_timestamp TEXT NOT NULL
);
CREATE TABLE order_items (
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    order_item_id INTEGER NOT NULL CHECK (order_item_id > 0),
    product_id TEXT NOT NULL REFERENCES products(product_id),
    price INTEGER NOT NULL, freight_value INTEGER NOT NULL,
    PRIMARY KEY (order_id, order_item_id)
);
CREATE TABLE order_payments (
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    payment_sequential INTEGER NOT NULL,
    payment_value INTEGER NOT NULL,
    PRIMARY KEY (order_id, payment_sequential)
);
CREATE INDEX orders_status_time ON orders(order_status, order_purchase_timestamp);
CREATE INDEX orders_customer ON orders(customer_id);
CREATE INDEX items_product ON order_items(product_id);
CREATE TABLE dataset_profile (profile_json TEXT NOT NULL);
"""


def build_bi_views(db: sqlite3.Connection) -> None:
    db.executescript("""
        CREATE VIEW bi_items AS
        SELECT o.order_id, i.order_item_id, o.order_purchase_timestamp AS purchased_at,
               COALESCE(NULLIF(c.customer_state, ''), '未知') AS state,
               COALESCE(NULLIF(p.product_category_name, ''), '未知') AS category,
               i.price AS sales_cents
        FROM orders o
        JOIN order_items i ON o.order_id = i.order_id
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN products p ON i.product_id = p.product_id
        WHERE o.order_status = 'delivered';

        CREATE VIEW bi_orders AS
        WITH item_totals AS (
            SELECT order_id, SUM(price) AS sales_cents
            FROM order_items GROUP BY order_id
        ),
        payment_totals AS (
            SELECT order_id, SUM(payment_value) AS payment_cents
            FROM order_payments GROUP BY order_id
        )
        SELECT o.order_id, o.order_purchase_timestamp AS purchased_at,
               COALESCE(NULLIF(c.customer_state, ''), '未知') AS state,
               i.sales_cents, p.payment_cents
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN item_totals i ON o.order_id = i.order_id
        LEFT JOIN payment_totals p ON o.order_id = p.order_id
        WHERE o.order_status = 'delivered';
    """)


def _load_table(db: sqlite3.Connection, file: Path, name: str) -> None:
    columns = TABLES[name]
    placeholders = ", ".join("?" for _ in columns)
    statement = f"INSERT INTO {name} ({', '.join(columns)}) VALUES ({placeholders})"
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{file.name} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                if any(row[column] is None for column in columns):
                    raise ValueError("Missing cell")
                values = tuple(convert(row[column].strip()) for column, convert in columns.items())
                db.execute(statement, values)
            except (ValueError, InvalidOperation, sqlite3.IntegrityError) as exc:
                raise ValueError(f"{file.name}:{reader.line_num}: {exc}") from exc


def profile_dataset(db: sqlite3.Connection, hashes: dict[str, str]) -> dict:
    row_counts = {name: db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in TABLES}
    if not all(row_counts.values()):
        raise ValueError("At least one Olist table contains no rows.")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Olist foreign key check failed.")
    start, end = db.execute(
        "SELECT MIN(order_purchase_timestamp), MAX(order_purchase_timestamp) FROM orders"
    ).fetchone()
    month_counts = dict(db.execute("""
        SELECT substr(order_purchase_timestamp, 1, 7), COUNT(*)
        FROM orders GROUP BY 1 ORDER BY 1
    """))
    items = db.execute("SELECT COUNT(DISTINCT order_id), SUM(sales_cents) FROM bi_items").fetchone()
    orders = db.execute("SELECT COUNT(*), SUM(sales_cents) FROM bi_orders").fetchone()
    if items != orders or not orders[0]:
        raise ValueError("Eligible orders and item totals did not reconcile.")
    return {
        "row_counts": row_counts,
        "source_start": start,
        "source_end": end,
        "month_counts": month_counts,
        "complete_months": [
            month for month in month_counts if start[:7] < month < end[:7]
            and OLIST_FIRST_ANALYSIS_MONTH <= month <= OLIST_LAST_ANALYSIS_MONTH
        ],
        "statuses": dict(db.execute("SELECT order_status, COUNT(*) FROM orders GROUP BY order_status")),
        "orders_without_items": db.execute("""
            SELECT COUNT(*) FROM orders o
            WHERE NOT EXISTS (SELECT 1 FROM order_items i WHERE o.order_id = i.order_id)
        """).fetchone()[0],
        "orders_without_payments": db.execute(
            "SELECT COUNT(*) FROM bi_orders WHERE payment_cents IS NULL"
        ).fetchone()[0],
        "items_without_category": db.execute(
            "SELECT COUNT(*) FROM order_items i JOIN products p USING(product_id) WHERE p.product_category_name = ''"
        ).fetchone()[0],
        "eligible_orders": orders[0],
        "sales_cents": orders[1],
        "sha256": hashes,
    }


def load_olist_to_sqlite(csv_dir: Path, db_path: Path) -> dict:
    csv_dir = Path(csv_dir)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    files = {table: csv_dir / f"olist_{table}_dataset.csv" for table in TABLES}
    hashes = {}
    for table, file in files.items():
        with file.open("rb") as stream:
            hashes[table] = hashlib.file_digest(stream, "sha256").hexdigest()

    with TemporaryDirectory(dir=db_path.parent, prefix=".olist-load-") as scratch:
        temporary = Path(scratch) / "olist.db"
        with closing(sqlite3.connect(temporary)) as db:
            db.executescript(RAW_SCHEMA)
            for name, file in files.items():
                _load_table(db, file, name)
            build_bi_views(db)
            profile = profile_dataset(db, hashes)
            db.execute("INSERT INTO dataset_profile VALUES (?)", (json.dumps(profile, ensure_ascii=False),))
            db.commit()
        temporary.replace(db_path)
    return profile


def main():
    parser = argparse.ArgumentParser(description="Import the five Olist CSVs and verify the analysis views.")
    parser.add_argument("--csv-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--db", type=Path, default=Path("data/olist.db"))
    args = parser.parse_args()
    try:
        profile = load_olist_to_sqlite(args.csv_dir, args.db)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Import failed: {error}\n")
    print(json.dumps(profile, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
