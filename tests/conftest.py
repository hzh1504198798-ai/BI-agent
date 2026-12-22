import csv
from pathlib import Path

import pytest

from bi_agent.agents.supervisor import run_assistant
from bi_agent.config import Config
from bi_agent.ingestion.profiler import read_profiles
from bi_agent.rag.vector_store import release_clients
from bi_agent.workspaces import create_workspace

HR_DIR = Path(__file__).resolve().parents[1] / "data" / "samples" / "hr"


@pytest.fixture
def csv_dir(tmp_path):
    tables = {
        "orders": (
            ["order_id", "customer_id", "order_status", "order_purchase_timestamp"],
            [
                ("dec", "a", "delivered", "2016-12-31 12:00:00"),
                ("jan1", "a", "delivered", "2017-01-01 12:00:00"),
                ("jan2", "b", "delivered", "2017-01-31 23:59:59"),
                ("feb", "a", "delivered", "2017-02-01 00:00:00"),
                ("cancel", "b", "canceled", "2017-02-01 12:00:00"),
                ("mar", "a", "delivered", "2017-03-01 12:00:00"),
            ],
        ),
        "order_items": (
            ["order_id", "order_item_id", "product_id", "price", "freight_value"],
            [
                ("dec", 1, "p1", "50.00", "2.00"),
                ("jan1", 1, "p1", "70.00", "4.00"),
                ("jan1", 2, "p2", "30.00", "6.00"),
                ("jan2", 1, "p2", "100.00", "1.00"),
                ("feb", 1, "p1", "110.00", "3.00"),
                ("cancel", 1, "p1", "900.00", "1.00"),
                ("mar", 1, "p1", "120.00", "3.00"),
            ],
        ),
        "order_payments": (
            ["order_id", "payment_sequential", "payment_value"],
            [("jan1", 1, "55.00"), ("jan1", 2, "55.00"), ("jan2", 1, "101.00")],
        ),
        "products": (["product_id", "product_category_name"], [("p1", "tech"), ("p2", "")]),
        "customers": (
            ["customer_id", "customer_unique_id", "customer_state"],
            [("a", "person-a", "SP"), ("b", "person-b", "RJ")],
        ),
    }
    directory = tmp_path / "raw"
    directory.mkdir()
    for name, (columns, rows) in tables.items():
        with (directory / f"olist_{name}_dataset.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)
    return directory

@pytest.fixture
def workspace_config(tmp_path):
    """离线配置：使用本地嵌入后端，并把工作区目录隔离到临时目录。

    所有需要模型或网络的测试都不应该依赖外部服务。
    """
    return Config(
        db_path=tmp_path / "unused.db",
        trace_path=tmp_path / "trace.jsonl",
        base_url="https://example.invalid",
        model="fake",
        api_key="",
        workspace_dir=tmp_path / "workspaces",
        embedding_backend="local",
    )


@pytest.fixture
def hr_workspace(workspace_config):
    """第二个行业的样例工作区：员工、部门、两份费用表与一份制度文档。

    用来验证平台不是只为电商数据写的。
    """
    files = [
        (f"hr/{path.name}", path.read_bytes())
        for path in sorted(HR_DIR.iterdir())
        if path.suffix in {".csv", ".xlsx", ".md"}
    ]
    build = create_workspace(files, workspace_config)
    yield workspace_config, build
    release_clients()


@pytest.fixture
def shop(csv_dir, workspace_config):
    files = [(path.name, path.read_bytes()) for path in sorted(csv_dir.glob("*.csv"))]
    build = create_workspace(files, workspace_config, index=False)
    return build.workspace, workspace_config



@pytest.fixture
def ask_shop(shop, monkeypatch):
    """走真实主管和两个专员，不从本机发现外部工具。"""
    workspace, config = shop
    monkeypatch.setattr("bi_agent.agents.supervisor.available_tools", lambda: [])

    def ask(question, model=None, **kwargs):
        return run_assistant(question, model=model, workspace=workspace, workspace_dir=config.workspace_dir,
                             trace_id="shop", trace_path=config.trace_path, **kwargs)

    return ask


@pytest.fixture
def shop_tables(shop):
    return {Path(t.source).stem.removeprefix("olist_").removesuffix("_dataset"): t.table_name
            for t in read_profiles(shop[0].db_path)}
