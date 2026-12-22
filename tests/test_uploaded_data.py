from decimal import Decimal

import pytest

from bi_agent.agents.supervisor import run_assistant
from bi_agent.ingestion.sources import SourceError
from bi_agent.models import FakeModel
from bi_agent.skills.ecommerce import order_source
from bi_agent.workspaces import create_workspace, list_workspaces, save_ecommerce_mapping


SALES_CSV = "编号,日期,净额,地区,分类,应付\nA,2025/1/8,100.20,华东,配件,102.20\nB,2025-02-07,150.00,华北,配件,\nC,2025-03-05,70.00,华东,家居,70.00\n".encode("utf-8-sig")


def mapped_orders(config, payload=SALES_CSV):
    build = create_workspace([("orders.csv", payload)], config, index=False)
    mapping = dict(table=build.tables[0].table_name, key="编号", date="日期", amount="净额", currency="CNY")
    assert order_source(build.tables, mapping)
    save_ecommerce_mapping(build.workspace, mapping)
    return list_workspaces(config.workspace_dir)[0]


def test_uploaded_csv_is_queryable_outside_olist_months(workspace_config):
    workspace = mapped_orders(workspace_config)
    options = dict(workspace=workspace, workspace_dir=workspace_config.workspace_dir)
    result = run_assistant("2025年1月至3月销售额趋势", model=None, **options)
    assert result.status == "ok" and "CNY" in result.answer
    assert sum(Decimal(str(row[1])) for row in result.rows.rows) == Decimal("320.20")
    assert run_assistant("客单价是多少", model=None, **options).rows.rows == ((106.73,),)
    model = FakeModel([{"intent": "query"}, {
        "sql": "SELECT SUM(净额) AS sales FROM t1_orders WHERE substr(日期,1,7)=? AND 地区=?",
        "params": ["2025-01", "华东"],
    }])
    region = run_assistant("2025年1月华东销售额", model=model, **options)
    assert region.status == "ok" and region.rows.rows == ((100.20,),)
    assert region.rows.params[-1] == "华东"


def test_unmapped_payment_does_not_use_sales(workspace_config):
    workspace = mapped_orders(workspace_config)
    result = run_assistant("2025年1月实付金额", model=None, workspace=workspace,
                           workspace_dir=workspace_config.workspace_dir)
    assert result.status == "clarify" and not result.sql and not result.rows


def test_bad_reimport_preserves_active_snapshot(workspace_config):
    workspace = mapped_orders(workspace_config)
    prior = workspace.db_path.read_bytes()
    with pytest.raises(SourceError):
        create_workspace([("empty.csv", b"")], workspace_config,
                         workspace_id=workspace.workspace_id, index=False)
    assert workspace.db_path.read_bytes() == prior
    duplicate = create_workspace([("orders.csv", SALES_CSV.replace(b"B,", b"A,"))], workspace_config,
                                 workspace_id="duplicates", index=False)
    assert order_source(duplicate.tables, workspace.ecommerce) is None


def test_overview_does_not_compare_across_a_missing_month(workspace_config):
    workspace = mapped_orders(workspace_config, "编号,日期,净额\nA,2025-01-09,10\nB,2025-03-01,20\n".encode())
    result = run_assistant("各月销售额趋势及原因", model=None, workspace=workspace,
                           workspace_dir=workspace_config.workspace_dir)
    assert result.status == "ok" and "缺少连续月份" in result.answer
    assert "销售额环比拆解" not in result.answer
    assert result.rows.rows == (("2025-01", 10, 1), ("2025-03", 20, 1))
