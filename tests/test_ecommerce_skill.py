"""统一工作台的电商领域技能与通用取数之间的边界。"""

import json
import sys

import pytest

from bi_agent.agents.supervisor import run_assistant
from bi_agent.cli import main
from bi_agent.memory import MetricMemory, load, save
from bi_agent.models import ModelResponse
from bi_agent.skills.ecommerce import order_source, plan_ecommerce
from bi_agent.telemetry import read_trace
from bi_agent.workspaces import create_workspace, list_workspaces, save_ecommerce_mapping


def ask(shop, question, model=None, **kwargs):
    workspace, config = shop
    return run_assistant(question, model=model, workspace=workspace, workspace_dir=config.workspace_dir,
                         trace_path=config.trace_path, trace_id="shop", **kwargs)


@pytest.mark.parametrize("question, expected", [
    ("2017年1月的销售额是多少？", 200),
    ("2017年1月订单量", 2),
    ("2017年1月客单价", 100),
    ("2017年1月支付金额", 211),
    ("2017-01 至 2017-02 的销售额合计", 310),
    ("2017年1月至2月的客单价", 103.33),
    ("2017年总销售额", 430),
])
def test_order_grain_and_payment_grain(shop, question, expected):
    result = ask(shop, question)
    assert result.status == "ok", result.answer
    assert result.rows.rows == ((expected,),)
    assert "BRL" in result.answer and "电商分析技能" in result.answer
    assert "canceled" not in result.sql and "delivered" in result.sql
    assert not load(shop[0].db_path)


def test_sales_trend_uses_verified_sql_without_a_model_or_index(shop):
    definition = MetricMemory("销售额", "SUM(price)", source="user", filter="order_status = 'delivered'")
    save(shop[0].db_path, definition)
    result = ask(shop, "2017年1月至2017年3月的销售额趋势，为什么会出现这样的趋势，接下来该如何进行改善",
                 embedder_factory=lambda: pytest.fail("无需请求在线向量"))
    assert result.status == "ok", result.answer
    assert result.rows.rows == (("2017-01", 200, 2), ("2017-02", 110, 1), ("2017-03", 120, 1))
    assert result.rows.params == ("2017-01-01", "2017-04-01")
    assert result.analysis.kind == "trend"
    assert list(result.analysis.chart_spec["data"][0]["y"]) == [200, 110, 120]
    assert "品类" not in result.answer and "改善建议" in result.answer
    assert "-100.00" in result.answer and "+10.00" in result.answer
    assert load(shop[0].db_path)["销售额"] == definition
    assert [event["step"] for event in read_trace(shop[1].trace_path, "shop")] == [
        "supervisor_classify", "skill_ecommerce", "supervisor_memory", "sql_check", "sql_execute",
        "analyst_compute", "analyst_verify", "supervisor_request",
    ]


@pytest.mark.parametrize("month,start,stop", [
    ("2017年10月", "2017-09-01", "2017-11-01"),
    ("2017-11", "2017-10-01", "2017-12-01"),
    ("2017年12月", "2017-11-01", "2018-01-01"),
    ("2017年1月", "2016-12-01", "2017-02-01"),
])
def test_previous_month_includes_two_whole_months(shop, month, start, stop):
    result = ask(shop, month + "销售额环比")
    assert result.rows and result.rows.params == (start, stop), result.answer
    assert result.status == ("ok" if month == "2017年1月" else "clarify")


def test_previous_month_compares_orders_and_value(shop):
    result = ask(shop, "2017年2月销售额环比及原因")
    assert result.status == "ok" and "-45.00%" in result.answer
    assert "订单量" in result.answer and "客单价" in result.answer


def test_monthly_aov_is_never_summed(shop):
    result = ask(shop, "2017年各月客单价")
    assert result.status == "ok" and result.analysis.kind == "trend"
    assert "累计" not in result.answer and "合计" not in result.analysis.metrics
    assert list(result.analysis.chart_spec["data"][0]["y"]) == [100, 110, 120]


def test_payment_missing_is_not_zero(shop):
    result = ask(shop, "2017年2月支付金额")
    assert result.status == "clarify" and result.rows.rows == ((None,),)


def test_conflicting_metric_and_unsupported_requests_go_to_general_agent(shop):
    class GeneralModel:
        prompts = []

        def complete(self, prompt):
            self.prompts.append(prompt)
            return ModelResponse({"intent": "clarify", "clarify": "请指定范围"})

    model = GeneralModel()
    for question in ("按品类分析销售额趋势", "2017年仅SP州销售额", "昨日销售额", "销售额同比",
                     "2017年1月2日销售额", "销售额和退款率", "如何提高销售额", "删除订单量"):
        assert ask(shop, question, model).answer == "请指定范围"
    save(shop[0].db_path, MetricMemory("销售额", "SUM(payment_value)", source="user"))
    assert ask(shop, "销售额是多少", model).answer == "请指定范围"
    assert len(model.prompts) == 9
    assert not any(e["step"] == "skill_ecommerce" for e in read_trace(shop[1].trace_path, "shop"))


def test_flat_mapping_requires_confirmation_and_unique_orders(workspace_config):
    csv = b"order_id,date,sales\nA,2025-01-08,70.50\nB,2025-02-14,125.00\n"
    build = create_workspace([("orders.csv", csv)], workspace_config, index=False)
    config = dict(table="t1_orders", key="order_id", date="date", amount="sales", currency="CNY")
    assert order_source(build.tables, {}) is None
    for invalid in (dict(amount="absent"), dict(date="sales"), dict(currency="??")):
        assert order_source(build.tables, {**config, **invalid}) is None
    save_ecommerce_mapping(build.workspace, config)
    workspace = list_workspaces(workspace_config.workspace_dir)[0]
    assert workspace.ecommerce == config
    result = ask((workspace, workspace_config), "销售额是多少")
    assert result.rows.rows == ((195.50,),) and "CNY" in result.answer
    duplicate = create_workspace([("orders.csv", csv.replace(b"B,", b"A,"))], workspace_config, index=False)
    assert order_source(duplicate.tables, config) is None
    assert plan_ecommerce("支付金额", order_source(build.tables, config), {}) is None


def test_cli_uses_same_workspaces_and_evidence(shop, monkeypatch, capsys):
    workspace, config = shop
    monkeypatch.setattr("bi_agent.cli.load_config", lambda: config)
    monkeypatch.setattr(sys, "argv", ["bi-agent", "--list"])
    main()
    assert workspace.workspace_id in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["bi-agent", "--workspace", workspace.workspace_id, "2017年2月销售额"])
    main()
    response = json.loads(capsys.readouterr().out)
    assert response["rows"]["rows"] == [[110]]
    assert response["rows"]["params"] == ["2017-02-01", "2017-03-01"]
    assert "电商分析技能" in response["answer"]


@pytest.mark.parametrize("question", ["2017年1月至2月销售额变化", "2017年1月至2月销售额分别是多少"])
def test_monthly_questions_do_not_collapse_into_one_total(shop, question):
    result = ask(shop, question)
    assert result.analysis.kind == "trend"
    assert result.rows.rows == (("2017-01", 200, 2), ("2017-02", 110, 1))


def test_month_only_flat_dates_respect_boundaries(workspace_config):
    csv = b"order_id,date,sales\nA,2025-01,20\nB,2025-02,30\nC,2025-03,100\n"
    build = create_workspace([("monthly.csv", csv)], workspace_config, index=False)
    save_ecommerce_mapping(build.workspace, dict(
        table="t1_monthly", key="order_id", date="date", amount="sales", currency="CNY"
    ))
    workspace = list_workspaces(workspace_config.workspace_dir)[0]
    result = ask((workspace, workspace_config), "2025年2月销售额环比")
    assert result.rows.rows == (("2025-01", 20, 1), ("2025-02", 30, 1))


def test_olist_default_is_visible_and_passed_to_general_sql(shop):
    class GeneralModel:
        def complete(self, prompt):
            if prompt.startswith("You are the supervisor"):
                return ModelResponse({"intent": "query"})
            self.prompt = prompt
            return ModelResponse({"sql": "SELECT COUNT(*) FROM t1_olist_customers_dataset"})

    model = GeneralModel()
    assert "order_status = 'delivered'" in ask(shop, "口径核对").answer
    ask(shop, "按品类统计销售额", model=model)
    assert "销售额 = SUM(price) WHERE order_status = 'delivered'" in model.prompt
    assert not load(shop[0].db_path)


def test_prepared_query_failure_never_rewrites_or_learns(shop, monkeypatch):
    from bi_agent.tools.sql_guard import SqlSchemaError

    def unavailable(*args, **kwargs):
        raise SqlSchemaError("字段已变动")

    class NoModel:
        def complete(self, prompt):
            pytest.fail("模板查询失败时不可自动改写")

    monkeypatch.setattr("bi_agent.agents.sql_agent.execute_readonly_sql", unavailable)
    result = ask(shop, "2017年1月销售额", NoModel())
    assert result.status == "error" and "字段已变动" in result.answer
    assert not result.analysis and not load(shop[0].db_path)
    events = read_trace(shop[1].trace_path, "shop")
    assert sum(event["step"] == "sql_execute" for event in events) == 1
