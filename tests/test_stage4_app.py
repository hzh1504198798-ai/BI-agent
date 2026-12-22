from pathlib import Path

from streamlit.testing.v1 import AppTest

from bi_agent.models import ModelError
from bi_agent.tools.mcp_client import MCPTool
from bi_agent.agents.supervisor import run_assistant


def test_provider_failure_explains_what_to_check(shop):
    workspace, config = shop

    class UnavailableModel:
        def complete(self, prompt):
            raise ModelError("DeepSeek 连接失败，请检查网络后重试。", code="model_connection")

    result = run_assistant("各州的销售额分别是多少", model=UnavailableModel(), workspace=workspace,
                           workspace_dir=config.workspace_dir, trace_path=config.trace_path, trace_id="outage")
    assert result.status == "error"
    assert "检查网络" in result.answer
    assert "model_connection" in config.trace_path.read_text(encoding="utf-8")


def open_app(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("BI_WORKSPACE_DIR", str(tmp_path / "workspaces"))
    monkeypatch.setenv("BI_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=40).run()
    assert not app.exception
    assert all(item.key != "bi_workspace_mode" for item in app.radio)
    return app


def submit(app, question):
    app.text_area(key="universal_question").set_value(question)
    app.button(key="ask_universal").click().run()
    assert not app.exception


def test_olist_offline_evidence_comparison_and_disable(csv_dir, tmp_path, monkeypatch):
    app = open_app(monkeypatch, tmp_path)
    files = [(p.name, p.read_bytes(), "text/csv") for p in sorted(csv_dir.glob("*.csv"))]
    app.file_uploader(key="universal_files").set_value(files).run()
    app.button(key="build_universal").click().run()
    assert not app.exception and not app.code
    workspace = app.selectbox(key="universal_active").value
    submit(app, "2017年2月销售额环比")
    assert [tab.label for tab in app.tabs] == ["图表", "明细数据", "依据"]
    assert any("-45.00%" in item.value and "客单价" in item.value for item in app.markdown)
    assert any("SELECT" in item.value for item in app.code)
    assert any("2017-01-01" in item.value and "2017-03-01" in item.value for item in app.caption)
    assert any("电商分析技能" in str(frame.value) for frame in app.dataframe)
    trace = tmp_path / "trace.jsonl"
    events = trace.read_bytes()
    app.run()
    assert trace.read_bytes() == events
    submit(app, "删除订单")
    assert not app.code and any("只读" in item.value for item in app.warning)
    app.button(key="nav_metrics").click().run()
    app.button(key=f"ecommerce_{workspace}_apply").click().run()
    app.button(key="nav_home").click().run()
    submit(app, "2017年1月销售额是多少")
    assert not app.code and any("DEEPSEEK_API_KEY" in item.value for item in app.info)


def test_upload_confirm_and_reopen_order_mapping(tmp_path, monkeypatch):
    app = open_app(monkeypatch, tmp_path)
    payload = b"order_id,date,sales\nSO-1,2025-01-08,70.50\nSO-2,2025-02-14,125.00\n"
    app.file_uploader(key="universal_files").set_value([("orders.csv", payload, "text/csv")]).run()
    app.button(key="build_universal").click().run()
    workspace = app.selectbox(key="universal_active").value
    app.button(key="nav_metrics").click().run()
    app.button(key=f"ecommerce_{workspace}_apply").click().run()
    assert not app.exception and not app.warning
    app = open_app(monkeypatch, tmp_path)
    submit(app, "2025年2月销售额是多少")
    assert any("125" in item.value and "CNY" in item.value for item in app.markdown)
    assert any("sales" in item.value for item in app.code)
    app.button(key="nav_metrics").click().run()
    app.button(key=f"ecommerce_{workspace}_disable").click().run()
    assert not app.exception and not app.code


def _import_orders(app, name):
    payload = b"order_id,date,sales\nSO-1,2025-01-08,70.50\nSO-2,2025-02-14,125.00\n"
    app.file_uploader(key="universal_files").set_value([(name, payload, "text/csv")]).run()
    app.button(key="build_universal").click().run()
    assert not app.exception
    return app.selectbox(key="universal_active").value


def test_examples_reset_followup_and_history_do_not_repeat_queries(tmp_path, monkeypatch):
    app = open_app(monkeypatch, tmp_path)
    workspace = _import_orders(app, "orders.csv")
    app.button(key="nav_metrics").click().run()
    app.button(key=f"ecommerce_{workspace}_apply").click().run()
    app.button(key="nav_home").click().run()
    app.button(key="mode_examples").click().run()
    sample = app.button(key="example_0").label
    app.button(key="example_0").click().run()
    assert app.text_area(key="universal_question").value == sample
    app.button(key="reset_question").click().run()
    assert app.text_area(key="universal_question").value == ""
    submit(app, sample)
    assert app.session_state["universal_answer"].analysis.kind == "trend"
    submit(app, "2025年2月销售额是多少")
    assert app.text_area(key="universal_question").value == ""
    first = app.session_state["universal_answer"].trace_id
    submit(app, "2025年1月销售额是多少")
    assert any("70.50" in item.value for item in app.markdown)
    log = tmp_path / "trace.jsonl"
    snapshot = log.read_bytes()
    app.button(key="back_home").click().run()
    app.button(key="recent_1").click().run()
    assert app.session_state["universal_answer"].trace_id == first
    assert any("125" in item.value for item in app.markdown)
    app.button(key="result_history").click().run()
    app.button(key="history_0").click().run()
    assert app.session_state["universal_answer"].trace_id != first
    assert log.read_bytes() == snapshot
    app.button(key="result_history").click().run()
    app.button(key="clear_history").click().run()
    assert app.session_state["universal_history"][workspace] == []
    assert "universal_answer" not in app.session_state
    assert any("试试这些问题" in item.value for item in app.html)


def test_workspace_switch_separates_results_and_history(tmp_path, monkeypatch):
    app = open_app(monkeypatch, tmp_path)
    first = _import_orders(app, "orders.csv")
    submit(app, "数据质量怎么样？")
    question_id = app.session_state["universal_answer"].trace_id
    app.button(key="back_home").click().run()
    app.button(key="mode_upload").click().run()
    second = _import_orders(app, "sales.csv")
    assert first != second
    assert "universal_answer" not in app.session_state
    assert any("试试这些问题" in item.value for item in app.html)
    submit(app, "口径核对")
    app.selectbox(key="universal_active").select(first).run()
    assert not app.exception and not app.tabs
    assert "universal_answer" not in app.session_state
    assert app.button(key="recent_0").label == "数据质量怎么样？"
    app.button(key="recent_0").click().run()
    assert app.session_state["universal_answer"].trace_id == question_id


def test_workspace_navigation_and_settings(tmp_path, monkeypatch):
    calls = []

    def tools(**kwargs):
        calls.append(kwargs)
        return [MCPTool("local", "fx_rate", "汇率换算", True, {"type": "object"})] if kwargs else []

    monkeypatch.setattr("bi_agent.universal_ui.available_tools", tools)
    app = open_app(monkeypatch, tmp_path)
    assert app.button(key="nav_health").disabled
    workspace = _import_orders(app, "orders.csv")
    app.toggle(key="compact_home").set_value(True).run()
    assert not any('class="welcome"' in item.value for item in app.html)
    app.button(key="nav_health").click().run()
    assert any("字段画像" in item.value for item in app.html)
    assert any("sales" in str(item.value) for item in app.dataframe)
    app.button(key="nav_metrics").click().run()
    app.text_input(key=f"metric_term_{workspace}").set_value("总收入")
    app.text_input(key=f"metric_expr_{workspace}").set_value("SUM(sales)")
    app.button(key="save_metric").click().run()
    assert any("总收入" in item.value for item in app.caption)
    app.button(key="nav_tools").click().run()
    app.button(key="refresh_tools").click().run()
    assert calls[-2:] == [{}, {"ttl": 0}]
    app.button(key="try_fx").click().run()
    assert "100 美元" in app.text_area(key="universal_question").value
    app.button(key="nav_manage").click().run()
    app.button(key="rebuild_index").click().run()
    assert not app.exception and not app.error
    assert app.selectbox(key="universal_active").value == workspace
