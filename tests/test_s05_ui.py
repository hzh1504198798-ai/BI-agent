"""S5 acceptance: the universal workbench page and the trace summary panel."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from bi_agent.models import ModelResponse
from bi_agent.telemetry import export_trace_summary, record_event, read_trace

ROOT = Path(__file__).resolve().parents[1]
ORDERS = (
    "order_id,order_date,category,region,channel,quantity,amount\n"
    "O1,2024-01-05,数码,华东,APP,2,1200.00\n"
    "O2,2024-02-11,家居,华南,小程序,1,300.00\n"
    "O3,2024-02-20,数码,华北,PC,3,900.00\n"
).encode("utf-8")
POLICY = "普通商品支持 7 天无理由退货。\n".encode("utf-8")


class RoutedStub:
    """Stands in for DeepSeek and answers each specialist by role."""

    def __init__(self, config):
        pass

    def complete(self, prompt: str) -> ModelResponse:
        if prompt.startswith("You are the supervisor"):
            return ModelResponse({"intent": "query"})
        if prompt.startswith("You are the read-only SQL analyst"):
            return ModelResponse(
                {
                    "sql": "SELECT category AS label, ROUND(SUM(amount), 2) AS total "
                    "FROM t1_orders GROUP BY category ORDER BY total DESC"
                }
            )
        raise AssertionError(f"unexpected prompt: {prompt[:50]}")


def _prepare(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-placeholder")
    monkeypatch.setenv("BI_WORKSPACE_DIR", str(tmp_path / "workspaces"))
    monkeypatch.setenv("BI_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    monkeypatch.setenv("BI_DB_PATH", str(tmp_path / "unused.db"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    monkeypatch.setattr("bi_agent.models.DeepSeekModel", RoutedStub)
    # universal_ui binds the class at import time, so patch its reference too.
    monkeypatch.setattr("bi_agent.universal_ui.DeepSeekModel", RoutedStub)


def test_upload_build_ask_and_read_evidence(monkeypatch, tmp_path):
    _prepare(monkeypatch, tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.radio(key="bi_workspace_mode").set_value("通用多智能体").run()
    assert not app.exception

    app.file_uploader(key="universal_files").set_value(
        [("orders.csv", ORDERS, "text/csv"), ("policy.md", POLICY, "text/markdown")]
    ).run()
    app.button(key="build_universal").click().run()
    assert not app.exception

    captions = " ".join(item.value for item in app.caption)
    assert "1 张表" in captions or "1 张表" in captions
    assert app.selectbox(key="universal_active").value

    app.text_area(key="universal_question").set_value("各品类的销售额分别是多少？")
    app.button(key="ask_universal").click()
    app.run()
    assert not app.exception

    labels = [tab.label for tab in app.tabs]
    assert labels == ["图表", "明细数据", "依据"]
    assert any("SELECT" in item.value for item in app.code)
    assert any("只读校验" in item.value for item in app.html)
    assert any("数码" in item.value for item in app.markdown)
    assert any("意图识别" in str(frame.value) for frame in app.dataframe)


def test_document_question_returns_citations_without_sql(monkeypatch, tmp_path):
    _prepare(monkeypatch, tmp_path)

    class DocStub(RoutedStub):
        def complete(self, prompt: str) -> ModelResponse:
            if prompt.startswith("You are the supervisor"):
                return ModelResponse({"intent": "documents"})
            if prompt.startswith("Answer the question in Chinese"):
                return ModelResponse({"answer": "普通商品支持 7 天无理由退货。", "citations": ["D1"]})
            raise AssertionError(prompt[:50])

    monkeypatch.setattr("bi_agent.models.DeepSeekModel", DocStub)
    monkeypatch.setattr("bi_agent.universal_ui.DeepSeekModel", DocStub)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.radio(key="bi_workspace_mode").set_value("通用多智能体").run()
    app.file_uploader(key="universal_files").set_value(
        [("orders.csv", ORDERS, "text/csv"), ("policy.md", POLICY, "text/markdown")]
    ).run()
    app.button(key="build_universal").click().run()
    app.text_area(key="universal_question").set_value("可以几天无理由退货？")
    app.button(key="ask_universal").click()
    app.run()

    assert not app.exception
    assert any("7 天" in item.value for item in app.markdown)
    assert not app.code  # no SQL was executed


def test_workspace_can_be_deleted(monkeypatch, tmp_path):
    _prepare(monkeypatch, tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.radio(key="bi_workspace_mode").set_value("通用多智能体").run()
    app.file_uploader(key="universal_files").set_value([("orders.csv", ORDERS, "text/csv")]).run()
    app.button(key="build_universal").click().run()
    assert (tmp_path / "workspaces").iterdir()

    app.button(key="delete_workspace").click().run()
    assert not app.exception
    assert any("还没有工作区" in item.value for item in app.info)


def test_one_uploader_accepts_several_files_at_once(monkeypatch, tmp_path):
    """Selecting multiple files in one go must build one table per file."""
    _prepare(monkeypatch, tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.radio(key="bi_workspace_mode").set_value("通用多智能体").run()

    app.file_uploader(key="universal_files").set_value(
        [
            ("orders.csv", ORDERS, "text/csv"),
            ("customers.csv", "customer_id,region\nC1,华东\nC2,华南\n".encode(), "text/csv"),
        ]
    ).run()
    app.button(key="build_universal").click().run()

    assert not app.exception
    captions = " ".join(item.value for item in app.caption)
    assert "2 张表" in captions
    assert "customers.csv" in captions


def test_folder_upload_builds_a_workspace(monkeypatch, tmp_path):
    """Selecting a directory keeps relative paths and ingests every supported file."""
    _prepare(monkeypatch, tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.radio(key="bi_workspace_mode").set_value("通用多智能体").run()
    app.radio(key="universal_upload_mode").set_value("选择整个文件夹").run()

    folder = app.file_uploader(key="universal_folder")
    assert folder.accept_directory
    folder.set_value(
        [
            ("资料/预算/成本.csv", "部门,成本\n研发,100\n".encode(), "text/csv"),
            ("资料/实际/成本.csv", "部门,成本\n研发,75\n".encode(), "text/csv"),
            ("制度/报销.md", "住宿报销需要发票及付款记录。".encode(), "text/markdown"),
        ]
    ).run()
    app.button(key="build_universal").click().run()

    assert not app.exception
    captions = " ".join(item.value for item in app.caption)
    assert "2 张表" in captions
    assert "资料/预算/成本.csv" in captions
    assert "制度/报销.md" in captions


def test_workspace_uses_the_typed_name_and_can_be_renamed(monkeypatch, tmp_path):
    _prepare(monkeypatch, tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.radio(key="bi_workspace_mode").set_value("通用多智能体").run()
    app.file_uploader(key="universal_files").set_value([("orders.csv", ORDERS, "text/csv")]).run()
    app.text_input(key="universal_new_name").set_value("华东销售数据").run()
    app.button(key="build_universal").click().run()

    assert not app.exception
    captions = " ".join(item.value for item in app.caption)
    assert "华东销售数据" in captions
    # The internal id stays path-safe, so it is shown separately.
    workspace_id = app.selectbox(key="universal_active").value
    assert workspace_id != "华东销售数据"

    app.text_input(key=f"rename_{workspace_id}").set_value("2024 年销售").run()
    app.button(key="save_workspace_name").click().run()
    assert not app.exception
    captions = " ".join(item.value for item in app.caption)
    assert "2024 年销售" in captions


def test_first_visit_explains_how_to_start(monkeypatch, tmp_path):
    _prepare(monkeypatch, tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.radio(key="bi_workspace_mode").set_value("通用多智能体").run()
    assert not app.exception
    assert any("还没有工作区" in item.value for item in app.info)


def test_trace_summary_aggregates_steps_and_tokens(tmp_path):
    path = tmp_path / "trace.jsonl"
    record_event(path, "t1", "supervisor_classify", intent="query", elapsed_ms=12, input_tokens=300)
    record_event(path, "t1", "sql_execute", status="ok", rows=3, elapsed_ms=40)
    record_event(path, "t1", "supervisor_request", status="ok", elapsed_ms=55, output_tokens=120)
    record_event(path, "other", "sql_execute", status="ok", elapsed_ms=999)

    assert len(read_trace(path, "t1")) == 3
    summary = export_trace_summary(path, "t1")
    assert summary["events"] == 3
    assert summary["elapsed_ms"] == 107
    assert summary["input_tokens"] == 300
    assert summary["output_tokens"] == 120
    assert [step["label"] for step in summary["steps"]] == ["意图识别", "执行查询", "汇总回答"]


def test_trace_summary_survives_a_missing_file(tmp_path):
    summary = export_trace_summary(tmp_path / "missing.jsonl", "nope")
    assert summary["events"] == 0
    assert summary["steps"] == []
