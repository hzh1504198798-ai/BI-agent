from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from streamlit.testing.v1 import AppTest

from bi_agent.data import load_olist_to_sqlite
from bi_agent.models import ModelError, ModelResponse
from bi_agent.workflow import run_agent


def test_replay_app_shows_conclusion_and_evidence(csv_dir, tmp_path, monkeypatch):
    db = tmp_path / "fixture.db"
    trace = tmp_path / "trace.jsonl"
    load_olist_to_sqlite(csv_dir, db)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("BI_DB_PATH", str(db))
    monkeypatch.setenv("BI_TRACE_PATH", str(trace))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10).run()
    assert not app.exception
    assert any(heading.value == "分析对话" for heading in app.subheader)
    assert [tab.label for tab in app.tabs] == ["结果与图表", "明细数据", "口径与 SQL"]
    app.button(key="run_demo").click().run()
    assert not app.exception
    assert any("200.00" in item.value for item in app.markdown)
    assert any(item.value == "200.00 BRL" for item in app.tabs[0].metric)
    assert any("SELECT" in item.value for item in app.code)
    events = trace.read_text(encoding="utf-8").splitlines()
    app.run()
    assert trace.read_text(encoding="utf-8").splitlines() == events

    app.radio(key="demo_example").set_value("只读请求验证").run()
    app.button(key="run_demo").click().run()
    assert not app.exception
    assert any("仅支持查询" in item.value for item in app.info)
    assert not app.code
    assert any(heading.value == "只读保护" for heading in app.subheader)

    app.radio(key="demo_example").set_value("月度订单趋势").run()
    app.button(key="run_demo").click().run()
    assert not app.exception
    assert any(heading.value == "有效订单量趋势" for heading in app.tabs[0].subheader)
    assert any(item.value.startswith("结果来源：功能演示") for item in app.caption)


def test_replay_app_comparison(csv_dir, tmp_path, monkeypatch):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("BI_DB_PATH", str(db))
    monkeypatch.setenv("BI_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10).run()
    app.radio(key="demo_example").set_value("销售额环比与归因").run()
    app.button(key="run_demo").click().run()
    assert not app.exception
    assert any(item.value == "-45.00%" for item in app.metric)
    assert any(heading.value == "商品销售额对比" for heading in app.tabs[0].subheader)
    assert any(heading.value == "订单量与客单价贡献" for heading in app.tabs[0].subheader)
    assert any(heading.value == "州贡献明细" for heading in app.tabs[1].subheader)


def test_upload_activate_query_and_switch_back_to_olist(csv_dir, tmp_path, monkeypatch):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("BI_DB_PATH", str(db))
    monkeypatch.setenv("BI_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10).run()
    app.button(key="run_demo").click().run()
    assert any(item.value == "200.00 BRL" for item in app.metric)
    payload = b"order_id,date,sales\nSO-1,2025-01-08,70.50\nSO-2,2025-02-14,125.00\n"
    app.file_uploader(key="order_csv_upload").set_value(("orders.csv", payload, "text/csv")).run()
    next(button for button in app.button if button.label == "导入并启用").click().run()

    assert not app.exception
    assert any("2025-01 至 2025-02" in item.value and "CNY" in item.value for item in app.caption)
    app.button(key="run_demo").click().run()
    assert any(item.value == "125.00 CNY" for item in app.metric)
    next(button for button in app.button if button.label == "切回内置数据集").click().run()
    assert not app.exception
    assert any("2017-01 至 2017-02" in item.value and "BRL" in item.value for item in app.caption)
    assert any(item.value == "200.00 BRL" for item in app.metric)


def test_general_workspace_uploads_multiple_files_and_retrieves_local_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("BI_DB_PATH", str(tmp_path / "unused.db"))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=12).run()
    app.radio(key="bi_workspace_mode").set_value("通用数据与知识库").run()
    app.file_uploader(key="knowledge_files").set_value([
        ("budget.csv", "部门,成本\n研发,100\n销售,50\n".encode(), "text/csv"),
        ("policy.md", "住宿报销需要发票及付款记录。".encode(), "text/markdown"),
    ]).run()
    app.button(key="build_knowledge").click().run()
    app.text_area(key="knowledge_question").set_value("住宿报销需要哪些材料？")
    app.button(key="ask_knowledge").click().run()

    assert not app.exception
    assert any("1 张表和 1 份" in item.value for item in app.caption)
    assert any("policy.md" in item.value and "付款记录" in item.value for item in app.text)


def test_general_workspace_imports_folder_and_zip_together(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("BI_DB_PATH", str(tmp_path / "unused.db"))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=12).run()
    app.radio(key="bi_workspace_mode").set_value("通用数据与知识库").run()

    folder = app.file_uploader(key="knowledge_folder")
    assert folder.accept_directory
    folder.set_value([
        ("资料/预算/成本.csv", "部门,成本\n研发,100\n".encode(), "text/csv"),
        ("资料/实际/成本.csv", "部门,成本\n研发,75\n".encode(), "text/csv"),
    ])
    archive_data = BytesIO()
    with ZipFile(archive_data, "w") as archive:
        archive.writestr("制度/报销.txt", "住宿报销需要发票及付款记录。")
    app.file_uploader(key="knowledge_files").set_value([
        ("手册.zip", archive_data.getvalue(), "application/zip"),
    ]).run()
    app.button(key="build_knowledge").click().run()
    app.text_area(key="knowledge_question").set_value("住宿报销需要哪些材料？")
    app.button(key="ask_knowledge").click().run()

    assert not app.exception and not app.error
    assert any("2 张表和 1 份" in item.value for item in app.caption)
    text = [item.value for item in app.text]
    assert any("资料/预算/成本.csv" in item for item in text)
    assert any("资料/实际/成本.csv" in item for item in text)
    assert any("手册.zip/制度/报销.txt" in item and "付款记录" in item for item in text)


def test_configured_workspace_shows_live_input_and_waits_for_submission(csv_dir, tmp_path, monkeypatch):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "local-test-placeholder")
    monkeypatch.setenv("BI_DB_PATH", str(db))
    monkeypatch.setenv("BI_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    prompts = []

    class StubDeepSeek:
        def __init__(self, config):
            pass

        def complete(self, prompt):
            prompts.append(prompt)
            return ModelResponse({"intent": "query", "metric": "sales", "start_month": "2017-02"})

    monkeypatch.setattr("bi_agent.models.DeepSeekModel", StubDeepSeek)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
    assert not app.exception
    assert app.radio(key="bi_test_mode").value == "自由提问"
    app.button(key="fill_example").click().run()
    assert app.text_area(key="bi_question").value
    assert not prompts

    app.text_area(key="bi_question").set_value("2017 年 2 月实际卖了多少商品金额？").run()
    app.button(key="run_question").click().run()
    assert not app.exception
    assert len(prompts) == 1
    assert "实际卖了多少商品金额" in prompts[0]
    assert any(item.value == "110.00 BRL" for item in app.metric)
    assert any(item.value.startswith("结果来源：DeepSeek 真实问答") for item in app.caption)


def test_provider_failure_explains_what_to_check(csv_dir, tmp_path):
    db = tmp_path / "fixture.db"
    trace = tmp_path / "trace.jsonl"
    load_olist_to_sqlite(csv_dir, db)

    class UnavailableModel:
        def complete(self, prompt):
            raise ModelError("DeepSeek 连接失败，请检查网络后重试。", code="model_connection")

    result = run_agent("2017 年 1 月的销售额", model=UnavailableModel(), db_path=db, trace_path=trace)
    assert result.status == "error"
    assert "检查网络" in result.message
    assert "model_connection" in trace.read_text(encoding="utf-8")


def test_mixed_question_displays_both_sql_results_and_playbook_sources(csv_dir, tmp_path, monkeypatch):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "local-test-placeholder")
    monkeypatch.setenv("BI_DB_PATH", str(db))
    monkeypatch.setenv("BI_TRACE_PATH", str(tmp_path / "trace.jsonl"))

    class StubDeepSeek:
        def __init__(self, config):
            pass

        def complete(self, prompt):
            if prompt.startswith("Rank the supplied ecommerce"):
                return ModelResponse({"source_ids": ["stock-recovery"]})
            return ModelResponse({"intent": "compare", "metric": "sales", "start_month": "2017-02"})

    monkeypatch.setattr("bi_agent.models.DeepSeekModel", StubDeepSeek)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10).run()
    app.text_area(key="bi_question").set_value("先看2017年2月销售额比1月跌了多少，再给出改善办法。").run()
    app.button(key="run_question").click().run()

    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["结果与图表", "明细数据", "口径与 SQL", "执行建议", "知识依据"]
    assert any(metric.value == "-45.00%" for metric in app.tabs[0].metric)
    assert app.tabs[2].code
    assert any(header.value == "优先补齐畅销商品库存" for header in app.tabs[3].subheader)
    assert any("电商销售运营手册" in note.value for note in app.tabs[4].caption)


def test_order_comparison_survives_review_question_and_date_followup(csv_dir, tmp_path, monkeypatch):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "local-test-placeholder")
    monkeypatch.setenv("BI_DB_PATH", str(db))
    monkeypatch.setenv("BI_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    question = "从不同角度来评价1月与2月的有效订单量与点评原因"
    prompts = []

    class StubDeepSeek:
        def __init__(self, config):
            pass

        def complete(self, prompt):
            prompts.append(prompt)
            return ModelResponse({"intent": "clarify"})

    monkeypatch.setattr("bi_agent.models.DeepSeekModel", StubDeepSeek)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()

    def submit(text):
        app.text_area(key="bi_question").set_value(text).run()
        app.button(key="run_question").click().run()
        assert not app.exception

    submit(question)
    assert any("年份" in item.value for item in app.tabs[0].info)
    assert any("未导入订单评价数据" in item.value for item in app.tabs[0].info)
    assert app.checkbox[0].value

    submit("就是这两个月")
    submit("是2017年")
    assert question in prompts[-1]
    assert any("-50.00%" in item.value for item in app.markdown)
    assert any("未导入订单评价数据" in item.value for item in app.tabs[0].info)
    assert any("SELECT" in item.value for item in app.code)


def test_period_totals_and_factors_use_separate_charts(csv_dir, tmp_path):
    from bi_agent.dashboard_charts import comparison_chart, factor_contribution_chart
    from bi_agent.models import FakeModel
    from bi_agent.workflow import run_agent

    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    response = run_agent(
        "2017-02 销售额环比",
        model=FakeModel([{"intent": "compare", "metric": "sales", "start_month": "2017-02"}]),
        db_path=db,
    )
    spec = comparison_chart(response.analysis, "BRL").to_dict()
    assert [(row["label"], row["amount"]) for row in spec["data"]["values"]] == [
        ("2017-01", 200), ("2017-02", 110),
    ]
    factors = factor_contribution_chart(response.analysis["factors"]).to_dict()
    encoded = [row for dataset in factors.get("datasets", {}).values() for row in dataset]
    for layer in factors["layer"]:
        encoded.extend(layer.get("data", {}).get("values", []))
    assert {(row["label"], row["amount"]) for row in encoded if "amount" in row} == {
        ("订单量贡献", -100), ("客单价贡献", 10),
    }


def test_contribution_marks_share_explicit_zero_baseline():
    from bi_agent.dashboard_charts import contribution_chart

    spec = contribution_chart([
        {"label": "SP", "delta_cents": -100_000},
        {"label": "RJ", "delta_cents": 50_000},
    ]).to_dict()
    bars = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "bar")
    baseline = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "rule")
    assert bars["encoding"]["x2"]["datum"] == baseline["encoding"]["x"]["datum"] == 0
