from pathlib import Path

from streamlit.testing.v1 import AppTest

from bi_agent.data import load_olist_to_sqlite


def test_replay_app_shows_conclusion_and_evidence(csv_dir, tmp_path, monkeypatch):
    db = tmp_path / "fixture.db"
    trace = tmp_path / "trace.jsonl"
    load_olist_to_sqlite(csv_dir, db)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("BI_DB_PATH", str(db))
    monkeypatch.setenv("BI_TRACE_PATH", str(trace))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
    assert not app.exception
    assert any(heading.value == "分析对话" for heading in app.subheader)
    assert [tab.label for tab in app.tabs] == ["归因图表", "明细数据", "口径与 SQL"]
    app.button(key="run_demo").click().run()
    assert not app.exception
    assert any("200.00" in item.value for item in app.markdown)
    assert any("SELECT" in item.value for item in app.code)
    events = trace.read_text(encoding="utf-8").splitlines()
    app.run()
    assert trace.read_text(encoding="utf-8").splitlines() == events

    app.selectbox(key="demo_example").set_value("只读请求验证").run()
    app.button(key="run_demo").click().run()
    assert not app.exception
    assert any("仅支持查询" in item.value for item in app.info)
    assert not app.code


def test_replay_app_comparison(csv_dir, tmp_path, monkeypatch):
    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("BI_DB_PATH", str(db))
    monkeypatch.setenv("BI_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
    app.selectbox(key="demo_example").set_value("销售额环比与归因").run()
    app.button(key="run_demo").click().run()
    assert not app.exception
    assert any(item.value == "-45.00%" for item in app.metric)
    assert any(heading.value == "量价拆解" for heading in app.tabs[0].subheader)
    assert any("客单价贡献" in item.value for item in app.tabs[0].markdown)
    assert any(heading.value == "州贡献明细" for heading in app.tabs[1].subheader)


def test_waterfall_links_prior_sales_to_current_sales(csv_dir, tmp_path):
    from bi_agent.dashboard_charts import sales_waterfall_values
    from bi_agent.models import FakeModel
    from bi_agent.workflow import run_agent

    db = tmp_path / "fixture.db"
    load_olist_to_sqlite(csv_dir, db)
    response = run_agent(
        "2017-02 销售额环比",
        model=FakeModel([{"intent": "compare", "metric": "sales", "start_month": "2017-02"}]),
        db_path=db,
    )
    rows = sales_waterfall_values(response.analysis)
    assert [(row["start"], row["end"]) for row in rows] == [
        (0, 200), (200, 100), (100, 110), (0, 110),
    ]
    assert rows[1]["amount"] == -100
    assert rows[2]["amount"] == 10
