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
    app.button(key="run_demo").click().run()
    assert not app.exception
    assert any("200.00" in item.value for item in app.markdown)
    assert any("SELECT" in item.value for item in app.code)
    events = trace.read_text(encoding="utf-8").splitlines()
    app.run()
    assert trace.read_text(encoding="utf-8").splitlines() == events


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
    assert any("-45.00%" in item.value for item in app.markdown)
