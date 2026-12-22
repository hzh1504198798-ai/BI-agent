"""End-to-end & boundary audit verification script (isolated in scratch/temp dirs)."""

import io
import json
import sqlite3
import sys
import zipfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(r"f:\Desktop\人工智能应用开发")
sys.path.insert(0, str(ROOT))

from bi_agent.agents.supervisor import build_classify_prompt, heuristic_plan, run_assistant
from bi_agent.config import Config, load_config
from bi_agent.ingestion.doc_loader import DocPassage, read_documents, store_documents
from bi_agent.ingestion.sources import MAX_FILE, Source, expand_sources, normalise_sources
from bi_agent.memory import MetricMemory, load as load_metrics, save as save_metric
from bi_agent.models import FakeModel, ModelError, ModelResponse
from bi_agent.rag.embedding import prepare_embedder
from bi_agent.rag.vector_store import release_clients
from bi_agent.skills import audit_workspace
from bi_agent.telemetry import export_trace_summary
import bi_agent.tools.mcp_client as mcp_client
from bi_agent.tools.sql_guard import SqlRejected, SqlSchemaError, execute_readonly_sql
from bi_agent.workspaces import (
    create_workspace,
    delete_workspace,
    list_workspaces,
    rebuild_index,
    rename_workspace,
)

# Prevent sandbox asyncio hang during unmocked available_tools() calls; MCP subprocess tested separately.
mcp_client._CACHE["tools"] = (10**18, [])

report: dict = {}


def check_startup_and_existing():
    cfg = load_config(ROOT / ".env")
    default_cfg = Config(
        db_path=Path("data/olist.db"),
        trace_path=Path("artifacts/traces.jsonl"),
        base_url="https://api.deepseek.com",
        model="deepseek-flash",
        api_key="",
    )
    spaces = list_workspaces(ROOT / cfg.workspace_dir)
    report["startup"] = {
        "env_model": cfg.model,
        "env_embedding_model": cfg.embedding_model,
        "code_default_embedding_model": default_cfg.embedding_model,
        "api_key_configured": bool(cfg.api_key),
        "dashscope_key_configured": bool(cfg.dashscope_api_key),
        "olist_db_exists": (ROOT / cfg.db_path).is_file(),
        "existing_workspaces": [
            {
                "id": s.workspace_id,
                "name": s.name,
                "tables": s.table_count,
                "rows": s.row_total,
                "docs": s.doc_count,
                "index_status": s.index_status,
            }
            for s in spaces
        ],
    }


def check_evals():
    from evals.check_olist import check_workspace
    from evals.cross_eval import build_workspaces, compare, load_cases, run_suite
    from evals.run_eval import evaluate

    cfg = load_config(ROOT / ".env")
    spaces = {w.workspace_id: w for w in list_workspaces(ROOT / cfg.workspace_dir)}
    olist_ws = spaces.get("olist-customers--fdf7d5e9")
    olist_24 = None
    if olist_ws and (ROOT / cfg.db_path).is_file():
        olist_24 = check_workspace(olist_ws, ROOT / cfg.db_path)

    acc_cases = json.loads((ROOT / "evals" / "acceptance.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        acc_res = evaluate(acc_cases, ROOT / cfg.db_path, "replay", trace_path=Path(tmp) / "acc.jsonl")

        cross_cfg = replace(
            cfg,
            workspace_dir=Path(tmp) / "cross_ws",
            trace_path=Path(tmp) / "cross.jsonl",
            embedding_backend="local",
        )
        embedder, status = prepare_embedder(cross_cfg)
        cross_cases = load_cases(ROOT / "evals" / "cross" / "cases.json")
        built = build_workspaces(cross_cfg, {"hr", "shop"})
        multi = run_suite(
            cross_cases, backend="replay", arm="multi", config=cross_cfg,
            workspaces=built, embedder=embedder, embedder_status=status, model=None,
        )
        base = run_suite(
            cross_cases, backend="replay", arm="baseline", config=cross_cfg,
            workspaces=built, embedder=embedder, embedder_status=status, model=None,
        )
        ab = compare({"multi": multi, "baseline": base}, cross_cases)
        release_clients()

    report["evals"] = {
        "olist_workspace_24_check": olist_24,
        "olist_acceptance_replay": f"{acc_res['passed']}/{acc_res['total']}",
        "cross_multi_replay": f"{multi['passed']}/{multi['total']}",
        "cross_baseline_replay": f"{base['passed']}/{base['total']}",
        "cross_ab": ab,
    }


def check_multi_agent_e2e():
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        cfg = Config(
            db_path=tmp_path / "unused.db",
            trace_path=tmp_path / "traces.jsonl",
            base_url="https://example.invalid",
            model="fake",
            api_key="",
            workspace_dir=tmp_path / "workspaces",
            embedding_backend="local",
        )
        shop_dir = ROOT / "data" / "samples" / "shop"
        files = [(p.name, p.read_bytes()) for p in sorted(shop_dir.iterdir()) if p.suffix in {".csv", ".md"}]
        build = create_workspace(files, cfg, display_name="审计电商工作区")
        ws = build.workspace
        tables = {Path(t.source).stem: t.table_name for t in build.tables}
        t_orders = tables["orders"]
        t_products = tables["products"]

        # 1. Health audit
        health = audit_workspace(ws.db_path)

        # 2. Cross-table JOIN margin query
        m1 = FakeModel([
            {"intent": "query"},
            {"sql": f"SELECT p.category AS label, ROUND(SUM(o.amount - o.quantity * p.unit_cost), 2) AS margin "
                    f"FROM {t_orders} o JOIN {t_products} p ON o.category = p.category "
                    f"GROUP BY p.category ORDER BY margin DESC"},
        ])
        r_join = run_assistant("各品类的毛利合计分别是多少？", workspace=ws, model=m1,
                               workspace_dir=cfg.workspace_dir, trace_path=cfg.trace_path, trace_id="t_join")

        # 3. Agent Loop retry + metric learning + line chart
        m2 = FakeModel([
            {"intent": "analysis"},
            {"sql": f"SELECT substr(order_date,1,7) AS month, SUM(revenue) AS sales FROM {t_orders} GROUP BY 1"},
            {"sql": f"SELECT substr(order_date,1,7) AS month, ROUND(SUM(amount),2) AS sales FROM {t_orders} GROUP BY 1 ORDER BY 1"},
        ])
        r_loop = run_assistant("按月统计销售额，画出趋势图", workspace=ws, model=m2,
                               workspace_dir=cfg.workspace_dir, trace_path=cfg.trace_path, trace_id="t_loop")
        trace_loop = export_trace_summary(cfg.trace_path, "t_loop")
        learned_mem = load_metrics(ws.db_path)

        # 4. Multi-round attribution delegation
        m3 = FakeModel([
            {"intent": "analysis"},
            {"sql": f"SELECT substr(order_date,1,7) AS month, ROUND(SUM(amount),2) AS sales FROM {t_orders} GROUP BY 1 ORDER BY 1"},
            {"sql": f"SELECT category, substr(order_date,1,7) AS month, ROUND(SUM(amount),2) AS sales FROM {t_orders} GROUP BY 1,2 ORDER BY 2,1"},
        ])
        r_attr = run_assistant("哪些品类对销售额变化贡献最大？", workspace=ws, model=m3,
                               workspace_dir=cfg.workspace_dir, trace_path=cfg.trace_path, trace_id="t_attr")

        # 5. Document QA (offline & model)
        r_doc = run_assistant("退款审核通过后多久到账？", workspace=ws, model=None,
                              workspace_dir=cfg.workspace_dir, trace_path=cfg.trace_path, trace_id="t_doc")

        # 6. Grounding check on missing domain
        r_ground = run_assistant("退款率是多少？", workspace=ws, model=FakeModel([{"intent": "query"}]),
                                 workspace_dir=cfg.workspace_dir, trace_path=cfg.trace_path, trace_id="t_ground")

        # 7. Metric check skill
        r_metric = run_assistant("当前工作区的指标口径是什么？", workspace=ws, model=None,
                                 workspace_dir=cfg.workspace_dir, trace_path=cfg.trace_path, trace_id="t_metric")

        # 8. Workspace lifecycle (rename, rebuild_index, delete)
        renamed_ok = rename_workspace(cfg.workspace_dir, ws.workspace_id, "改名后的工作区")
        rebuilt = rebuild_index(cfg, ws.workspace_id)
        deleted_ok = delete_workspace(cfg.workspace_dir, ws.workspace_id)

        report["multi_agent_e2e"] = {
            "tables": tables,
            "doc_count": ws.doc_count,
            "index_status": ws.index_status,
            "health_headline": health.headline(),
            "join_status": r_join.status,
            "join_chart": r_join.analysis.chart_spec["data"][0]["type"] if r_join.analysis and r_join.analysis.chart_spec else None,
            "join_total_in_answer": "47,690.50" in r_join.answer,
            "loop_status": r_loop.status,
            "loop_steps": [s["step"] for s in trace_loop["steps"]],
            "loop_total_in_answer": "100,990.50" in r_loop.answer,
            "learned_sales_expr": learned_mem["销售额"].expression if "销售额" in learned_mem else None,
            "attr_status": r_attr.status,
            "attr_kind": r_attr.analysis.kind if r_attr.analysis else None,
            "attr_has_trend_rows": r_attr.trend_rows is not None,
            "doc_status": r_doc.status,
            "doc_has_3_days": "3 个工作日" in r_doc.answer,
            "doc_citations": r_doc.citations,
            "ground_status": r_ground.status,
            "ground_mentions_refund": "「退款」" in r_ground.answer,
            "metric_skill_mentions_auto": "SUM(amount)" in r_metric.answer,
            "response_steps_field_always_empty": r_loop.steps == (),
            "lifecycle": {"renamed": renamed_ok, "rebuilt_status": rebuilt["status"], "deleted": deleted_ok},
        }


def check_bugs_and_boundaries():
    bugs = {}
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        cfg = Config(
            db_path=tmp_path / "unused.db",
            trace_path=tmp_path / "traces.jsonl",
            base_url="https://example.invalid",
            model="fake",
            api_key="",
            workspace_dir=tmp_path / "workspaces",
            embedding_backend="local",
        )

        # Bug 1: SQLite LIKE & Window functions blocked by authorizer
        csv_bytes = "order_id,category,amount\nO1,数码产品,100\nO2,家居用品,200\n".encode("utf-8")
        b1 = create_workspace([("orders.csv", csv_bytes)], cfg, index=False)
        t1 = b1.tables[0].table_name
        try:
            execute_readonly_sql(b1.workspace.db_path, f"SELECT COUNT(*) FROM {t1} WHERE category LIKE '%数码%'")
            bugs["like_query"] = "allowed"
        except Exception as exc:
            bugs["like_query"] = f"{type(exc).__name__}: {exc}"

        try:
            execute_readonly_sql(b1.workspace.db_path, f"SELECT category, ROW_NUMBER() OVER (ORDER BY amount DESC) FROM {t1}")
            bugs["window_function_row_number"] = "allowed"
        except Exception as exc:
            bugs["window_function_row_number"] = f"{type(exc).__name__}: {exc}"

        # Bug 2: Mixed-case SQLite table name breaks column_catalog
        mixed_db = tmp_path / "mixed.db"
        with closing(sqlite3.connect(mixed_db)) as db:
            db.execute("CREATE TABLE Orders (order_id TEXT, amount REAL)")
            db.execute("INSERT INTO Orders VALUES ('1', 99.5)")
            db.commit()
        try:
            execute_readonly_sql(mixed_db, "SELECT SUM(amount) FROM Orders")
            bugs["mixed_case_table"] = "allowed"
        except Exception as exc:
            bugs["mixed_case_table"] = f"{type(exc).__name__}: {exc}"

        # Bug 3: Open statistics 500-row silent truncation
        rows_1000 = ["id,val"] + [f"id_{i},{10 if i < 500 else 1000}" for i in range(1000)]
        b3 = create_workspace([("big.csv", "\n".join(rows_1000).encode("utf-8"))], cfg, index=False)
        t_big = b3.tables[0].table_name
        m_open = FakeModel([
            {"intent": "analysis"},
            {"sql": f"SELECT val FROM {t_big}"},
            {"code": "result = float(df['val'].median())", "rationale": "中位数"},
        ])
        r_open = run_assistant("val 的中位数是多少？", workspace=b3.workspace, model=m_open,
                               workspace_dir=cfg.workspace_dir)
        bugs["open_stats_500_truncation"] = {
            "true_median": 505.0,
            "reported_answer": r_open.answer,
            "rows_truncated_flag": r_open.rows.truncated if r_open.rows else None,
            "notes": r_open.notes,
        }

        # Bug 4: "去重" regex drift between supervisor.py and analyst_agent.py
        class DedupModel:
            def __init__(self):
                self.roles = []
                self.sql_prompt = ""
            def complete(self, prompt):
                if prompt.startswith("You are the supervisor"):
                    self.roles.append("supervisor")
                    return ModelResponse({"intent": "query"})
                if prompt.startswith("You are the read-only SQL analyst"):
                    self.roles.append("sql")
                    self.sql_prompt = prompt
                    return ModelResponse({"sql": f"SELECT category, COUNT(DISTINCT order_id) AS cnt FROM {t1} GROUP BY 1"})
                if prompt.startswith("Write Python"):
                    self.roles.append("sandbox")
                    return ModelResponse({"code": "result = df", "rationale": "已聚合"})
                raise AssertionError(prompt[:40])

        dm = DedupModel()
        r_dedup = run_assistant("各品类去重订单数是多少？", workspace=b1.workspace, model=dm,
                                workspace_dir=cfg.workspace_dir)
        bugs["dedup_regex_drift"] = {
            "roles_called": dm.roles,
            "sql_asked_for_aggregation": "Prefer aggregation" in dm.sql_prompt,
            "analyst_route": r_dedup.analysis.route if r_dedup.analysis else None,
            "chart_generated": bool(r_dedup.analysis and r_dedup.analysis.chart_spec),
        }

        # Bug 5: health.py hardcoded order_id on Chinese "订单号" column
        cn_csv = "订单号,客户,销售额\nA01,张三,100\nA02,李四,200\n".encode("utf-8")
        b_cn = create_workspace([("中文订单.csv", cn_csv)], cfg, index=False)
        cn_health = audit_workspace(b_cn.workspace.db_path)
        order_sugg = [s for s in cn_health.suggestions if s.term == "订单量"]
        bugs["health_chinese_order_id"] = {
            "actual_columns": [c.name for c in b_cn.tables[0].columns],
            "suggested_expression": order_sugg[0].expression if order_sugg else None,
            "suggested_column": order_sugg[0].column if order_sugg else None,
        }

        # Bug 6: sources.py stale 20 MB / 40 MB error message when MAX_FILE=200MB
        oversized_file = tmp_path / "huge.csv"
        with oversized_file.open("wb") as f:
            f.seek(MAX_FILE)
            f.write(b"x")
        try:
            normalise_sources([oversized_file])
            bugs["sources_oversize_message"] = "no_error"
        except Exception as exc:
            bugs["sources_oversize_message"] = {
                "max_file_mb": MAX_FILE // (1024 * 1024),
                "actual_error": str(exc),
            }

        # Bug 7: doc_loader.py lexicographic ORDER BY doc_id (D1, D10, D11, D12, D2...)
        doc_db = tmp_path / "docs.db"
        store_documents(doc_db, [DocPassage(f"D{i}", "a.md", f"第 {i} 行", f"p{i}") for i in range(1, 13)])
        bugs["doc_id_ordering"] = [p.doc_id for p in read_documents(doc_db)]

        # Bug 8: EMBEDDING_BACKEND=dashscope without key silently degrades with ok=True, degraded=False
        emb_cfg = replace(cfg, embedding_backend="dashscope", dashscope_api_key="")
        emb_provider, emb_status = prepare_embedder(emb_cfg, use_cache=False)
        bugs["dashscope_missing_key_behavior"] = {
            "provider": emb_provider.name,
            "ok": emb_status.ok,
            "degraded": emb_status.degraded,
            "configured": emb_status.configured,
        }

        # Bug 9: supervisor synthesize_node overwrites mcp_node status="clarify" with "ok"
        r_bad_mcp = run_assistant(
            "调用不存在的外部工具",
            workspace=b1.workspace,
            model=FakeModel([{"intent": "mcp", "tool": "nonexistent_tool", "arguments": {}}]),
            workspace_dir=cfg.workspace_dir,
        )
        bugs["unknown_mcp_tool_status"] = {
            "status": r_bad_mcp.status,
            "answer": r_bad_mcp.answer,
        }

        # Bug 10: offline heuristic_plan cannot route MCP
        bugs["offline_mcp_heuristic"] = heuristic_plan("把 100 美元折算成人民币").intent

        # Bug 11: classify prompt omits 'mcp' from line 162 intent enum list & truncates history to 3 turns
        fake_tool = mcp_client.MCPTool("datasource", "fx_rate", "汇率换算", True)
        history_6 = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(1, 7)]
        cprompt = build_classify_prompt("把 100 美元折算成人民币", b1.workspace, [t1], [], history_6, [fake_tool])
        enum_line = [line for line in cprompt.splitlines() if line.startswith("intent must be exactly one of:")][0]
        bugs["classify_prompt_check"] = {
            "enum_line": enum_line,
            "mcp_in_enum_line": "mcp" in enum_line,
            "q1_in_prompt_when_6_turns": "Q1" in cprompt,
            "q4_in_prompt_when_6_turns": "Q4" in cprompt,
        }

        # Boundary tests: p3-edge sample pack + zip backend vs frontend uploader types
        edge_dir = ROOT / "data" / "samples" / "platform-tests" / "p3-edge"
        edge_files = [(p.name, p.read_bytes()) for p in sorted(edge_dir.glob("*.csv"))]
        edge_build = create_workspace(edge_files, cfg, index=False)

        # Backend ZIP test vs Frontend uploader types
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("orders.csv", csv_bytes)
        zip_build = create_workspace([("pack.zip", zbuf.getvalue())], cfg, index=False)

        # UI uploader allowed types inspection (AST/import direct check without Tornado loop hang)
        import bi_agent.universal_ui as uui
        ui_allowed_types = [*uui.TABLE_TYPES, *uui.DOC_TYPES]

        # Encrypted ZIP rejection & Path traversal rejection
        trav_err = ""
        try:
            normalise_sources([("../../etc/passwd", b"x")])
        except Exception as exc:
            trav_err = str(exc)

        unsup_err = ""
        try:
            create_workspace([("report.pdf", b"%PDF-1.4")], cfg, index=False)
        except Exception as exc:
            unsup_err = str(exc)

        bugs["boundaries"] = {
            "p3_edge_imported_tables": [t.source for t in edge_build.tables],
            "p3_edge_notices": list(edge_build.notices),
            "backend_zip_import_tables": len(zip_build.tables),
            "frontend_uploader_allowed_types": ui_allowed_types,
            "zip_allowed_in_frontend": "zip" in [t.lower().lstrip(".") for t in ui_allowed_types],
            "path_traversal_blocked": trav_err,
            "pdf_upload_rejected": unsup_err,
        }

    report["bugs_and_boundaries"] = bugs


if __name__ == "__main__":
    check_startup_and_existing()
    check_evals()
    check_multi_agent_e2e()
    check_bugs_and_boundaries()
    out_path = Path(r"C:\Users\Mike\.gemini\antigravity\brain\205c9ebd-7a59-40dd-90b5-32e5ca03a271\scratch\audit_e2e_report.json")
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("E2E_AUDIT_DONE:", out_path)
