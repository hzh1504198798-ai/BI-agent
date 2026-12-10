"""Universal multi-agent workbench.

One page that owns the whole loop: upload tables and documents, build the
workspace, ask a question, then inspect the answer, the execution flow, the
chart, the rows and the evidence that produced them.
"""

import csv
import io
from pathlib import Path
from uuid import uuid4

import streamlit as st

from bi_agent.agents.supervisor import AssistantResponse, run_assistant
from bi_agent.ingestion.sources import SourceError
from bi_agent.memory import (
    MetricMemory,
    extract_filter,
    forget as forget_metric,
    load as load_metrics,
    save as save_metric,
)
from bi_agent.models import Config, DeepSeekModel, ModelError
from bi_agent.rag.embedding import prepare_embedder
from bi_agent.skills import audit_workspace
from bi_agent.telemetry import export_trace_summary
from bi_agent.tools.mcp_client import available_tools
from bi_agent.workspaces import (
    WorkspaceSummary,
    create_workspace,
    delete_workspace,
    list_workspaces,
    rebuild_index,
    rename_workspace,
)

TABLE_TYPES = ["csv", "tsv", "xlsx"]
DOC_TYPES = ["txt", "md"]
MAX_TURNS = 6


def _render_create_form(config: Config) -> None:
    """Upload + name + explicit create. Lives in the sidebar."""
    st.caption("表格与文档在同一个入口选择，按扩展名自动分流：CSV / TSV / XLSX 建表，TXT / Markdown 作为业务文档。")
    mode = st.radio("上传方式", ["选择文件", "选择整个文件夹"], key="universal_upload_mode")
    if mode == "选择文件":
        items = st.file_uploader(
            "选择文件（可多选）",
            type=[*TABLE_TYPES, *DOC_TYPES],
            accept_multiple_files=True,
            key="universal_files",
            help="按住 Ctrl / Shift 一次选中多个文件，也可以把多个文件一起拖进虚线框。",
        )
    else:
        items = st.file_uploader(
            "选择文件夹",
            type=[*TABLE_TYPES, *DOC_TYPES],
            accept_multiple_files="directory",
            key="universal_folder",
            help="会读取所选文件夹及其子文件夹中的受支持文件，并保留相对路径。",
        )
    selected = list(items or [])
    suggestion = Path(selected[0].name.split("/")[0]).stem if selected else ""
    name = st.text_input(
        "工作区名称",
        key="universal_new_name",
        max_chars=40,
        placeholder=f"留空则用「{suggestion}」" if suggestion else "例如：销售数据 2024",
    )
    if st.button("创建并导入", key="build_universal", type="primary", disabled=not selected):
        payload = [(item.name, item.getvalue()) for item in selected]
        with st.spinner("正在建表、剖析结构并写入向量索引"):
            try:
                build = create_workspace(payload, config, display_name=name)
            except SourceError as exc:
                st.error(str(exc))
                return
            except Exception as exc:  # never lose the UI over one bad file
                st.error(f"建库失败：{exc}")
                return
        st.session_state.universal_active = build.workspace.workspace_id
        st.session_state.universal_new_open = False
        st.session_state.pop("universal_answer", None)
        st.session_state.pop("universal_new_name", None)
        if build.notices:
            st.session_state.universal_notices = list(build.notices)
        st.rerun()


def _render_workspace_actions(config: Config, workspace: WorkspaceSummary) -> None:
    new_name = st.text_input(
        "新名称",
        value=workspace.name,
        key=f"rename_{workspace.workspace_id}",
        max_chars=40,
        help="只改变显示名称，目录与追踪编号保持不变。",
    )
    if st.button("保存名称", key="save_workspace_name"):
        if rename_workspace(config.workspace_dir, workspace.workspace_id, new_name):
            st.toast("名称已更新")
            st.rerun()
        else:
            st.warning("名称不能为空。")
    if st.button("重建索引", key="rebuild_index"):
        with st.spinner("正在重建向量索引"):
            try:
                result = rebuild_index(config, workspace.workspace_id)
                st.toast(f"索引已重建：{result.get('schema_chunks', 0)} 表 / {result.get('doc_chunks', 0)} 文档")
            except Exception as exc:
                st.error(f"重建失败：{exc}")
    if st.button("删除工作区", key="delete_workspace"):
        delete_workspace(config.workspace_dir, workspace.workspace_id)
        st.session_state.pop("universal_answer", None)
        st.rerun()

    st.divider()
    _render_memory_panel(workspace)


def _render_sidebar(config: Config, summaries: list[WorkspaceSummary]) -> WorkspaceSummary | None:
    """Workspace navigation, mirroring the left rail of a chat product."""
    with st.sidebar:
        st.markdown("### 工作区")
        if st.button("＋ 新建工作区", key="universal_new_toggle", use_container_width=True):
            st.session_state.universal_new_open = not st.session_state.get("universal_new_open", False)
        if st.session_state.get("universal_new_open") or not summaries:
            _render_create_form(config)
            st.divider()
        if not summaries:
            st.caption("还没有工作区。")
            _render_mcp_tools()
            return None

        ids = [item.workspace_id for item in summaries]
        labels = {item.workspace_id: item.name for item in summaries}
        stored = st.session_state.get("universal_active")
        if stored is not None and stored not in ids:
            # The widget is created below, so the stale key is safe to drop here.
            st.session_state.pop("universal_active", None)
        chosen = st.radio(
            "选择一个工作区",
            ids,
            format_func=lambda value: labels.get(value, value),
            key="universal_active",
            label_visibility="collapsed",
        )
        selected = next(item for item in summaries if item.workspace_id == chosen)
        st.caption(selected.describe())
        if selected.index_status:
            st.caption(f"索引 {selected.index_status} · 向量 {selected.embedding_backend or 'local'}")
        with st.expander("管理当前工作区"):
            _render_workspace_actions(config, selected)
        _render_mcp_tools()
        return selected


def _render_mcp_tools() -> None:
    """External tools discovered over MCP; the list is cached for a few minutes."""
    try:
        tools = available_tools()
    except Exception as exc:  # an unreachable server must not break the page
        with st.expander("外部工具（MCP）"):
            st.caption(f"发现失败：{exc}")
        return
    if not tools:
        return
    with st.expander(f"外部工具（MCP）· {len(tools)} 个"):
        for tool in tools:
            st.caption(f"{tool.name} · {tool.description}")
        st.caption("问「把 100 美元折算成人民币」这类问题时会被路由到外部工具。")


def _render_workspace_header(workspace: WorkspaceSummary) -> None:
    with st.container(border=True):
        st.markdown(f"#### {workspace.name}")
        bits = [workspace.describe()]
        if workspace.name != workspace.workspace_id:
            bits.append(f"编号 {workspace.workspace_id}")
        st.caption(" · ".join(bits))
        if workspace.sources:
            st.caption("来源：" + "、".join(workspace.sources[:6]))


def _render_flow(trace: dict) -> None:
    steps = trace.get("steps") or []
    if not steps:
        st.caption("没有记录到执行步骤。")
        return
    rows = []
    for step in steps:
        elapsed = step.get("elapsed_ms")
        if elapsed is None:
            shown = "—"
        elif int(elapsed) == 0:
            shown = "<1 ms"
        else:
            shown = f"{int(elapsed)} ms"
        rows.append(
            {
                "步骤": step.get("label") or step.get("step"),
                "状态": "完成" if step.get("status") in {"ok", "", None} else step.get("status"),
                "耗时": shown,
            }
        )
    st.dataframe(rows, hide_index=True)
    tokens = []
    if trace.get("input_tokens"):
        tokens.append(f"输入 {trace['input_tokens']:,} tokens")
    if trace.get("output_tokens"):
        tokens.append(f"输出 {trace['output_tokens']:,} tokens")
    if tokens:
        st.caption(" · ".join(tokens))


def _download_button(response: AssistantResponse) -> None:
    if response.rows is None or not response.rows.rows:
        return
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(response.rows.columns)
    writer.writerows(response.rows.rows)
    st.download_button(
        "下载明细 CSV",
        data=buffer.getvalue().encode("utf-8-sig"),
        file_name=f"{response.workspace_id}-{response.trace_id[:8]}.csv",
        mime="text/csv",
        key="download_detail",
    )


def _render_evidence(response: AssistantResponse) -> None:
    if response.sql:
        st.html('<span class="bi-readonly">sqlglot 只读校验通过 · 单条 SELECT</span>')
        st.code(response.sql, language="sql")
    else:
        st.info("本次没有执行 SQL。")
    rag = response.rag
    if rag is not None and rag.docs:
        st.subheader("资料召回")
        for hit in rag.docs:
            with st.expander(f"[{hit.doc_id}] {hit.source} · {hit.location}"):
                st.text(hit.text)
    if response.citations:
        st.caption("引用：" + "、".join(f"[{item}]" for item in response.citations))
    if rag is not None and rag.tables:
        st.subheader("命中数据表")
        st.caption("、".join(hit.table_name for hit in rag.tables))
    st.caption(f"追踪编号 {response.trace_id}")


def _render_answer(config: Config, response: AssistantResponse) -> None:
    trace = export_trace_summary(config.trace_path, response.trace_id)
    left, right = st.columns([1, 1.25], gap="medium")
    with left, st.container(border=True):
        st.subheader("分析结论")
        if response.status == "ok":
            st.markdown(response.answer)
        elif response.status == "rejected":
            st.warning(response.answer)
        elif response.status == "clarify":
            st.info(response.answer)
        else:
            st.error(response.answer)
        with st.expander("多智能体执行流（耗时与 Token）"):
            _render_flow(trace)

    with right, st.container(border=True):
        charts, detail, evidence = st.tabs(["图表", "明细数据", "依据"])
        with charts:
            analysis = response.analysis
            if analysis is not None and analysis.chart_spec:
                st.plotly_chart(analysis.chart_spec, width="stretch")
                st.caption(analysis.summary)
            elif analysis is not None and len(analysis.rows) == 1:
                value = analysis.metrics.get("结果") or str(analysis.rows[0][-1])
                st.metric("查询结果", value)
                st.caption("这是单个数值，没有可绘制的图表；口径与依据见其他标签页。")
            elif analysis is not None:
                st.info(analysis.summary)
            else:
                st.info("本次没有可展示的图表。")
        with detail:
            if response.rows is not None and response.rows.rows:
                st.dataframe(
                    [dict(zip(response.rows.columns, row)) for row in response.rows.rows],
                    hide_index=True,
                )
                if response.rows.truncated:
                    st.caption("结果已按上限截断，请缩小查询范围。")
                _download_button(response)
            else:
                st.info("本次没有可展示的数据明细。")
        with evidence:
            _render_evidence(response)


def _render_ask(config: Config, workspace: WorkspaceSummary) -> None:
    st.markdown("#### 提问")
    if not config.api_key:
        st.caption("当前未配置 DEEPSEEK_API_KEY，只能检索资料，无法生成 SQL。")
    with st.form("universal_question_form"):
        question = st.text_area(
            "问题",
            key="universal_question",
            height=90,
            max_chars=2000,
            placeholder="例如：各品类的销售额分别是多少？年度预算超支会怎么处理？",
        )
        submitted = st.form_submit_button("提交分析", type="primary", key="ask_universal")
    if submitted:
        if not question.strip():
            st.warning("请输入问题。")
            return
        model = None
        if config.api_key:
            try:
                model = DeepSeekModel(config)
            except ModelError as exc:
                st.warning(str(exc))
        embedder, status = prepare_embedder(config)
        history = _conversation(workspace.workspace_id)
        with st.spinner("智能体协作中"):
            try:
                response = run_assistant(
                    question,
                    workspace=workspace,
                    model=model,
                    workspace_dir=config.workspace_dir,
                    embedder=embedder,
                    embedder_status=status,
                    trace_path=config.trace_path,
                    trace_id=uuid4().hex,
                    history=history,
                )
            except Exception as exc:  # a vanished workspace must not blow up the page
                st.error(f"分析未能完成：{exc}")
                return
        st.session_state.universal_answer = response
        history.append({"question": question, "answer": response.answer})
        del history[:-MAX_TURNS]
        _save_conversation(workspace.workspace_id, history)

    _render_history(workspace)

    response = st.session_state.get("universal_answer")
    if response is not None and response.workspace_id == workspace.workspace_id:
        _render_answer(config, response)


def _conversation(workspace_id: str) -> list[dict]:
    """Short-term memory: the turns of this workspace, kept in the session."""
    store = st.session_state.setdefault("universal_history", {})
    return list(store.get(workspace_id, []))


def _save_conversation(workspace_id: str, history: list[dict]) -> None:
    st.session_state.setdefault("universal_history", {})[workspace_id] = history


def _render_history(workspace: WorkspaceSummary) -> None:
    history = _conversation(workspace.workspace_id)
    if not history:
        return
    with st.expander(f"对话记忆（{len(history)} 轮，追问会用到）"):
        for turn in history[-MAX_TURNS:]:
            st.markdown(f"**问：**{turn['question']}")
            st.caption(f"答：{turn['answer'][:160]}")
        if st.button("清空对话记忆", key="clear_history"):
            _save_conversation(workspace.workspace_id, [])
            st.session_state.pop("universal_answer", None)
            st.rerun()


def _render_memory_panel(workspace: WorkspaceSummary) -> None:
    """Long-term memory: the metric definitions frozen for this workspace."""
    db_path = Path(workspace.db_path)
    remembered = load_metrics(db_path)
    st.markdown("**指标口径（记忆）**")
    if remembered:
        for metric in remembered.values():
            origin = "人工" if metric.source == "user" else "自动"
            st.caption(f"{metric.describe()} · {origin} · v{metric.version}")
    else:
        st.caption("还没有记住的口径。问一次带指标的问题，之后会固定复用同一个算法。")

    last = st.session_state.get("universal_answer")
    suggested = extract_filter(getattr(last, "sql", "") or "") if last is not None else ""
    if suggested:
        st.caption(f"上次查询带了过滤：{suggested}（想固定就填到下面）")

    term = st.text_input("指标名", key=f"metric_term_{workspace.workspace_id}", max_chars=20)
    expression = st.text_input(
        "算法", key=f"metric_expr_{workspace.workspace_id}", max_chars=120,
        placeholder="例如 SUM(price)",
    )
    filter_text = st.text_input(
        "过滤条件（可选）",
        key=f"metric_filter_{workspace.workspace_id}",
        max_chars=160,
        placeholder=suggested or "例如 order_status = 'delivered'",
        help="写在这里的条件会跟着口径一起注入后续查询，例如只统计已送达订单。",
    )
    columns = st.columns(2)
    if columns[0].button("记住口径", key="save_metric"):
        if not term.strip() or not expression.strip():
            st.warning("指标名和算法都要填。")
        else:
            save_metric(
                db_path,
                MetricMemory(
                    term=term.strip(),
                    expression=expression.strip(),
                    source="user",
                    filter=filter_text.strip(),
                ),
            )
            st.toast("已记住，人工口径不会被自动覆盖")
            st.rerun()
    if columns[1].button("清除全部", key="clear_metrics", disabled=not remembered):
        for existing in remembered:
            forget_metric(db_path, existing)
        st.rerun()


def _render_health(workspace: WorkspaceSummary) -> None:
    """The audit runs on the stored profile, so it costs one small read."""
    db_path = Path(workspace.db_path)
    try:
        report = audit_workspace(db_path)
    except Exception as exc:  # a corrupt profile must not hide the workbench
        st.caption(f"体检暂时不可用：{exc}")
        return
    with st.expander(f"数据体检 · {report.headline()}"):
        problems = [issue for issue in report.issues if issue.severity == "warn"]
        for issue in problems[:8]:
            st.caption(f"⚠ {issue.table}：{issue.message}")
        notes = [issue for issue in report.issues if issue.severity == "info"]
        for issue in notes[:4]:
            st.caption(f"· {issue.table}：{issue.message}")
        if report.coverage:
            st.caption("时间覆盖：")
            for line in report.coverage[:4]:
                st.caption(f"- {line}")
        if report.joins:
            st.caption("可关联：" + report.joins[0])
            if len(report.joins) > 1:
                st.caption(f"（另有 {len(report.joins) - 1} 条关联线索）")
        if report.suggestions:
            st.markdown("**建议口径**")
            for index, suggestion in enumerate(report.suggestions):
                left, right = st.columns([3, 1])
                left.caption(suggestion.describe())
                if right.button("采用", key=f"adopt_{workspace.workspace_id}_{index}"):
                    save_metric(
                        db_path,
                        MetricMemory(suggestion.term, suggestion.expression, source="user"),
                    )
                    st.toast(f"已记住：{suggestion.term} = {suggestion.expression}")
                    st.rerun()
        else:
            st.caption("没有识别出可用的指标列，可以在「指标口径」里手动指定。")


def render_universal_workspace(config: Config) -> None:
    st.header("通用多智能体分析台")
    st.caption("上传任意业务数据，由 Supervisor 调度取数、分析与文档检索三个专员，输出带依据的结论。")
    notices = st.session_state.pop("universal_notices", None)
    if notices:
        for notice in notices:
            st.warning(notice)
    summaries = list_workspaces(config.workspace_dir)
    workspace = _render_sidebar(config, summaries)
    if workspace is None:
        st.info("左侧还没有工作区。点「＋ 新建工作区」上传表格或文档，命名后创建。")
        return
    _render_workspace_header(workspace)
    _render_health(workspace)
    _render_ask(config, workspace)
