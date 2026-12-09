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
from bi_agent.models import Config, DeepSeekModel, ModelError
from bi_agent.rag.embedding import prepare_embedder
from bi_agent.telemetry import export_trace_summary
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
STEP_ICONS = {"ok": "✓", "": "·"}


def _active_workspace(config: Config, summaries: list[WorkspaceSummary]) -> WorkspaceSummary | None:
    ids = [item.workspace_id for item in summaries]
    labels = {item.workspace_id: item.name for item in summaries}
    stored = st.session_state.get("universal_active")
    if stored is not None and stored not in ids:
        # The widget has not been created yet in this run, so the key is safe to drop.
        st.session_state.pop("universal_active", None)
        stored = None
    if not ids:
        return None
    if stored in ids:
        # Passing index as well would make Streamlit warn about a widget that has
        # both a default and a session-state value.
        chosen = st.selectbox("当前工作区", ids, format_func=lambda value: labels.get(value, value), key="universal_active")
    else:
        chosen = st.selectbox(
            "当前工作区", ids, index=0, format_func=lambda value: labels.get(value, value), key="universal_active"
        )
    return next(item for item in summaries if item.workspace_id == chosen)


def _render_uploader(config: Config) -> None:
    summaries = list_workspaces(config.workspace_dir)
    with st.expander("上传数据集", expanded=not summaries):
        st.caption(
            "表格与文档在同一个入口选择，系统按扩展名自动分流：CSV / TSV / XLSX 建表，TXT / Markdown 作为业务文档。"
            "选好文件后填一个工作区名称，再点「创建并导入」。"
            "单文件上限 200 MB，单次最多 48 个文件、总计 400 MB，单表最多 100 万行。"
        )
        mode = st.radio(
            "上传方式", ["选择文件", "选择整个文件夹"], horizontal=True, key="universal_upload_mode"
        )
        if mode == "选择文件":
            items = st.file_uploader(
                "选择文件（可多选）",
                type=[*TABLE_TYPES, *DOC_TYPES],
                accept_multiple_files=True,
                key="universal_files",
                help="按住 Ctrl / Shift 一次选中多个文件，或把多个文件一起拖进虚线框。",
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
            st.session_state.pop("universal_answer", None)
            st.session_state.pop("universal_new_name", None)
            if build.notices:
                st.session_state.universal_notices = list(build.notices)
            st.rerun()


def _render_workspace_bar(config: Config, workspace: WorkspaceSummary) -> None:
    meta, actions = st.columns([3, 1])
    with meta:
        bits = [f"**{workspace.name}**", workspace.describe()]
        if workspace.embedding_backend:
            bits.append(f"向量 {workspace.embedding_backend}（{workspace.embedding_dimensions} 维）")
        if workspace.index_status:
            bits.append(f"索引 {workspace.index_status}")
        st.caption(" · ".join(bits))
        if workspace.name != workspace.workspace_id:
            st.caption(f"工作区编号 {workspace.workspace_id}")
        if workspace.sources:
            st.caption("来源：" + "、".join(workspace.sources[:6]))
    with actions:
        if st.button("重建索引", key="rebuild_index"):
            with st.spinner("正在重建向量索引"):
                try:
                    result = rebuild_index(config, workspace.workspace_id)
                    st.toast(f"索引已重建：{result.get('schema_chunks', 0)} 表 / {result.get('doc_chunks', 0)} 文档")
                except Exception as exc:
                    st.error(f"重建失败：{exc}")

    with st.expander("重命名或删除这个工作区"):
        new_name = st.text_input(
            "新名称",
            value=workspace.name,
            key=f"rename_{workspace.workspace_id}",
            max_chars=40,
            help="只改变显示名称，目录与追踪编号保持不变。",
        )
        save, remove = st.columns(2)
        if save.button("保存名称", key="save_workspace_name"):
            if rename_workspace(config.workspace_dir, workspace.workspace_id, new_name):
                st.toast("名称已更新")
                st.rerun()
            else:
                st.warning("名称不能为空。")
        if remove.button("删除工作区", key="delete_workspace"):
            delete_workspace(config.workspace_dir, workspace.workspace_id)
            st.session_state.pop("universal_answer", None)
            st.rerun()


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
                )
            except Exception as exc:  # a vanished workspace must not blow up the page
                st.error(f"分析未能完成：{exc}")
                return
        st.session_state.universal_answer = response

    response = st.session_state.get("universal_answer")
    if response is not None and response.workspace_id == workspace.workspace_id:
        _render_answer(config, response)


def render_universal_workspace(config: Config) -> None:
    st.header("通用多智能体分析台")
    st.caption("上传任意业务数据，由 Supervisor 调度取数、分析与文档检索三个专员，输出带依据的结论。")
    notices = st.session_state.pop("universal_notices", None)
    if notices:
        for notice in notices:
            st.warning(notice)
    _render_uploader(config)
    summaries = list_workspaces(config.workspace_dir)
    if not summaries:
        st.info("还没有工作区。请上传 CSV / Excel 表格，必要时补充制度文档，然后建立工作区。")
        return
    workspace = _active_workspace(config, summaries)
    if workspace is None:
        return
    _render_workspace_bar(config, workspace)
    _render_ask(config, workspace)
