import streamlit as st

from bi_agent.knowledge_files import SUPPORTED_FILES, load_knowledge
from bi_agent.knowledge_qa import ask_knowledge
from bi_agent.models import Config, DeepSeekModel, ModelError


def render_knowledge_workspace(config: Config) -> None:
    st.header("通用数据与知识库")
    source, results = st.columns([0.85, 1.4], gap="medium")
    with source, st.container(border=True):
        st.subheader("资料导入")
        files = st.file_uploader(
            "添加文件或 ZIP", type=SUPPORTED_FILES, accept_multiple_files=True, key="knowledge_files",
            help="表格支持 CSV、TSV、XLSX。文档支持 TXT、Markdown、DOCX、文字版 PDF。ZIP 可以装入上述文件。",
        )
        folder_files = st.file_uploader(
            "选择本地文件夹", type=SUPPORTED_FILES, accept_multiple_files="directory", key="knowledge_folder",
            help="会读取所选文件夹及其子文件夹中的受支持文件，保留来源的相对路径。",
        )
        selected_files = [*files, *folder_files]
        if st.button("建立知识库", disabled=not selected_files, key="build_knowledge", type="primary"):
            try:
                with st.spinner("正在读取文件"):
                    base = load_knowledge([(file.name, file.getvalue()) for file in selected_files])
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state.knowledge_base = base
                st.session_state.pop("knowledge_answer", None)
        base = st.session_state.get("knowledge_base")
        if base is not None:
            document_count = len({passage.source for passage in base.passages})
            st.caption(f"当前知识库包含 {len(base.tables)} 张表和 {document_count} 份可检索文档。")
            if base.notices:
                st.warning("有文件需要核对，请查看导入提示。")
                for notice in base.notices:
                    st.text(notice)
            with st.expander("已导入来源"):
                for table in base.tables:
                    st.text(f"{table.id} · {table.source} · {len(table.rows):,} 行")
                for name in dict.fromkeys(passage.source for passage in base.passages):
                    st.text(name)

    with results, st.container(border=True):
        st.subheader("向知识库提问")
        if base is None:
            st.info("先添加文件、ZIP 或本地文件夹，再建立知识库。")
            return
        online = st.checkbox(
            "使用 DeepSeek 理解问题和归纳原文", disabled=not config.api_key, key="knowledge_model",
            help="启用后会向配置的模型服务发送问题、相关文档片段和表头。表格的明细行和计算留在本机。",
        )
        with st.form("knowledge_question_form"):
            question = st.text_area(
                "问题", key="knowledge_question", max_chars=2000, height=95,
                placeholder="例如：按部门汇总成本，并说明手册里的统计口径。",
            )
            submitted = st.form_submit_button("提问", key="ask_knowledge", type="primary")
        if submitted:
            try:
                model = DeepSeekModel(config) if online else None
            except ModelError as exc:
                st.warning(str(exc))
                model = None
            with st.spinner("正在检索与分析"):
                st.session_state.knowledge_answer = ask_knowledge(question, base, model=model)
        answer = st.session_state.get("knowledge_answer")
        if answer is None:
            return
        if answer.status == "ok":
            st.text(answer.summary)
        else:
            st.info(answer.summary)
        if answer.rows:
            st.dataframe([dict(zip(answer.columns, row)) for row in answer.rows], hide_index=True, width="stretch")
        if answer.evidence:
            st.subheader("来源与依据")
            for item in answer.evidence:
                with st.expander(f"[{item.id}] {item.location}"):
                    st.text(f"{item.source}\n{item.text}")
