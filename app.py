import sqlite3

import streamlit as st

from bi_agent.db import QueryFailure, read_profile
from bi_agent.metrics import format_money, metric_catalog, resolve_metric
from bi_agent.models import DeepSeekModel, FakeModel, ModelError, load_config
from bi_agent.report import build_chart_data, render_chart
from bi_agent.state import AgentResponse
from bi_agent.workflow import run_agent


EXAMPLES = {
    "单月商品销售额": ("2017 年 1 月的商品销售额是多少？", {
        "intent": "query", "metric": "sales", "start_month": "2017-01",
    }),
    "销售额环比与归因": ("2017 年 2 月销售额较上月变化多少？按州和品类拆解。", {
        "intent": "compare", "metric": "sales", "start_month": "2017-02",
    }),
    "2017 年 12 月销售变化": ("2017 年 12 月销售额环比怎么样？哪些州和品类影响最大？", {
        "intent": "compare", "metric": "sales", "start_month": "2017-12",
    }),
    "月份澄清": ("帮我看看销售额。", {"intent": "clarify"}),
    "只读请求验证": ("修改上个月订单的商品金额。", {"intent": "reject"}),
}


def render_query_evidence(response: AgentResponse) -> None:
    with st.expander("口径与查询依据"):
        if response.metric:
            entry = resolve_metric(response.metric)
            st.write(entry["definition"])
            st.caption(f"口径版本 {metric_catalog()['version']}")
        if response.period:
            st.write("比较或查询期间", " / ".join(response.period))
        for query in response.evidence:
            st.code(query.sql, language="sql")
            st.caption("执行参数：" + ", ".join(query.params))
        st.caption(f"追踪编号 {response.trace_id}")


def render_response(response: AgentResponse) -> None:
    if response.status == "ok":
        st.markdown(response.message)
    elif response.status == "error":
        st.error(response.message)
    else:
        st.info(response.message)
    if response.rows:
        st.dataframe([{"分组": row.label, "结果": row.value} for row in response.rows], hide_index=True)
    if response.analysis:
        details = response.analysis
        first, last, change = st.columns(3)
        first.metric(details["previous_month"], details["previous"])
        last.metric(details["current_month"], details["current"])
        change.metric("变动", details["delta"], f"{details['percent']}%" if details["percent"] else None)
        for chart in build_chart_data(response):
            st.pyplot(render_chart(chart))
        for dimension, rows in details["dimensions"].items():
            label = "州" if dimension == "state" else "品类"
            with st.expander(f"{label}贡献明细"):
                st.dataframe([
                    {label: row["label"], "变动（BRL）": format_money(row["delta_cents"])} for row in rows
                ], hide_index=True)
    render_query_evidence(response)


def render_chat_interface() -> None:
    st.set_page_config(page_title="Olist BI 智能体", layout="wide")
    st.title("Olist BI 智能体")
    config = load_config()
    try:
        profile = read_profile(config.db_path)
    except (OSError, sqlite3.DatabaseError, QueryFailure):
        st.info("请先依照 README 导入 Olist 的五张核心表。")
        return
    months = profile["complete_months"]
    if months:
        st.caption(f"历史快照 · 可分析月份 {months[0]} 至 {months[-1]} · 金额单位 BRL")
    mode = "预设演示"
    if config.api_key:
        mode = st.radio("运行模式", ["预设演示", "DeepSeek 自然语言"], horizontal=True)
    else:
        st.caption("当前使用预设查询计划。配置 DeepSeek 密钥后可输入任意 BI 问题。")

    history = st.session_state.setdefault("history", [])
    for question, response in history:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            render_response(response)

    if mode == "预设演示":
        example = st.selectbox("示例问题", list(EXAMPLES), key="demo_example")
        if not st.button("运行示例", key="run_demo"):
            return
        question, plan = EXAMPLES[example]
        model = FakeModel([plan])
        planned_question = question
    else:
        question = st.chat_input("输入指标、月份和要分析的维度")
        if not question:
            return
        try:
            model = DeepSeekModel(config)
        except ModelError as error:
            st.error(str(error))
            return
        planned_question = question
        if history and history[-1][1].status == "clarify":
            old_question = history[-1][0]
            planned_question = f"原问题：{old_question}\n补充信息：{question}"

    with st.spinner("正在查询数据"):
        response = run_agent(
            planned_question, model=model, db_path=config.db_path, trace_path=config.trace_path,
        )
    history.append((question, response))
    del history[:-10]
    st.rerun()


render_chat_interface()
