import sqlite3
from decimal import Decimal
from pathlib import Path

import streamlit as st

from bi_agent.dashboard_charts import comparison_chart, contribution_chart
from bi_agent.db import QueryFailure, read_profile
from bi_agent.metrics import format_money, metric_catalog, resolve_metric
from bi_agent.models import DeepSeekModel, FakeModel, ModelError, load_config
from bi_agent.state import AgentResponse, shift_month
from bi_agent.workflow import run_agent


EXAMPLES = {
    "单月商品销售额": ("2017 年 1 月的商品销售额是多少？", {
        "intent": "query", "metric": "sales", "start_month": "2017-01",
    }),
    "销售额环比与归因": ("2017 年 2 月销售额较上月变化多少？按州和品类拆解。", {
        "intent": "compare", "metric": "sales", "start_month": "2017-02",
    }),
    "2017 年 12 月销售变化": ("2017 年 12 月商品销售额为什么下降？", {
        "intent": "compare", "metric": "sales", "start_month": "2017-12",
    }),
    "月份澄清": ("帮我看看销售额。", {"intent": "clarify"}),
    "只读请求验证": ("修改上个月订单的商品金额。", {"intent": "reject"}),
}
DEFAULT_EXAMPLE = "2017 年 12 月销售变化"
DIMENSION_LABELS = {"state": "州", "category": "品类"}


def _comparison_label(details: dict) -> str:
    return "同比" if shift_month(details["previous_month"], 12) == details["current_month"] else "环比"


def _conclusion(response: AgentResponse) -> str:
    details = response.analysis
    if not details or details["percent"] is None:
        return response.message
    change = Decimal(details["percent"])
    metric = resolve_metric(response.metric)["label"]
    comparison = _comparison_label(details)
    if not change:
        return f"{metric}{comparison}变化为 0.00%。"
    direction = "下降" if change < 0 else "上升"
    sentence = f"{metric}{comparison}{direction} {abs(change):.2f}%"
    if details["factors"]:
        factors = details["factors"]
        volume = abs(Decimal(factors["order_count"]))
        value = abs(Decimal(factors["order_value"]))
        factor = "订单量" if volume >= value else "客单价"
        verb = "减少是主要拖累" if change < 0 else "增加是主要拉动因素"
        sentence += f"，{factor}{verb}"
    return sentence + "。"


def _render_dialog(question: str, response: AgentResponse) -> None:
    with st.chat_message("user"):
        st.text(question)
    if response.status == "ok":
        with st.container(key="bi_conclusion"):
            st.subheader("经营结论")
            st.markdown(_conclusion(response))
        st.subheader("执行记录")
        final_step = "归因与结果核对" if response.analysis and response.analysis["dimensions"] else "生成查询结果"
        steps = ("确认指标口径", "只读 SQL 查数", final_step)
        st.html('<ol class="bi-steps">' + "".join(
            f'<li><span class="bi-step-icon" aria-hidden="true">✓</span>'
            f'<span aria-label="已完成：{step}">{step}</span></li>'
            for step in steps
        ) + "</ol>")
    elif response.status == "error":
        st.error(response.message)
    else:
        st.info(response.message)


def _render_details(response: AgentResponse) -> None:
    if response.rows:
        st.dataframe([{"分组": row.label, "结果": row.value} for row in response.rows], hide_index=True)
    if response.analysis:
        details = response.analysis
        unit = "单" if response.metric == "orders" else "BRL"
        st.subheader("两期对比")
        st.dataframe([
            {"比较期": details["previous_month"], f"结果（{unit}）": details["previous"]},
            {"比较期": details["current_month"], f"结果（{unit}）": details["current"]},
        ], hide_index=True)
        for dimension, rows in details["dimensions"].items():
            label = DIMENSION_LABELS[dimension]
            st.subheader(f"{label}贡献明细")
            st.dataframe([
                {label: row["label"], "变动（BRL）": format_money(row["delta_cents"])} for row in rows
            ], hide_index=True)


def render_query_evidence(response: AgentResponse) -> None:
    if response.metric:
        st.subheader("指标口径")
        st.write(resolve_metric(response.metric)["definition"])
        st.caption(f"口径版本 {metric_catalog()['version']}")
    if response.evidence:
        st.subheader("只读 SQL")
    for number, query in enumerate(response.evidence, start=1):
        with st.expander(f"查询 {number}", expanded=number == 1):
            st.code(query.sql, language="sql")
            st.caption("执行参数：" + ", ".join(query.params))
    st.caption(f"追踪编号 {response.trace_id}")


def _render_charts(response: AgentResponse) -> None:
    details = response.analysis
    if not details:
        if response.rows:
            st.info("查询已完成，可在「明细数据」查看结果。")
        else:
            st.info("本次没有可展示的归因图表。")
        return
    unit = "单" if response.metric == "orders" else "BRL"
    st.caption(f"{details['previous_month']} → {details['current_month']} · {unit}")
    with st.container(key="bi_summary"):
        previous, current, change = st.columns(3)
        previous.metric(details["previous_month"], f"{Decimal(details['previous']):,}")
        current.metric(details["current_month"], f"{Decimal(details['current']):,}")
        delta = Decimal(details["delta"])
        with change, st.container(key="bi_change_down" if delta < 0 else "bi_change"):
            label = f"{_comparison_label(details)}变化"
            if details["percent"] is None:
                st.metric(label, f"{delta:+,} {unit}")
            else:
                st.metric(label, f"{details['percent']}%", delta=f"{delta:+,} {unit}")
    dimensions = details["dimensions"]
    selected = next((name for name, rows in dimensions.items() if rows), None)
    chart_panel = st
    if selected:
        chart_panel, ranking = st.columns([1.25, 1])
        with ranking:
            st.subheader(f"各{DIMENSION_LABELS[selected]}贡献")
            st.altair_chart(contribution_chart(dimensions[selected]), width="stretch", theme=None)
    with chart_panel.container():
        st.subheader("量价拆解" if details["factors"] else "两期对比")
        st.altair_chart(comparison_chart(details, unit), width="stretch", theme=None)
        if details["factors"]:
            volume = Decimal(details["factors"]["order_count"])
            value = Decimal(details["factors"]["order_value"])
            st.markdown(f"订单量贡献 **{volume:+,.2f}** · 客单价贡献 **{value:+,.2f}**")
    st.caption(resolve_metric(response.metric)["definition"])


def _render_results(response: AgentResponse | None) -> None:
    charts, details, evidence = st.tabs(["归因图表", "明细数据", "口径与 SQL"])
    if response is None:
        charts.info("运行一个示例或输入业务问题，查看分析结果。")
        return
    with charts:
        _render_charts(response)
    with details:
        if response.rows or response.analysis:
            _render_details(response)
        else:
            st.info("本次没有可展示的数据明细。")
    with evidence:
        render_query_evidence(response)


def _record(history, config, question, model, planned_question=None):
    with st.spinner("正在分析数据"):
        response = run_agent(
            planned_question or question, model=model, db_path=config.db_path, trace_path=config.trace_path,
        )
    history.append((question, response))
    del history[:-10]


def render_chat_interface() -> None:
    st.set_page_config(page_title="Olist BI 分析台", layout="wide")
    st.html(Path(__file__).with_name("app.css"))
    st.html("""
        <header class="bi-header">
            <h1>Olist BI 分析台</h1>
            <span class="bi-source">Olist 历史数据</span>
            <span class="bi-readonly">只读查询</span>
        </header>
    """)
    config = load_config()
    try:
        profile = read_profile(config.db_path)
    except (OSError, sqlite3.DatabaseError, QueryFailure):
        st.info("请先依照 README 导入 Olist 的五张核心表。")
        return
    months = profile["complete_months"]
    if months:
        st.caption(f"历史快照 · 可分析月份 {months[0]} 至 {months[-1]} · 金额单位 BRL")
    history = st.session_state.setdefault("history", [])
    default_example = "单月商品销售额"
    if {"2017-11", "2017-12"}.issubset(months):
        default_example = DEFAULT_EXAMPLE
        if not history:
            question, plan = EXAMPLES[DEFAULT_EXAMPLE]
            _record(history, config, question, FakeModel([plan]))

    with st.container(key="bi_workspace"):
        left, right = st.columns([0.9, 1.4], gap="medium")
        with left, st.container(border=True, key="bi_dialog"):
            st.subheader("分析对话")
            selected = len(history) - 1
            if len(history) > 1:
                selected = st.selectbox(
                    "分析记录", range(len(history) - 1, -1, -1),
                    format_func=lambda index: f"{index + 1}. {history[index][0]}",
                    key=f"record_{history[-1][1].trace_id}",
                )
            response = None
            if history:
                question, response = history[selected]
                _render_dialog(question, response)

            mode = "预设演示"
            if config.api_key:
                mode = st.radio("运行模式", ["预设演示", "DeepSeek 自然语言"], horizontal=True)
            else:
                st.caption("预设演示 · 配置 DeepSeek 后可自由提问")
            if mode == "预设演示":
                picker, action = st.columns([3, 1], gap="small", vertical_alignment="bottom")
                example = picker.selectbox(
                    "示例问题", list(EXAMPLES), index=list(EXAMPLES).index(default_example), key="demo_example",
                )
                if action.button("分析", type="primary", key="run_demo"):
                    question, plan = EXAMPLES[example]
                    _record(history, config, question, FakeModel([plan]))
                    st.rerun()
            elif question := st.chat_input("输入业务问题", max_chars=2000, key="bi_question"):
                try:
                    model = DeepSeekModel(config)
                except ModelError as error:
                    st.error(str(error))
                else:
                    planned_question = question
                    if history and history[-1][1].status == "clarify":
                        planned_question = f"原问题：{history[-1][0]}\n补充信息：{question}"
                    _record(history, config, question, model, planned_question)
                    st.rerun()

        with right, st.container(border=True, key="bi_results"):
            _render_results(response)


render_chat_interface()
