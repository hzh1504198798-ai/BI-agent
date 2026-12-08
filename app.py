import sqlite3
from decimal import Decimal
from pathlib import Path

import streamlit as st

from bi_agent.dashboard_charts import comparison_chart, contribution_chart, factor_contribution_chart, query_results_chart
from bi_agent.db import QueryFailure, read_profile
from bi_agent.metrics import format_money, metric_catalog, resolve_metric
from bi_agent.models import DeepSeekModel, FakeModel, ModelError, load_config
from bi_agent.state import AgentResponse, shift_month
from bi_agent.workflow import run_agent


EXAMPLES = {
    "单月商品销售额": ("2017 年 1 月的商品销售额是多少？", {
        "intent": "query", "metric": "sales", "start_month": "2017-01",
    }),
    "月度订单趋势": ("2017 年 1 月和 2 月各有多少有效订单？", {
        "intent": "query", "metric": "orders", "start_month": "2017-01", "end_month": "2017-02",
        "dimension": "month",
    }),
    "销售额环比与归因": ("2017 年 2 月销售额较上月变化多少？按州和品类拆解。", {
        "intent": "compare", "metric": "sales", "start_month": "2017-02",
    }),
    "2017 年 12 月销售变化": ("2017 年 12 月商品销售额为什么下降？", {
        "intent": "compare", "metric": "sales", "start_month": "2017-12",
    }),
    "三个月销售额变化": ("请按月列出 2017 年 11 月至 2018 年 1 月的商品销售额，并分别计算 12 月比 11 月、1 月比 12 月的变化", {
        "intent": "compare", "metric": "sales", "start_month": "2017-11", "end_month": "2018-01", "dimension": "month",
    }),
    "月份澄清": ("帮我看看销售额。", {"intent": "clarify"}),
    "销售增长建议": ("给我提出几个可以执行的提高销售额的办法", {"intent": "advise"}),
    "只读请求验证": ("修改上个月订单的商品金额。", {"intent": "reject"}),
}
DEFAULT_EXAMPLE = "2017 年 12 月销售变化"
DIMENSION_LABELS = {"state": "州", "category": "品类"}
LIVE_MODE = "自由提问"
DEMO_MODE = "功能演示"
DEMO_SOURCE = "功能演示（预设流程）"
LIVE_SOURCE = "DeepSeek 真实问答"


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


def _render_dialog(question: str, response: AgentResponse, source: str | None) -> None:
    if getattr(response, "is_explanation", False):
        st.caption("结果来源：指标口径库与快照记录")
    elif source:
        st.caption(f"结果来源：{source}")
    with st.chat_message("user"):
        st.text(question)
    if getattr(response, "is_explanation", False):
        st.info("已整理统计口径和校验信息，可在右侧查看。")
        return
    if getattr(response, "advice", None) and not response.evidence:
        with st.container(key="bi_conclusion"):
            st.subheader("经营建议")
            st.markdown(response.message)
        return
    if response.status == "ok":
        with st.container(key="bi_conclusion"):
            st.subheader("经营结论")
            st.markdown(_conclusion(response))
        st.subheader("执行记录")
        has_attribution = (response.analysis and response.analysis["dimensions"]) or getattr(response, "sales_period_factors", None)
        final_step = "归因与结果核对" if has_attribution else "生成查询结果"
        steps = ("确认指标口径", "只读 SQL 查数", final_step)
        st.html('<ol class="bi-steps">' + "".join(
            f'<li><span class="bi-step-icon" aria-hidden="true">✓</span>'
            f'<span aria-label="已完成：{step}">{step}</span></li>'
            for step in steps
        ) + "</ol>")
    else:
        labels = {"clarify": "请补充信息", "rejected": "只读保护", "no_data": "没有匹配数据", "error": "分析未完成"}
        st.subheader(labels[response.status])
        if response.status == "error":
            st.error(response.message)
        else:
            st.info(response.message)


def _render_details(response: AgentResponse) -> None:
    if response.monthly_changes:
        unit = "单" if response.metric == "orders" else "BRL"
        st.subheader("逐月金额与环比" if unit == "BRL" else "逐月订单量与环比")
        show_factors = any(getattr(row, "order_count", None) is not None for row in response.monthly_changes)
        rows = []
        for row in response.monthly_changes:
            details = {
                "月份": row.month, f"结果（{unit}）": row.value,
                f"较上月变动（{unit}）": row.delta if row.delta is not None else "—",
                "环比": f"{row.percent}%" if row.percent is not None else "—",
            }
            if show_factors:
                factors = row.factors or {}
                details.update({
                    "有效订单量": row.order_count, "客单价（BRL）": row.aov or "—",
                    "订单量贡献（BRL）": factors.get("order_count", "—"),
                    "客单价贡献（BRL）": factors.get("order_value", "—"),
                })
            rows.append(details)
        st.dataframe(rows, hide_index=True)
    elif response.rows:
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
        if reference_id := getattr(response, "reference_trace_id", None):
            st.caption(f"引用的原分析追踪编号 {reference_id}")
    elif getattr(response, "is_explanation", False):
        st.info("本次说明来自指标口径库和 Olist 快照导入记录。")
    else:
        st.info("本次没有可展示的 SQL 依据。")
    for number, query in enumerate(response.evidence, start=1):
        with st.expander(f"查询 {number}", expanded=number == 1):
            st.code(query.sql, language="sql")
            st.caption("执行参数：" + ", ".join(query.params))
    st.caption(f"追踪编号 {response.trace_id}")


def _render_charts(response: AgentResponse) -> None:
    details = response.analysis
    unit = "单" if response.metric == "orders" else "BRL"
    if response.monthly_changes:
        st.subheader(f"{resolve_metric(response.metric)['label']}逐月趋势")
        chart_result = query_results_chart(response.rows, unit)
        if chart_result is not None:
            chart, _ = chart_result
            st.altair_chart(chart, width="stretch", theme=None)
        else:
            st.info("这段时间没有可绘制的数值，可查看「明细数据」。")
        st.caption("各月结果和相邻月份的变动见「明细数据」。")
        period_factors = getattr(response, "sales_period_factors", None)
        if period_factors:
            st.subheader("首月至末月的订单量与客单价贡献")
            st.altair_chart(factor_contribution_chart(period_factors), width="stretch", theme=None)
            st.caption("以首月客单价计算订单量贡献，销售额变动的其余部分计入客单价贡献。")
        return
    if not details:
        if not response.rows:
            st.info("本次没有可展示的结果，请查看左侧的分析状态。")
            return
        label = resolve_metric(response.metric)["label"]
        if response.period:
            st.caption(" · ".join(response.period))
        if len(response.rows) == 1:
            row = response.rows[0]
            heading = label if row.label == "全部" else f"{label} · {row.label}"
            value = row.value if row.value == "不可计算" else f"{Decimal(row.value):,} {unit}"
            with st.container(key="bi_summary"):
                st.metric(heading, value)
            return
        chart_result = query_results_chart(response.rows, unit)
        if chart_result:
            chart, calendar_axis = chart_result
            st.subheader(f"{label}趋势" if calendar_axis else f"{label}分组结果")
            st.altair_chart(chart, width="stretch", theme=None)
            if not calendar_axis and len(response.rows) > 10:
                st.caption("图表显示前 10 个可计算分组，完整结果见「明细数据」。")
        else:
            st.info("本次查询的数值不可计算，口径和分组可在其他标签查看。")
        return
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
            st.subheader(f"各{DIMENSION_LABELS[selected]}销售额贡献")
            st.altair_chart(contribution_chart(dimensions[selected]), width="stretch", theme=None)
            st.caption("按变动幅度列前 3 项，负值表示拖累。")
    with chart_panel.container():
        st.subheader("商品销售额对比" if response.metric == "sales" else "两期对比")
        st.altair_chart(comparison_chart(details, unit), width="stretch", theme=None)
    if details["factors"]:
        st.subheader("订单量与客单价贡献")
        st.altair_chart(factor_contribution_chart(details["factors"]), width="stretch", theme=None)
        st.caption("以销售额变动金额（BRL）衡量，负值表示拖累，正值表示拉动。")
    st.caption(resolve_metric(response.metric)["definition"])


def _render_advice(response: AgentResponse, actions, sources) -> None:
    with actions:
        if response.evidence:
            st.caption("以下是运营手册中的试点建议，效果需结合实际数据验证。")
        for number, card in enumerate(response.advice, start=1):
            st.subheader(card.title)
            st.markdown("\n".join(f"{step_number}. {step}" for step_number, step in enumerate(card.steps, start=1)))
            st.markdown(f"**如何验证**　{card.measure}")
            st.caption(f"依据 [{number}]")
    with sources:
        for number, card in enumerate(response.advice, start=1):
            with st.expander(f"[{number}] {card.title}", expanded=number == 1):
                st.caption(f"{card.source} · {card.id}")
                st.write(card.use_when)
        st.caption(f"追踪编号 {response.trace_id}")


def _render_results(response: AgentResponse | None) -> None:
    labels = ["结果与图表", "明细数据", "口径与 SQL"]
    advice = getattr(response, "advice", None)
    if advice and not response.evidence:
        _render_advice(response, *st.tabs(["执行建议", "知识依据"]))
        return
    if advice:
        labels.extend(["执行建议", "知识依据"])
    charts, details, evidence, *advice_tabs = st.tabs(labels)
    if response is None:
        charts.info("提交问题或运行一个功能示例后，这里会显示指标和图表。")
        details.info("分析完成后，按月份、州或品类查看实际查到的数据。")
        evidence.info("执行查询后，在这里查看指标定义、SQL 和查询参数。")
        return
    with charts:
        if getattr(response, "is_explanation", False):
            st.subheader("统计口径与可靠性")
            st.markdown(response.message)
        elif response.status == "clarify":
            st.info(response.message)
        elif response.status == "error":
            st.error(response.message)
        else:
            _render_charts(response)
        if response.scope_note:
            st.info(response.scope_note)
    with details:
        if response.rows or response.analysis:
            _render_details(response)
        else:
            st.info("本次没有可展示的数据明细。")
    with evidence:
        render_query_evidence(response)
    if advice_tabs:
        _render_advice(response, *advice_tabs)


def _record(history, config, question, model, *, source, planned_question=None, reference=None):
    submitted_question = planned_question or question
    with st.spinner("正在分析数据"):
        response = run_agent(
            submitted_question, model=model, db_path=config.db_path, trace_path=config.trace_path, reference=reference,
        )
    history.append((question, response, source, submitted_question))
    del history[:-10]


def _fill_question(question: str) -> None:
    st.session_state.bi_question = question


def _render_test_controls(config, history, default_example: str) -> None:
    mode = DEMO_MODE
    if config.api_key:
        mode = st.radio("测试方式", [LIVE_MODE, DEMO_MODE], key="bi_test_mode", horizontal=True)
    else:
        st.caption("当前可运行功能演示。配置 DeepSeek 密钥后可自由提问。")
    if mode == DEMO_MODE:
        example = st.radio(
            "选择要测试的功能", list(EXAMPLES), index=list(EXAMPLES).index(default_example),
            key="demo_example", horizontal=True,
        )
        question, plan = EXAMPLES[example]
        st.caption(question)
        if st.button("运行功能示例", type="primary", key="run_demo"):
            responses = [plan, {"source_ids": []}] if plan["intent"] == "advise" else [plan]
            _record(history, config, question, FakeModel(responses), source=DEMO_SOURCE)
            st.rerun()
        return

    st.caption("可查数、看整体趋势或问统计口径，也可询问销售增长建议。查数时可指定月份、州或品类。")
    question = st.text_area(
        "输入业务问题", key="bi_question", max_chars=2000,
        placeholder="例如：2017 年 12 月商品销售额为什么下降？", height=85,
    )
    last = history[-1] if history else None
    is_followup = last and len(last) >= 3 and last[1].status == "clarify" and last[2] == LIVE_SOURCE
    include_previous = is_followup and st.checkbox(
        "作为上一题的补充", value=True, key=f"followup_{last[1].trace_id}",
    )
    submit, sample = st.columns(2, gap="small")
    sample.button(
        "填入示例", key="fill_example", on_click=_fill_question,
        args=(EXAMPLES[default_example][0],),
    )
    if not submit.button("提交分析", type="primary", key="run_question", disabled=not question.strip()):
        return
    try:
        model = DeepSeekModel(config)
    except ModelError as error:
        st.error(str(error))
        return
    planned_question = question
    if include_previous:
        previous_question = last[3] if len(last) > 3 else last[0]
        prefix = "" if previous_question != last[0] else "原问题："
        planned_question = f"{prefix}{previous_question}\n补充信息：{question}"
    reference = None
    if history:
        selected = st.session_state.get(f"record_{last[1].trace_id}", len(history) - 1)
        candidates = [history[selected], *reversed(history)]
        reference = next((
            result for _, result, *_ in candidates if result.status == "ok" and result.metric
            and result.evidence and not getattr(result, "is_explanation", False)
        ), None)
    _record(history, config, question, model, source=LIVE_SOURCE, planned_question=planned_question, reference=reference)
    st.rerun()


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
        if not history and not config.api_key:
            question, plan = EXAMPLES[DEFAULT_EXAMPLE]
            _record(history, config, question, FakeModel([plan]), source=DEMO_SOURCE)

    with st.container(key="bi_workspace"):
        left, right = st.columns([0.9, 1.4], gap="medium")
        with left, st.container(border=True, key="bi_dialog"):
            st.subheader("分析对话")
            _render_test_controls(config, history, default_example)
            selected = len(history) - 1
            if len(history) > 1:
                selected = st.selectbox(
                    "分析记录", range(len(history) - 1, -1, -1),
                    format_func=lambda index: f"{index + 1}. {history[index][0]}",
                    key=f"record_{history[-1][1].trace_id}",
                )
            response = None
            if history:
                question, response, *sources = history[selected]
                _render_dialog(question, response, sources[0] if sources else None)

        with right, st.container(border=True, key="bi_results"):
            _render_results(response)


render_chat_interface()
