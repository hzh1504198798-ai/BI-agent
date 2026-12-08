import re

from bi_agent.metrics import available_metrics, retrieve_context
from bi_agent.state import AgentResponse


METHOD_QUESTION = re.compile(
    r"统计口径|数据来源|可靠性|(?:数据|结果|数字).{0,8}(?:可靠|可信吗|可信度)|对账|"
    r"(?:怎么|如何|怎样)(?:进行|做)?(?:统计|计算|汇总)|(?:是如何|是怎么)算的|怎么算|怎么来的|从哪来"
)
RESULT_REFERENCE = re.compile(r"上[一个]|上次|刚才|刚刚|上面|前面|这[份张条个项批些笔]|该(?:数据|结果|报告|指标)|总的数据")
EXPLICIT_MONTH = re.compile(r"\d{4}\s*(?:年|[-/])|\d{1,2}\s*月")


def explain_statistics(question: str, profile: dict, reference: AgentResponse | None) -> tuple[str, AgentResponse | None]:
    metrics = available_metrics(profile)
    named = retrieve_context(question, fallback=False, profile=profile)
    imported = profile.get("source_type") == "uploaded_orders"
    lines = []
    if (
        reference and reference.status == "ok" and reference.metric in metrics and reference.period
        and reference.evidence and RESULT_REFERENCE.search(question)
        and not EXPLICIT_MONTH.search(question)
        and (not named or set(named) == {reference.metric})
    ):
        metric = metrics[reference.metric]
        start, end = reference.period
        period = start if start == end else f"{start} 至 {end}"
        if reference.analysis:
            period = f"对比 {start} 与 {end} 两期"
        states = sorted({query.params[2] for query in reference.evidence if len(query.params) == 3 and "AND state = ?" in query.sql})
        region_label = "地区" if imported else "客户州"
        scope = f"，{region_label} {'、'.join(states)}" if states else ""
        lines.append(f"**引用的分析记录**　{metric['label']}，{period}{scope}。查询 SQL 和参数见「口径与 SQL」。")
        entries = {reference.metric: metric}
    else:
        reference = None
        entries = named or metrics
    lines.append("**统计口径**\n\n" + "\n".join(f"- **{item['label']}**　{item['definition']}" for item in entries.values()))
    months = sorted(profile["complete_months"])
    coverage = f"可分析月份为 {months[0]} 至 {months[-1]}。" if months else "当前没有完整的可分析月份。"
    source = (
        "使用本次导入的订单 CSV。导入时检查日期、金额和订单编号。统计只覆盖文件提供的记录。"
        if imported else
        "使用 Olist 电商历史快照。导入时检查表间关联，并将订单级和商品明细级的有效订单数与商品销售额做对账。"
    )
    lines.append(f"**数据来源与校验**　{source}{coverage}")
    raw_orders = profile.get("row_counts", {}).get("orders")
    eligible = profile.get("eligible_orders")
    if imported:
        lines.append(f"CSV 共纳入 {eligible:,} 单，源记录覆盖 {profile['source_start'][:10]} 至 {profile['source_end'][:10]}。")
    elif raw_orders is not None and eligible is not None:
        lines.append(f"导入摘要记录原始订单 {raw_orders:,} 笔，其中按有效订单口径核对 {eligible:,} 笔。该摘要覆盖原始快照，具体问题的范围以查询参数为准。")
    lines.append("**可靠性边界**　历史数据可用于按口径复核结果。缺失交易或支付记录会影响覆盖，促销、流量和库存等原因需要用相应业务数据验证。")
    return "\n\n".join(lines), reference
