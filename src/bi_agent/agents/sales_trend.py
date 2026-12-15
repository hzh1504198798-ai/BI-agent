"""整体月销售趋势的取数约定与基于订单量、客单价的解释。"""

import re
from decimal import Decimal

from bi_agent.analysis import decompose_order_value
from bi_agent.memory import detect_terms
from bi_agent.state import QueryResult, shift_month
from bi_agent.tools.analytics import MONTH, fmt, fmt_percent


TREND = re.compile(r"趋势|走势|折线|逐月|按月|每月|各月|月度变化")
BREAKDOWN = re.compile(
    r"贡献|归因|拉动|拖累|驱动|占比|排名|分组|拆分|(?:按|分|各|哪些|不同|每个)(?:个|种)?"
    r"(?:品类|类目|商品|产品|地区|州|省份|城市|渠道|门店|卖家)"
)
OTHER_PERIOD = re.compile(r"(?:按|每|逐|分)(?:日|天|周|季|年)|日度|周度|季度|年度")

MONTHLY_SHAPE = (
    "- MONTHLY SALES TREND: one row per calendar month, ordered by month. Return only "
    "the YYYY-MM bucket AS month and the requested sales sum AS sales. If an order identifier "
    "exists, also return COUNT(DISTINCT order_id) AS order_count using the actual qualified column. "
    "Use purchase dates, include the full date range through the end of the last requested month "
    "and preserve the confirmed filters. "
    "Do not group by category or any other dimension, even for why/how questions. "
    "Use only tables needed for the measure, date and requested filters. Do not exclude sales "
    "with missing categories. Do not multiply an order total by quantity again.\n"
)


def monthly_sales_requested(question: str) -> bool:
    terms = detect_terms(question)
    return (
        "销售额" in terms
        and set(terms) <= {"销售额", "订单量"}
        and bool(TREND.search(question))
        and not BREAKDOWN.search(question)
        and not OTHER_PERIOD.search(question)
    )


def check_monthly_rows(columns, rows, truncated: bool) -> str:
    """防止按品类返回的行或截断结果被误当作完整月销售额。"""
    if not rows:
        return ""
    if truncated:
        return "月份结果已截断，请缩小查询范围。"
    if len(columns) not in (2, 3) or (len(columns) == 3 and columns[2] != "order_count"):
        return "请只返回月份 month、销售额 sales 和可选的去重订单量 order_count。"
    months = [row[0] for row in rows]
    if any(not MONTH.fullmatch(str(month)) for month in months) or len(set(months)) != len(months):
        return "请按月份 YYYY-MM 汇总，每个月只返回一行，不要按品类分组。"
    if any(not isinstance(row[1], (int, float)) for row in rows):
        return "每个月份的第二列应为数值型销售额。"
    if len(columns) == 3 and any(row[2] is not None and not isinstance(row[2], int) for row in rows):
        return "请按月份统计去重订单量，无法计算时只返回月份和销售额。"
    return ""


def explain_sales_change(result: QueryResult, *, suggest: bool) -> str:
    """对实际相邻月份中最大回落（无回落时取最大变动）做量价拆解。"""
    rows = sorted(result.rows)
    pairs = [(a, b) for a, b in zip(rows, rows[1:]) if shift_month(a[0], 1) == b[0]]
    if not pairs:
        return "缺少连续月份，无法比较月度变化。请补充相邻月份的数据。"
    before, after = min(pairs, key=lambda pair: pair[1][1] - pair[0][1])
    if after[1] >= before[1]:
        before, after = max(pairs, key=lambda pair: pair[1][1] - pair[0][1])
    change = after[1] - before[1]
    if not change:
        return "可比的相邻月份销售额持平。" + ("建议检查订单量和客单价是否反向变化。" if suggest else "")
    direction = "下降" if change < 0 else "增加"
    rate = f"（{fmt_percent(change * 100 / before[1])}）" if before[1] > 0 else ""
    focus = f"{before[0]} 到 {after[0]}"
    if len(rows) == 2:
        lines = ["**销售额环比拆解**　"]
    else:
        heading = "最大回落" if change < 0 else "最大增长（按金额）"
        lines = [f"**{heading}**　{focus}，销售额{direction} {fmt(abs(change))}{rate}。"]
    if len(result.columns) == 3 and result.columns[-1] == "order_count" and all(
        isinstance(row[-1], int) and row[-1] > 0 for row in (before, after)
    ):
        old, new = Decimal(str(before[1])), Decimal(str(after[1]))
        n0, n1 = before[-1], after[-1]
        factors = decompose_order_value(old, n0, new, n1)
        volume, value = factors["order_count"], factors["order_value"]
        main = "订单量" if abs(volume) >= abs(value) else "客单价"
        driver = f"其中，{main}变化的影响更大。" if abs(volume) != abs(value) else ""
        lines.append(
            f"{driver}订单量从 {n0:,} 单变为 {n1:,} 单，客单价从 {fmt(old / n0)} 变为 {fmt(new / n1)}。"
            f"按上月客单价计算，订单量变化影响 {volume:+,.2f}，客单价变化影响 {value:+,.2f}。"
        )
        if change < 0 and rows[-1][1] > after[1]:
            latest = rows[-1]
            lines.append(f"到 {latest[0]}，销售额比 {after[0]} 回升了 {fmt(latest[1] - after[1])}。")
        if main == "订单量":
            action = "先按周核对有效订单量，再补充同期访客和下单转化数据。若流量稳定而转化下降，可小范围试改商品页，保留对照组比较转化率与销售额。"
        else:
            action = "先对比两个月的每单件数和实际成交单价，再小范围测试组合销售，同时跟踪客单价、销售额和毛利。"
    else:
        lines.append("只有月度销售额，无法区分订单量和客单价的影响。")
        action = "先按相同口径补查两个月的去重订单量，用销售额除以订单量核对客单价，再决定改善方向。"
    lines.append("仅凭这组数据无法判断是否由促销、流量或季节因素引起。")
    if suggest:
        lines.append(f"\n\n**改善建议**　针对 {focus} 的变化，{action}")
    return "".join(lines)
