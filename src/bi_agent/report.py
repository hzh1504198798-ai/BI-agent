from decimal import Decimal, ROUND_HALF_UP

from bi_agent.analysis import compare_periods, decompose_order_value
from bi_agent.metrics import format_money, resolve_metric, result_value
from bi_agent.state import AgentResponse, MonthlyChange, shift_month


def _format_percent(percent: Decimal | None) -> str | None:
    return f"{percent.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}" if percent is not None else None


def _sales_factors(previous: dict | None, current: dict | None) -> dict[str, str] | None:
    if not previous or not current:
        return None
    factors = decompose_order_value(
        previous["sales_cents"], previous["order_count"], current["sales_cents"], current["order_count"],
    )
    if factors is None:
        return None
    # Assign the rounding remainder to order value so the displayed contributions add to the cent.
    volume_cents = factors["order_count"].quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    value_cents = current["sales_cents"] - previous["sales_cents"] - volume_cents
    return {"order_count": format_money(volume_cents), "order_value": format_money(value_cents)}


def _describe_factors(factors: dict[str, str] | None, currency: str) -> str:
    if factors is None:
        return "有月份缺少有效订单，无法拆出客单价贡献。"
    volume = Decimal(factors["order_count"])
    value = Decimal(factors["order_value"])
    return f"订单量贡献 {volume:+,.2f} {currency}，客单价贡献 {value:+,.2f} {currency}。"


def _summarize_sales_drivers(rows: list[MonthlyChange], period_factors: dict[str, str] | None, currency: str) -> str:
    lines = [f"- **首月至末月（{rows[0].month} → {rows[-1].month}）**　{_describe_factors(period_factors, currency)}"]
    months = [(previous, current) for previous, current in zip(rows, rows[1:]) if current.delta is not None]
    if len(rows) > 2 and months:
        highest = max(months, key=lambda pair: Decimal(pair[1].delta))
        lowest = min(months, key=lambda pair: Decimal(pair[1].delta))
        for label, (previous, current), direction in (("上涨", highest, 1), ("下跌", lowest, -1)):
            delta = Decimal(current.delta)
            if delta * direction > 0:
                lines.append(
                    f"- **最大环比{label}（{previous.month} → {current.month}）**　"
                    f"销售额 {delta:+,.2f} {currency}。{_describe_factors(current.factors, currency)}"
                )
    return (
        "**销售额量价归因**\n\n" + "\n".join(lines)
        + "\n\n环比涨跌按金额选取。促销、流量或库存等业务原因需要结合对应记录验证。"
    )


def render_monthly_report(
    metric: str, months: list[str], records: list[dict], *, explain_sales: bool = False, overview: bool = False,
    currency: str = "BRL", snapshot_label: str = "历史快照全期",
) -> tuple[str, list[MonthlyChange], dict[str, str] | None]:
    records_by_month = {record["label"]: record for record in records}
    values = {month: result_value(metric, record) for month, record in records_by_month.items()}
    no_orders = 0 if metric in {"sales", "orders"} else None
    render = str if metric == "orders" else format_money
    unit = "单" if metric == "orders" else currency
    rows = []
    lines = []
    previous = None
    previous_record = None
    for month in months:
        if rows and shift_month(rows[-1].month, 1) != month:
            previous = previous_record = None
        value = values.get(month, no_orders)
        shown = render(value) if value is not None else "不可计算"
        delta = percent = None
        line = f"- **{month}**　{shown}"
        if value is not None:
            line = f"- **{month}**　{Decimal(shown):,} {unit}"
        if previous is not None and value is not None:
            change = compare_periods(previous, value)
            delta = render(change["delta"])
            percent = _format_percent(change["percent"])
            ratio = f"{Decimal(percent):+.2f}%" if percent is not None else "上月为零，比例不可计算"
            line += f"，较上月 {Decimal(delta):+,} {unit}（{ratio}）"
        elif rows:
            line += "，缺少可比数值"
        if explain_sales:
            record = records_by_month.get(month)
            count = record["order_count"] if record else 0
            aov = format_money(Decimal(record["sales_cents"]) / count) if count else None
            rows.append(MonthlyChange(month, shown, delta, percent, count, aov, _sales_factors(previous_record, record)))
            previous_record = record
        else:
            rows.append(MonthlyChange(month, shown, delta, percent))
        lines.append(line)
        previous = value
    overview_lead = ""
    if overview:
        count = sum(record["order_count"] for record in records)
        sales = sum(record["sales_cents"] for record in records)
        amount = f"{Decimal(format_money(sales)):,.2f}"
        aov = format_money(Decimal(sales) / count)
        overview_lead = (
            f"按{snapshot_label}（{months[0]} 至 {months[-1]}）汇总。"
            f"商品销售额 **{amount} {currency}**，有效订单 **{count:,} 单**，客单价 **{aov} {currency}**。\n\n"
        )
    summary = overview_lead + f"**{resolve_metric(metric)['label']}逐月变化**\n\n" + "\n".join(lines)
    if metric == "sales" and len(rows) > 6:
        amounts = {row.month: Decimal(row.value) for row in rows}
        highest = max(amounts, key=amounts.__getitem__)
        lowest = min(amounts, key=amounts.__getitem__)
        first, last = rows[0].month, rows[-1].month
        change = _format_percent(compare_periods(amounts[first], amounts[last])["percent"])
        ends = f"首月 {amounts[first]:,.2f} {currency}，末月 {amounts[last]:,.2f} {currency}"
        if change is not None:
            ends += f"，末月较首月 {Decimal(change):+.2f}%"
        lead = overview_lead or (
            f"**{first} 至 {last}**共 {len(rows)} 个月，累计销售额 {sum(amounts.values()):,.2f} {currency}。\n\n"
        )
        summary = (
            lead + f"{ends}。\n\n"
            f"{highest} 为最高月（{amounts[highest]:,.2f} {currency}），"
            f"{lowest} 为最低月（{amounts[lowest]:,.2f} {currency}）。逐月金额和环比见「明细数据」。"
        )
    period_factors = None
    if explain_sales:
        period_factors = _sales_factors(records_by_month.get(months[0]), records_by_month.get(months[-1]))
        summary += "\n\n" + _summarize_sales_drivers(rows, period_factors, currency)
    return summary, rows, period_factors


def render_report(
    metric: str, previous: dict, current: dict, dimensions: dict[str, list[dict]], *, currency: str = "BRL", region_label: str = "州",
) -> tuple[str, dict]:
    old = result_value(metric, previous)
    new = result_value(metric, current)
    render = str if metric == "orders" else format_money
    change = compare_periods(old, new)
    percentage = _format_percent(change["percent"])
    factors = _sales_factors(previous, current) if metric == "sales" else None
    analysis = {
        "previous_month": previous["month"], "current_month": current["month"],
        "previous": render(old), "current": render(new), "delta": render(change["delta"]),
        "percent": percentage, "dimensions": dimensions,
        "factors": factors,
    }
    message = (
        f"{previous['month']} → {current['month']} · {resolve_metric(metric)['label']} "
        f"{analysis['previous']} → {analysis['current']} · 变化 {analysis['delta']}"
    )
    if percentage is not None:
        message += f"（{percentage}%）"
    else:
        message += "（上期为零，变化比例不可计算）"
    if analysis["factors"]:
        volume = analysis["factors"]["order_count"]
        value = analysis["factors"]["order_value"]
        message += f"。订单量贡献 {volume} {currency}，客单价贡献 {value} {currency}"
    for name, rows in dimensions.items():
        if rows and rows[0]["delta_cents"] < 0:
            group = rows[0]
            label = region_label if name == "state" else "品类"
            message += f"。{label}主要拖累项 {group['label']}（{format_money(group['delta_cents'])} {currency}）"
    return message, analysis


def build_chart_data(response: AgentResponse) -> list[dict]:
    if not response.analysis:
        return []
    analysis = response.analysis
    charts = [{
        "title": "Period comparison",
        "labels": [analysis["previous_month"], analysis["current_month"]],
        "values": [float(analysis["previous"]), float(analysis["current"])],
    }]
    for dimension, rows in analysis["dimensions"].items():
        top = sorted(rows, key=lambda row: (-abs(row["delta_cents"]), row["label"]))[:8]
        if top:
            charts.append({
                "title": f"{dimension.capitalize()} contribution ({response.currency})",
                "labels": ["Unknown" if row["label"] == "未知" else row["label"] for row in top],
                "values": [row["delta_cents"] / 100 for row in top],
            })
    return charts


def render_chart(chart: dict):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 3), layout="constrained")
    axes = figure.subplots()
    positions = list(range(len(chart["labels"])))
    axes.bar(positions, chart["values"], color=["#a8383a" if value < 0 else "#136f63" for value in chart["values"]])
    axes.set_xticks(positions, chart["labels"], rotation=25 if len(positions) > 4 else 0, ha="right")
    axes.axhline(0, color="#374151", linewidth=0.7)
    axes.set_title(chart["title"], loc="left")
    return figure
