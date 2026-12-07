from decimal import Decimal, ROUND_HALF_UP

from bi_agent.analysis import compare_periods, decompose_order_value
from bi_agent.metrics import format_money, resolve_metric, result_value
from bi_agent.state import AgentResponse


def render_report(metric: str, previous: dict, current: dict, dimensions: dict[str, list[dict]]) -> tuple[str, dict]:
    old = result_value(metric, previous)
    new = result_value(metric, current)
    render = str if metric == "orders" else format_money
    change = compare_periods(old, new)
    percent = change["percent"]
    percentage = f"{percent.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}" if percent is not None else None
    factors = None
    if metric == "sales":
        factors = decompose_order_value(
            previous["sales_cents"], previous["order_count"], current["sales_cents"], current["order_count"],
        )
    analysis = {
        "previous_month": previous["month"], "current_month": current["month"],
        "previous": render(old), "current": render(new), "delta": render(change["delta"]),
        "percent": percentage, "dimensions": dimensions,
        "factors": {name: format_money(value) for name, value in factors.items()} if factors else None,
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
        message += f"。订单量贡献 {volume} BRL，客单价贡献 {value} BRL"
    for name, rows in dimensions.items():
        if rows and rows[0]["delta_cents"] < 0:
            group = rows[0]
            label = "州" if name == "state" else "品类"
            message += f"。{label}主要拖累项 {group['label']}（{format_money(group['delta_cents'])} BRL）"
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
                "title": f"{dimension.capitalize()} contribution (BRL)",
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
