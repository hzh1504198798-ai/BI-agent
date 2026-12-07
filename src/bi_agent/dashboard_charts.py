import re
from decimal import Decimal

import altair as alt

from bi_agent.state import ReportRow


TOTAL = "#5279ec"
NEGATIVE = "#cf5266"
POSITIVE = "#217d63"
FONT = "Inter, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"
CURRENCY_TICKS = "abs(datum.value) >= 10000 ? format(datum.value / 10000, '~g') + '万' : format(datum.value, ',.0f')"


def sales_waterfall_values(analysis: dict) -> list[dict]:
    previous = Decimal(analysis["previous"])
    current = Decimal(analysis["current"])
    volume = Decimal(analysis["factors"]["order_count"])
    value = Decimal(analysis["factors"]["order_value"])
    intermediate = previous + volume
    bars = [
        (analysis["previous_month"], Decimal(0), previous, previous, "total"),
        ("订单量", previous, intermediate, volume, "change"),
        ("客单价", intermediate, current, value, "change"),
        (analysis["current_month"], Decimal(0), current, current, "total"),
    ]
    return [
        {
            "label": label, "start": float(start), "end": float(end),
            "low": float(min(start, end)), "high": float(max(start, end)),
            "amount": float(amount), "kind": kind,
        }
        for label, start, end, amount, kind in bars
    ]


def _style(chart):
    return (
        chart.configure_view(stroke=None)
        .configure_axis(
            labelColor="#475569", titleColor="#475569", gridColor="#e8edf7",
            labelFont=FONT, titleFont=FONT, labelFontSize=12,
            domainColor="#cbd5e1", tickColor="#cbd5e1",
        )
    )


def comparison_chart(analysis: dict, unit: str):
    is_waterfall = bool(analysis["factors"])
    if is_waterfall:
        rows = sales_waterfall_values(analysis)
    else:
        rows = [
            {
                "label": analysis[f"{period}_month"], "low": 0,
                "high": float(analysis[period]), "amount": float(analysis[period]), "kind": "total",
            }
            for period in ("previous", "current")
        ]
    total_format = ",.0f" if unit == "单" else ",.2f"
    for index, row in enumerate(rows):
        if row["kind"] == "total":
            row["color"] = TOTAL
            row["display"] = format(row["amount"], total_format)
        else:
            row["color"] = NEGATIVE if row["amount"] < 0 else POSITIVE
            row["display"] = format(row["amount"], "+,.2f")
        row["next_label"] = rows[index + 1]["label"] if index + 1 < len(rows) else None
    x = alt.X("label:N", sort=[row["label"] for row in rows], title=None, axis=alt.Axis(labelAngle=0))
    scale = alt.Scale(domain=[0, max(1, *(row["high"] for row in rows)) * 1.16], nice=False)
    ticks = alt.Axis(labelExpr=CURRENCY_TICKS, tickCount=4) if unit == "BRL" else alt.Axis(format=",.0f", tickCount=4)
    source = alt.Chart(alt.Data(values=rows)).encode(x=x)
    bars = (
        source
        .mark_bar(size=40, cornerRadius=3)
        .encode(
            y=alt.Y("low:Q", title=unit, scale=scale, axis=ticks),
            y2="high:Q",
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[alt.Tooltip("label:N", title="项目"), alt.Tooltip("display:N", title=unit)],
        )
    )
    labels = source.mark_text(
        dy=-8, font=FONT, fontSize=10, fontWeight=600, color="#263451",
    ).encode(y=alt.Y("high:Q", title=unit, scale=scale, axis=ticks), text="display:N")
    if is_waterfall:
        connections = (
            source.transform_filter("datum.next_label != null")
            .mark_rule(color="#75849e", strokeDash=[4, 3], strokeWidth=1)
            .encode(
                x2="next_label:N",
                y=alt.Y("end:Q", title=unit, scale=scale, axis=ticks),
            )
        )
        return _style(alt.layer(connections, bars, labels).properties(height=210))
    return _style(alt.layer(bars, labels).properties(height=210))


def contribution_chart(rows: list[dict]):
    ranked = sorted(rows, key=lambda row: (-abs(row["delta_cents"]), row["label"]))[:3]
    values = [
        {
            "label": row["label"], "amount": row["delta_cents"] / 100,
            "display": f"{Decimal(row['delta_cents']) / 100:+,.2f}",
        }
        for row in ranked
    ]
    amounts = [row["amount"] for row in values]
    minimum, maximum = min(0, *amounts), max(0, *amounts)
    span = max(maximum - minimum, 1)
    left_margin = span * (0.48 if minimum < 0 else 0.07)
    right_margin = span * (0.48 if max(amounts) >= 0 else 0.07)
    scale = alt.Scale(domain=[minimum - left_margin, maximum + right_margin], nice=False)
    ticks = alt.Axis(labelExpr=CURRENCY_TICKS, tickCount=4)
    chart = (
        alt.Chart(alt.Data(values=values))
        .encode(
            y=alt.Y("label:N", title=None, sort=[row["label"] for row in values], axis=alt.Axis(labelLimit=100)),
            x=alt.X(
                "amount:Q", title="变动（BRL）", scale=scale, axis=ticks,
            ),
            tooltip=[alt.Tooltip("label:N", title="分组"), alt.Tooltip("display:N", title="变动（BRL）")],
        )
    )
    bars = chart.mark_bar(size=21, cornerRadius=3).encode(
        x2=alt.X2Datum(0),
        color=alt.condition("datum.amount < 0", alt.value(NEGATIVE), alt.value(POSITIVE)),
    )
    baseline = alt.Chart(alt.Data(values=[{}])).mark_rule(color="#64748b").encode(
        x=alt.XDatum(0, type="quantitative", title="变动（BRL）", scale=scale, axis=ticks),
    )
    left = chart.transform_filter("datum.amount < 0").mark_text(
        align="right", dx=-5, font=FONT, fontSize=11, color="#263451",
    ).encode(text="display:N")
    right = chart.transform_filter("datum.amount >= 0").mark_text(
        align="left", dx=5, font=FONT, fontSize=11, color="#263451",
    ).encode(text="display:N")
    return _style(alt.layer(bars, baseline, left, right).properties(height=210))


def query_results_chart(rows: list[ReportRow], unit: str):
    values = [
        {"label": row.label, "amount": float(Decimal(row.value))}
        for row in rows if row.value != "不可计算"
    ]
    if not values:
        return None
    calendar_axis = all(re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", row["label"]) for row in values)
    values = values if calendar_axis else values[:10]
    labels = [row["label"] for row in values]
    source = alt.Chart(alt.Data(values=values)).encode(
        tooltip=[
            alt.Tooltip("label:N", title="分组"),
            alt.Tooltip("amount:Q", title=unit, format=",.0f" if unit == "单" else ",.2f"),
        ]
    )
    if calendar_axis:
        chart = source.mark_line(color=TOTAL, point=True).encode(
            x=alt.X("label:O", title=None, sort=labels, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("amount:Q", title=unit, axis=alt.Axis(format="~s")),
        )
    else:
        chart = source.mark_bar(color=TOTAL, size=17, cornerRadius=3).encode(
            y=alt.Y("label:N", title=None, sort=labels, axis=alt.Axis(labelLimit=170)),
            x=alt.X("amount:Q", title=unit, axis=alt.Axis(format="~s")),
        )
    return _style(chart.properties(height=200 if calendar_axis else max(150, len(values) * 26))), calendar_axis
