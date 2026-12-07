from decimal import Decimal

import altair as alt


TOTAL = "#5279ec"
NEGATIVE = "#cf5266"
POSITIVE = "#217d63"
FONT = "Inter, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"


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
    if analysis["factors"]:
        rows = sales_waterfall_values(analysis)
        tooltip = alt.Tooltip("amount:Q", title=unit, format="+,.2f")
    else:
        rows = [
            {
                "label": analysis[f"{period}_month"], "low": 0,
                "high": float(analysis[period]), "amount": float(analysis[period]), "kind": "total",
            }
            for period in ("previous", "current")
        ]
        tooltip = alt.Tooltip("amount:Q", title=unit, format=",.0f" if unit == "单" else ",.2f")
    for row in rows:
        row["color"] = TOTAL if row["kind"] == "total" else NEGATIVE if row["amount"] < 0 else POSITIVE
    chart = (
        alt.Chart(alt.Data(values=rows))
        .mark_bar(size=40, cornerRadius=3)
        .encode(
            x=alt.X("label:N", sort=[row["label"] for row in rows], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("low:Q", title=unit, axis=alt.Axis(format="~s", tickCount=4)),
            y2="high:Q",
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[alt.Tooltip("label:N", title="项目"), tooltip],
        )
        .properties(height=200)
    )
    return _style(chart)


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
    padding = max(max(abs(amount) for amount in amounts) * 0.5, 1)
    chart = (
        alt.Chart(alt.Data(values=values))
        .encode(
            y=alt.Y("label:N", title=None, sort=[row["label"] for row in values], axis=alt.Axis(labelLimit=100)),
            x=alt.X(
                "amount:Q", title="BRL", scale=alt.Scale(domain=[min(0, *amounts) - padding, max(0, *amounts) + padding]),
                axis=alt.Axis(format="~s", tickCount=4),
            ),
            tooltip=[alt.Tooltip("label:N", title="分组"), alt.Tooltip("display:N", title="变动（BRL）")],
        )
    )
    bars = chart.mark_bar(size=21, cornerRadius=3).encode(
        color=alt.condition("datum.amount < 0", alt.value(NEGATIVE), alt.value(POSITIVE)),
    )
    left = chart.transform_filter("datum.amount < 0").mark_text(
        align="right", dx=-5, font=FONT, fontSize=11, color="#263451",
    ).encode(text="display:N")
    right = chart.transform_filter("datum.amount >= 0").mark_text(
        align="left", dx=5, font=FONT, fontSize=11, color="#263451",
    ).encode(text="display:N")
    return _style(alt.layer(bars, left, right).properties(height=200))
