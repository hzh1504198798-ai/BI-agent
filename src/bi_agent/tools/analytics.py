"""确定性统计与图表生成，适用于任意查询结果。

这一层不调用模型：给定同样的结果集，必然得到同样的结论与图，
因此可以被单元测试锁定，也能用来校验模型给出的数字。
"""

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from bi_agent.analysis import compare_periods
from bi_agent.state import shift_month

TOTAL = "#5279ec"
POSITIVE = "#217d63"
NEGATIVE = "#cf5266"
TEXT = "#17233c"
MUTED = "#52617b"
GRID = "#e8edf7"
FONT = "Inter, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"

MONTH = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")
DATE_LIKE = re.compile(r"\d{4}-\d{2}(?:-\d{2})?")
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")
MAX_CHART_POINTS = 24
MAX_TABLE_ROWS = 200
MEASURE_HINTS = (
    "amount", "total", "sum", "sales", "revenue", "cost", "budget", "salary",
    "employee_count", "headcount", "金额", "合计", "销售", "成本", "预算",
)
GROUP_LIST_REQUEST = re.compile(r"每[个类种家位]|分别|逐[个类项]|(?:^|[\s，、。！？])各")


@dataclass(frozen=True)
class AnalysisBundle:
    """分析结果包：画图之前，分析专员产出的全部内容。

    kind 决定前端如何展示，summary 是给人读的结论，
    rows/metrics 是一张可下载的明细与几个关键数字。
    """

    kind: str                                  # 结果形态：trend（趋势）｜attribution（归因）｜contribution（贡献）｜table（表格）
    summary: str
    columns: tuple[str, ...] = ()
    rows: tuple[tuple, ...] = ()
    metrics: dict[str, str] = field(default_factory=dict)
    verification: dict[str, bool] = field(default_factory=dict)
    chart_kind: str = ""
    chart_labels: tuple[str, ...] = ()
    chart_values: tuple[float, ...] = ()
    chart_title: str = ""
    measure: str = ""


# ------------------------------------------------------------ 数字与格式化


def fmt(value) -> str:
    """把数字格式化成稳定、好读的形式；传 None 表示「无法计算」。

    参数：
        value: 数字或 None。
    返回：
        带千分位、最多两位小数的字符串；None 返回「—」。
    """
    if value is None:
        return "不可计算"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # 空值（NaN）统一显示为「—」，避免把 NaN 印到结论里
        return "不可计算"
    rounded = round(number, 6)
    if rounded.is_integer():
        return f"{rounded:,.0f}"
    return f"{rounded:,.2f}"


def fmt_percent(value: float | None) -> str:
    if value is None:
        return "不可计算"
    return f"{round(float(value), 4):+.2f}%"


def to_frame(columns, rows) -> pd.DataFrame:
    """用查询结果构造数据表，避免 pandas 自己猜类型。

    参数：
        columns: 列名。
        rows: 行数据（元组序列）。
    返回：
        DataFrame；空结果时返回带列名的空表。
    """
    frame = pd.DataFrame(list(rows), columns=list(columns))
    for column in frame.columns:
        if frame[column].dtype == object:
            converted = pd.to_numeric(frame[column], errors="coerce")
            if converted.notna().sum() == frame[column].notna().sum() and converted.notna().any():
                frame[column] = converted
    return frame


def numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column]) and frame[column].notna().any()
    ]


def value_column(frame: pd.DataFrame) -> str | None:
    candidates = numeric_columns(frame)
    if not candidates:
        return None
    for column in candidates:
        lowered = str(column).casefold()
        if any(hint in lowered for hint in MEASURE_HINTS):
            return column
    return candidates[0]


def time_column(frame: pd.DataFrame) -> str | None:
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            continue
        values = frame[column].dropna().astype(str)
        if len(values) and values.str.match(MONTH).all():
            return column
    return None


def dimension_column(frame: pd.DataFrame, value_col: str | None, max_unique: int = 60) -> str | None:
    best = None
    for column in frame.columns:
        if column == value_col or pd.api.types.is_numeric_dtype(frame[column]):
            continue
        values = frame[column].dropna().astype(str)
        unique = values.unique()
        if 2 <= len(unique) <= max_unique and len(unique) <= len(values):
            if best is None or len(unique) < len(frame[best].dropna().unique()):
                best = column
    return best


# ------------------------------------------------------------ 数学计算


def compute_change(previous, current) -> dict:
    """计算百分比变化，并对「分母为零」给出诚实的结果。

    参数：
        previous: 上一期数值。
        current: 本期数值。
    返回：
        含 delta 与 percent 的字典；分母为 0 时 percent 为 None。
    """
    return compare_periods(previous, current)


def compare_contributions(previous: dict[str, float], current: dict[str, float]) -> list[dict]:
    """按分组对齐两期数据：某一期缺失的分组按 0 计算。

    参数：
        previous: 上一期 {分组: 数值}。
        current: 本期 {分组: 数值}。
    返回：
        按变动额升序排列的行列表，含 label/previous/current/delta/share。
    """
    labels = set(previous) | set(current)
    rows = []
    total_delta = sum(current.values()) - sum(previous.values())
    for label in labels:
        old = float(previous.get(label, 0) or 0)
        new = float(current.get(label, 0) or 0)
        delta = new - old
        rows.append(
            {
                "label": str(label),
                "previous": old,
                "current": new,
                "delta": delta,
                "share": (delta / total_delta) if total_delta else None,
            }
        )
    rows.sort(key=lambda row: (row["delta"], row["label"]))
    return rows


def build_trend(frame: pd.DataFrame, time_col: str, value_col: str) -> list[dict]:
    series = (
        frame[[time_col, value_col]]
        .dropna(subset=[time_col])
        .assign(**{time_col: lambda data: data[time_col].astype(str)})
        .sort_values(time_col)
    )
    grouped = series.groupby(time_col, as_index=False)[value_col].sum()
    points = []
    previous = None
    for _, row in grouped.iterrows():
        value = float(row[value_col])
        change = compute_change(previous, value) if previous is not None else {"delta": None, "percent": None}
        points.append(
            {
                "label": str(row[time_col]),
                "value": value,
                "delta": float(change["delta"]) if change["delta"] is not None else None,
                "percent": float(change["percent"]) if change["percent"] is not None else None,
            }
        )
        previous = value
    return points


# ------------------------------------------------------------ 数字校验


def verify_numbers(summary: str, allowed_values, *, labels=()) -> dict:
    """结论里出现的每个数字，都必须能追溯到某个算出来的值。

    这是防止模型编数字的最后一道检查：文本里出现、但结果集里
    找不到对应值的数字，会被列进 unmatched。

    参数：
        summary: 结论文本。
        allowed_values: 允许出现的数值集合。
        labels: 由结果集取得、在结论中用「」标记的分组标签。
    返回：
        含 checked/unmatched/ok 的校验结果。
    """
    allowed: list[float] = []
    for value in allowed_values:
        if value is None or isinstance(value, bool):
            continue
        try:
            allowed.append(float(value))
        except (TypeError, ValueError):
            continue
    stripped = summary
    for label in labels:
        stripped = stripped.replace(f"「{label}」", " ")
    stripped = DATE_LIKE.sub(" ", stripped)
    tokens = set(NUMBER.findall(stripped))

    def matches(token: str) -> bool:
        try:
            number = float(token.replace(",", ""))
        except ValueError:
            return False
        return any(round(number, 2) == round(value, 2) for value in allowed)

    unmatched = sorted(token for token in tokens if not matches(token))
    return {"checked": len(tokens), "unmatched": unmatched, "ok": not unmatched}


# ------------------------------------------------------------ 分析入口


MEASURE_LABELS = {
    "sales": "销售额", "sales_amount": "销售额", "revenue": "销售额", "gmv": "销售额",
    "amount": "金额", "total_amount": "金额", "total_sales": "销售额", "price": "价格",
    "orders": "订单数", "order_count": "订单数", "count": "数量", "n": "数量",
    "employee_count": "员工人数", "headcount": "员工人数",
    "quantity": "件数", "qty": "件数", "aov": "客单价", "avg_amount": "平均金额",
    "cost": "成本", "margin": "毛利", "profit": "利润", "budget": "预算",
    "payment": "支付金额", "payments": "支付金额", "total": "合计",
}


def measure_label(value_col: str) -> str:
    """把模型起的 SQL 别名翻译成中文报表里能看的指标名。

    通用展示层只翻译列名，电商技能另从 metrics.metric_catalog 获取业务定义。

    参数：
        value_col: 结果列名，例如 sales、total_amount。
    返回：
        中文指标名；无法识别时返回「数值」。
    """
    key = str(value_col).casefold().strip()
    if key in MEASURE_LABELS:
        return MEASURE_LABELS[key]
    for prefix in ("total_", "sum_", "avg_", "mean_", "max_", "min_"):
        if key.startswith(prefix):
            rest = key[len(prefix):]
            if rest in MEASURE_LABELS:
                return MEASURE_LABELS[rest]
    if not any("\u4e00" <= character <= "\u9fff" for character in key):
        return "数值"
    return str(value_col)


DIMENSION_LABELS = {
    "category": "品类", "product_category_name": "品类", "product_category": "品类",
    "state": "州", "customer_state": "州", "region": "地区", "province": "省份",
    "city": "城市", "channel": "渠道", "department_name": "部门", "department": "部门",
    "department_id": "部门", "department_code": "部门",
    "month": "月份", "status": "状态", "payment_type": "支付方式", "seller_id": "卖家",
}


def dimension_label(name: str, *, region_word: str = "州") -> str:
    """给分组列起一个中文名，避免把英文别名直接画到图上。

    参数：
        name: 分组列名，例如 category。
        region_word: 地理维度的用词。巴西数据用「州」，国内上传的数据习惯叫「地区」，
            由调用方按数据来源决定，默认「州」。
    返回：
        中文维度名；无法识别时返回「分组」。
    """
    key = str(name).casefold().strip()
    if key in {"state", "customer_state"}:
        return region_word
    if key in DIMENSION_LABELS:
        return DIMENSION_LABELS[key]
    if not any("\u4e00" <= character <= "\u9fff" for character in key):
        return "分组"
    return str(name)


def comparison_label(previous_month: str, current_month: str) -> str:
    """判断两期对比是同比还是环比。

    判断依据是数据本身而不是提问措辞：把上期月份推后 12 个月，
    正好等于本期就是同比（去年同月），否则是环比（相邻期）。

    参数：
        previous_month: 上期月份，格式 YYYY-MM。
        current_month: 本期月份，格式 YYYY-MM。
    返回：
        「同比」或「环比」；月份格式不合法时按「环比」处理。
    """
    try:
        return "同比" if shift_month(previous_month, 12) == current_month else "环比"
    except (AttributeError, TypeError, ValueError):
        return "环比"


@lru_cache(maxsize=1)
def value_labels() -> dict[str, str]:
    """已知品类取值的显示名映射（葡文与英文键都支持）。

    返回：
        取值到中文名的字典；文件缺失或损坏时返回空字典。
    """
    path = Path(__file__).parent.parent / "knowledge" / "category_zh.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def translate_label(value) -> str:
    """把已知取值翻译成中文；未知取值原样返回。

    参数：
        value: 单元格取值。
    返回：
        中文名或原值。
    """
    text = str(value)
    return value_labels().get(text.casefold(), text)


def _period_label(question: str) -> str:
    """多期趋势里「变化」这一列的列名。

    注意它与 ``comparison_label`` 的分工：趋势有多个周期、没有唯一的一组
    「上期/本期」，只能根据问句措辞（用户说了同比还是环比）来定名；
    两期对比则有明确的月份，应当用 ``comparison_label`` 按数据判断。

    参数：
        question: 用户原话。
    返回：
        「同比」「环比」或中性的「较上一期」。
    """
    if "同比" in question:
        return "同比"
    if "环比" in question or "较上" in question or "比上" in question:
        return "环比"
    return "较上一期"


def analyse(frame: pd.DataFrame, question: str = "") -> AnalysisBundle:
    """按结果集的形状，选择最合适的确定性分析视角。

    判断顺序：没有数值列 → 表格；有时间列且存在分组 → 归因；
    有时间列 → 趋势；有低基数分组 → 贡献；其余 → 表格。

    参数：
        frame: 查询结果。
        question: 用户原话，用来识别逐组查数请求和选择时间对比措辞。
    返回：
        AnalysisBundle。
    """
    if frame.empty:
        return AnalysisBundle("table", "查询没有返回数据。", verification={"ok": True, "checked": 0, "unmatched": []})

    value_col = value_column(frame)
    time_col = time_column(frame)
    if value_col is None:
        rows = tuple(tuple(row) for row in frame.head(MAX_TABLE_ROWS).itertuples(index=False))
        return AnalysisBundle(
            "table",
            f"查询返回 {len(frame):,} 行、{len(frame.columns)} 列，没有可直接汇总的数值列。",
            columns=tuple(str(column) for column in frame.columns),
            rows=rows,
            verification={"ok": True, "checked": 0, "unmatched": []},
        )

    if time_col is not None and len(frame) >= 2:
        # 选分组维度时要排除时间列：否则「唯一值最少」这条规则会选中月份本身，
        # 把真正的分组维度挤掉。
        dimension = dimension_column(frame.drop(columns=[time_col]), value_col, max_unique=200)
        periods = frame[time_col].dropna().astype(str).nunique()
        if dimension is not None and periods >= 2 and len(frame) > periods:
            return _attribution_bundle(frame, dimension, time_col, value_col, question)
        return _trend_bundle(frame, time_col, value_col, question)

    dimension = dimension_column(frame, value_col)
    if dimension is not None and 2 <= len(frame) <= 60:
        return _contribution_bundle(frame, dimension, value_col, question)

    return _table_bundle(frame, value_col, question)


def _trend_bundle(frame: pd.DataFrame, time_col: str, value_col: str, question: str) -> AnalysisBundle:
    points = build_trend(frame, time_col, value_col)
    values = [point["value"] for point in points]
    total = sum(values)
    first, last = points[0], points[-1]
    overall = compute_change(first["value"], last["value"])
    label = _period_label(question)
    highest = max(points, key=lambda point: point["value"])
    lowest = min(points, key=lambda point: point["value"])

    lines = [
        f"覆盖 {first['label']} 至 {last['label']} 共 {len(points)} 个周期，累计 {fmt(total)}。",
        f"最高为 {highest['label']}（{fmt(highest['value'])}），最低为 {lowest['label']}（{fmt(lowest['value'])}）。",
    ]
    measure = measure_label(value_col)
    if measure == "客单价":
        lines[0] = f"覆盖 {first['label']} 至 {last['label']} 共 {len(points)} 个周期，客单价按月计算。"
    if measure in {"金额", "合计", "数值", "价格"} and "销售额" in question:
        measure = "销售额"
    if len(points) > 2 and measure == "销售额":
        # 把连续同向变化合成一段，避免只报首末值而掩盖中间的转折。
        phases = []
        for previous, point in zip(points, points[1:]):
            if shift_month(previous["label"], 1) != point["label"]:
                lines.insert(0, "部分月份没有数据，以下变化按实际有记录的月份比较。")
                break
            direction = "上涨" if point["delta"] > 0 else "回落" if point["delta"] < 0 else "持平"
            if phases and phases[-1][0] == direction:
                phases[-1] = (direction, point["label"])
            else:
                phases.append((direction, point["label"]))
        else:
            if len(phases) <= 4:
                movement = "，".join(f"{direction}至 {month}" for direction, month in phases)
                lines.insert(0, f"销售额从 {first['label']} 起{movement}。")
            else:
                lines.insert(0, "销售额在这段时间内多次改变走势。")
    if len(points) == 2:
        lines.append(
            f"{last['label']} 较 {first['label']} 变化 {fmt(overall['delta'])}（{fmt_percent(overall['percent'])}）。"
        )
    else:
        moves = [point for point in points if point["delta"] is not None]
        if moves:
            biggest = max(moves, key=lambda point: abs(point["delta"]))
            lines.append(
                f"最大单期变动出现在 {biggest['label']}（{fmt(biggest['delta'])}，{fmt_percent(biggest['percent'])}）。"
            )
        lines.append(f"末月较首月变化 {fmt(overall['delta'])}（{fmt_percent(overall['percent'])}）。")

    rows = tuple(
        (
            point["label"],
            fmt(point["value"]),
            "—" if point["delta"] is None else fmt(point["delta"]),
            "—" if point["percent"] is None else fmt_percent(point["percent"]),
        )
        for point in points
    )
    allowed = values + [total, overall["delta"], overall["percent"], len(points)]
    allowed += [point["delta"] for point in points if point["delta"] is not None]
    allowed += [point["percent"] for point in points if point["percent"] is not None]
    summary = " ".join(lines)
    return AnalysisBundle(
        "trend",
        summary,
        columns=("周期", "结果", "变化", label),
        rows=rows,
        metrics={
            **({} if measure == "客单价" else {"合计": fmt(total)}),
            "最高": f"{highest['label']} · {fmt(highest['value'])}",
            "最低": f"{lowest['label']} · {fmt(lowest['value'])}",
            "首末变化": fmt_percent(overall["percent"]),
        },
        verification=verify_numbers(summary, [value for value in allowed if value is not None]),
        chart_kind="line",
        chart_labels=tuple(point["label"] for point in points),
        chart_values=tuple(point["value"] for point in points),
        chart_title=f"{measure}趋势",
        measure=measure,
    )


def _attribution_bundle(
    frame: pd.DataFrame, dimension: str, time_col: str, value_col: str, question: str
) -> AnalysisBundle:
    """回答「为什么变化」：逐分组比较首末两期。

    同一份数据既给出整体趋势，也给出是谁在拉动、谁在拖累，
    因此趋势与拆分不会互相矛盾。

    参数：
        frame: 含分组、时间、数值三列的查询结果。
        dimension: 分组列名。
        time_col: 时间列名。
        value_col: 数值列名。
        question: 用户原话。
    返回：
        kind 为 attribution 的 AnalysisBundle。
    """
    wide = (
        frame.pivot_table(
            index=time_col, columns=dimension, values=value_col, aggfunc="sum", fill_value=0.0
        )
        .sort_index()
    )
    months = [str(index) for index in wide.index]
    if len(months) < 2 or wide.shape[1] == 0:
        return _trend_bundle(frame, time_col, value_col, question)

    first_month, last_month = months[0], months[-1]
    previous = {str(key): float(value) for key, value in wide.iloc[0].items()}
    current = {str(key): float(value) for key, value in wide.iloc[-1].items()}
    contributions = compare_contributions(previous, current)
    for row in contributions:
        row["label"] = translate_label(row["label"])
    monthly = [float(value) for value in wide.sum(axis=1).values]
    cumulative = sum(monthly)
    total_previous = monthly[0]
    total_current = monthly[-1]
    total_change = total_current - total_previous
    percent = (total_change / total_previous * 100) if total_previous else None
    peak = max(range(len(monthly)), key=lambda index: monthly[index])
    trough = min(range(len(monthly)), key=lambda index: monthly[index])
    measure = measure_label(value_col)
    group = dimension_label(dimension)
    prefix = "" if measure == "数值" else measure

    drag = next((row for row in contributions if row["delta"] < 0), None)
    driver = next((row for row in reversed(contributions) if row["delta"] > 0), None)

    lines = [
        # 趋势与拆分来自同一次查询，因此总数必然对得上。
        f"覆盖 {first_month} 至 {last_month} 共 {len(months)} 个周期，{prefix}累计 {fmt(cumulative)}。",
        f"最高为 {months[peak]}（{fmt(monthly[peak])}），最低为 {months[trough]}（{fmt(monthly[trough])}）。",
        f"{first_month} 到 {last_month} 变化 {fmt(total_change)}（{fmt_percent(percent)}）。",
    ]
    if driver:
        lines.append(f"拉动最大的是{group} {driver['label']}（{fmt(driver['delta'])}）。")
    if drag:
        lines.append(f"拖累最大的是{group} {drag['label']}（{fmt(drag['delta'])}）。")
    if driver is None and drag is None:
        lines.append("各分组在首末两期没有变化。")

    ranked = sorted(contributions, key=lambda row: -abs(row["delta"]))[:MAX_CHART_POINTS]
    rows = tuple(
        (
            row["label"],
            fmt(row["previous"]),
            fmt(row["current"]),
            fmt(row["delta"]),
            f"{row['share'] * 100:.2f}%" if row["share"] is not None else "不可计算",
        )
        for row in sorted(contributions, key=lambda item: item["delta"])
    )
    allowed = [cumulative, fmt(total_change), total_change, percent, len(months), monthly[peak], monthly[trough]]
    allowed += monthly
    allowed += [row["delta"] for row in contributions]
    allowed += [row["previous"] for row in contributions]
    allowed += [row["current"] for row in contributions]
    summary = "\n\n".join(lines)
    return AnalysisBundle(
        "attribution",
        summary,
        columns=(group, f"{first_month}", f"{last_month}", "变动", "贡献占比"),
        rows=rows,
        metrics={
            "累计": fmt(cumulative),
            "首末变化": fmt_percent(percent),
            "主要拉动": f"{driver['label']} {fmt(driver['delta'])}" if driver else "无",
            "主要拖累": f"{drag['label']} {fmt(drag['delta'])}" if drag else "无",
        },
        verification=verify_numbers(summary, [value for value in allowed if value is not None]),
        chart_kind="delta",
        chart_labels=tuple(str(row["label"]) for row in ranked),
        chart_values=tuple(float(row["delta"]) for row in ranked),
        chart_title=f"各{group}对变化的贡献" if measure == "数值" else f"各{group}对{measure}变化的贡献",
        measure=measure,
    )


def _contribution_bundle(frame: pd.DataFrame, dimension: str, value_col: str, question: str) -> AnalysisBundle:
    stem, _, suffix = dimension.rpartition("_")
    name_col = f"{stem}_name"
    if suffix in {"id", "code"} and name_col in frame.columns:
        pairs = frame[[dimension, name_col]].drop_duplicates()
        if pairs.notna().all().all() and pairs[dimension].is_unique and pairs[name_col].is_unique:
            dimension = name_col

    totals = (
        frame.groupby(dimension, dropna=False)[value_col]
        .sum()
        .sort_values(ascending=False)
    )
    totals.index = [translate_label(label) for label in totals.index]
    total = float(totals.sum())
    shown = totals.head(MAX_CHART_POINTS)
    rows = tuple(
        (str(label), fmt(float(value)), f"{float(value) / total:.2%}" if total else "不可计算")
        for label, value in shown.items()
    )
    top_label = str(shown.index[0])
    top_value = float(shown.iloc[0])
    share = (top_value / total) if total else None
    group = dimension_label(dimension)
    measure = measure_label(value_col)
    labels = tuple(str(label) for label in shown.index)
    allowed = [total, len(totals), len(shown), *shown.values]
    if GROUP_LIST_REQUEST.search(question):
        unit = " 人" if measure == "员工人数" else ""
        breakdown = "、".join(f"「{label}」 {value}{unit}" for label, value, _ in rows)
        summary = f"各{group}{measure}分别为{breakdown}。"
        if len(totals) > len(shown):
            summary += f"共 {len(totals):,} 组，此处列出 {len(shown):,} 组，完整结果见明细数据。"
    else:
        lines = [f"共 {len(totals):,} 组，合计 {fmt(total)}。", f"最高为「{top_label}」（{fmt(top_value)}）。"]
        if share is not None:
            lines.append(f"占比 {share * 100:.2f}%。")
            allowed.append(share * 100)
        if len(totals) > 1:
            second = float(shown.iloc[1])
            lines.append(f"次高为「{labels[1]}」（{fmt(second)}），两者相差 {fmt(top_value - second)}。")
            allowed.append(top_value - second)
        summary = " ".join(lines)
    return AnalysisBundle(
        "contribution",
        summary,
        columns=(group, "合计", "占比"),
        rows=rows,
        metrics={"合计": fmt(total), "组数": f"{len(totals):,}", "最高": f"{top_label} · {fmt(top_value)}"},
        verification=verify_numbers(summary, allowed, labels=labels),
        chart_kind="bar",
        chart_labels=labels,
        chart_values=tuple(float(value) for value in shown.values),
        chart_title=f"各{group}{measure}对比",
        measure=measure,
    )


def _table_bundle(frame: pd.DataFrame, value_col: str, question: str = "") -> AnalysisBundle:
    values = [float(value) for value in frame[value_col].dropna()]
    total = sum(values)
    label_col = next(
        (column for column in frame.columns if not pd.api.types.is_numeric_dtype(frame[column])), None
    )
    if len(values) == 1:
        # 只有一个数字时，它就是完整答案：有行标签就带上标签，
        # 但永远不要把 SQL 别名打印给用户——那读起来像内部字段名。
        prefix = ""
        if label_col is not None and len(frame) == 1:
            prefix = f"「{frame.iloc[0][label_col]}」"
        summary = f"{prefix}结果为 {fmt(values[0])}。"
        allowed = values
        source = "结果"
        shown_columns = tuple(str(column) for column in frame.columns)
        shown_rows = tuple(
            tuple(str(value) for value in row) for row in frame.head(MAX_TABLE_ROWS).itertuples(index=False)
        )
        return AnalysisBundle(
            "table",
            summary,
            columns=shown_columns,
            rows=shown_rows,
            metrics={source: fmt(values[0])},
            verification=verify_numbers(summary, allowed),
            chart_kind="",
            chart_title="",
        )

    summary = f"查询返回 {len(frame):,} 行，{value_col} 合计 {fmt(total)}，平均 {fmt(total / len(values))}。"
    allowed = values + [total, total / len(values), len(frame), len(values)]
    rows = tuple(
        tuple(str(value) for value in row) for row in frame.head(MAX_TABLE_ROWS).itertuples(index=False)
    )
    return AnalysisBundle(
        "table",
        summary,
        columns=tuple(str(column) for column in frame.columns),
        rows=rows,
        metrics={value_col: fmt(total) if len(values) > 1 else fmt(values[0])},
        verification=verify_numbers(summary, allowed),
        chart_kind="",
        chart_title="",
    )


# ------------------------------------------------------------ 图表生成


def _style(figure: go.Figure, height: int = 300) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=MUTED, size=12),
        title=dict(font=dict(family=FONT, color=TEXT, size=14), x=0, xanchor="left"),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, tickcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickcolor=GRID)
    return figure


def generate_plotly_chart(chart_kind: str, labels, values, *, title: str = "") -> dict | None:
    """生成带统一主题的 Plotly 图表配置；没有可画内容时返回 None。

    参数：
        chart_kind: line（折线）｜bar（柱状）｜delta（贡献，正负分色）。
        labels: 横轴标签。
        values: 数值。
    返回：
        可直接交给前端渲染的图表字典。
    """
    labels = [str(label) for label in labels]
    values = [float(value) for value in values]
    if not labels or not values:
        return None
    if chart_kind == "line":
        figure = go.Figure(
            go.Scatter(
                x=labels, y=values, mode="lines+markers",
                line=dict(color=TOTAL, width=2.4),
                marker=dict(color=TOTAL, size=6),
                hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>",
            )
        )
        figure.update_xaxes(type="category", tickangle=0 if len(labels) <= 12 else -30)
        _style(figure, 300)
    elif chart_kind == "bar":
        ordered = sorted(zip(labels, values), key=lambda pair: pair[1], reverse=True)[:MAX_CHART_POINTS]
        labels = [pair[0] for pair in ordered]
        values = [pair[1] for pair in ordered]
        colors = [NEGATIVE if value < 0 else TOTAL for value in values]
        figure = go.Figure(
            go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                   hovertemplate="%{y}<br>%{x:,.2f}<extra></extra>")
        )
        figure.update_yaxes(autorange="reversed")
        _style(figure, max(180, 26 * len(labels) + 70))
    elif chart_kind == "delta":
        colors = [NEGATIVE if value < 0 else POSITIVE for value in values]
        figure = go.Figure(
            go.Bar(x=labels, y=values, marker_color=colors, hovertemplate="%{x}<br>%{y:+,.2f}<extra></extra>")
        )
        figure.update_xaxes(tickangle=0 if len(labels) <= 12 else -30)
        _style(figure, 280)
        figure.update_yaxes(rangemode="tozero", zeroline=True, zerolinecolor=MUTED)
    else:
        return None
    figure.update_layout(title=dict(text=title))
    return figure.to_plotly_json()


def to_decimal(value) -> Decimal:
    return Decimal(str(value))
