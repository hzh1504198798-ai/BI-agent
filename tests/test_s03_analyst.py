"""S3 验收：确定性统计、受限代码执行与分析专员。"""

import pytest

from bi_agent.agents.analyst_agent import run_analyst
from bi_agent.models import ModelResponse
from bi_agent.state import QueryResult
from bi_agent.tools.analytics import (
    analyse,
    build_trend,
    compare_contributions,
    compute_change,
    fmt,
    fmt_percent,
    generate_plotly_chart,
    to_frame,
    verify_numbers,
)
from bi_agent.tools.sandbox import SandboxError, check_code, run_restricted_pandas


class ScriptedModel:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> ModelResponse:
        self.prompts.append(prompt)
        if not self.payloads:
            raise AssertionError("model called more often than scripted")
        return ModelResponse(payload=self.payloads.pop(0))


# ------------------------------------------------------------ 数学计算


def test_period_change_matches_the_documented_example():
    change = compute_change(10_000, 8_800)
    assert float(change["delta"]) == -1_200
    assert round(float(change["percent"]), 2) == -12.00


def test_zero_denominator_is_not_rendered_as_zero():
    change = compute_change(0, 500)
    assert change["percent"] is None
    assert fmt_percent(None) == "不可计算"


def test_total_change_of_zero_is_a_real_zero_percent():
    change = compute_change(100, 100)
    assert float(change["delta"]) == 0
    assert float(change["percent"]) == 0.0
    assert fmt_percent(change["percent"]) == "+0.00%"


def test_contributions_fill_missing_groups_with_zero():
    previous = {"A": 100.0, "B": 50.0}
    current = {"A": 80.0, "C": 30.0}
    rows = {row["label"]: row for row in compare_contributions(previous, current)}
    assert set(rows) == {"A", "B", "C"}
    assert rows["A"]["delta"] == -20.0
    assert rows["B"]["delta"] == -50.0  # 上期存在、本期消失的分组
    assert rows["C"]["delta"] == 30.0
    assert round(sum(row["share"] for row in rows.values()), 6) == 1.0


def test_trend_keeps_gaps_instead_of_inventing_months():
    frame = to_frame(
        ("month", "amount"),
        (("2024-01", 100.0), ("2024-03", 160.0)),
    )
    points = build_trend(frame, "month", "amount")
    assert [point["label"] for point in points] == ["2024-01", "2024-03"]
    assert points[1]["delta"] == 60.0
    assert round(points[1]["percent"], 2) == 60.0


# ------------------------------------------------------------ 分析入口


def test_analyse_detects_a_monthly_trend_and_verifies_its_numbers():
    frame = to_frame(
        ("month", "amount"),
        (("2024-01", 100.0), ("2024-02", 80.0), ("2024-03", 110.0)),
    )
    bundle = analyse(frame, "销售额逐月变化")
    assert bundle.kind == "trend"
    assert bundle.chart_kind == "line"
    assert len(bundle.chart_labels) == 3
    assert bundle.verification["ok"] is True
    assert "合计" in bundle.metrics


def test_analyse_detects_dimension_contributions():
    frame = to_frame(
        ("部门", "成本"),
        (("研发", 120.0), ("销售", 60.0), ("市场", 30.0)),
    )
    bundle = analyse(frame, "各部门成本")
    assert bundle.kind == "contribution"
    assert bundle.chart_kind == "bar"
    assert bundle.chart_labels[0] == "研发"
    assert bundle.rows[0][0] == "研发"
    assert bundle.rows[0][2] == "57.14%"
    assert bundle.verification["ok"] is True


def test_analyse_reports_a_single_scalar_cleanly():
    frame = to_frame(("合计",), ((804_500.0,),))
    bundle = analyse(frame, "月薪合计")
    assert bundle.kind == "table"
    assert "804,500" in bundle.summary
    assert bundle.verification["ok"] is True


def test_attribution_names_the_drivers_and_drags():
    """按月分组的查询结果必须回答「为什么」，而不只是把趋势再说一遍。"""
    frame = to_frame(
        ("category", "month", "value"),
        (
            ("数码", "2017-11", 100.0), ("家居", "2017-11", 50.0),
            ("数码", "2017-12", 80.0), ("家居", "2017-12", 70.0),
            ("数码", "2018-01", 60.0), ("家居", "2018-01", 90.0),
        ),
    )
    bundle = analyse(frame, "销售额为什么变化")
    assert bundle.kind == "attribution"
    assert "拉动最大" in bundle.summary and "拖累最大" in bundle.summary
    assert "家居" in bundle.summary and "数码" in bundle.summary
    assert bundle.chart_kind == "delta"
    assert bundle.columns[0] == "品类"  # 维度名会被翻译成中文
    assert bundle.verification["ok"] is True


def test_attribution_keeps_the_monthly_total_consistent_with_the_breakdown():
    frame = to_frame(
        ("category", "month", "value"),
        (("A", "2024-01", 10.0), ("B", "2024-01", 20.0), ("A", "2024-02", 30.0), ("B", "2024-02", 10.0)),
    )
    bundle = analyse(frame, "为什么变化")
    assert "累计 70" in bundle.summary  # 30 + 40：同一次查询，所以总数与拆分对得上
    assert "变化 10" in bundle.summary


def test_known_category_values_are_shown_in_chinese():
    """Olist 的品类名是葡文/英文，报告里应当显示中文。"""
    frame = to_frame(
        ("category", "value"),
        (("health_beauty", 10.0), ("auto", 5.0), ("不是已知品类", 2.0)),
    )
    bundle = analyse(frame, "各品类销售额")
    assert "美妆个护" in bundle.chart_labels
    assert "汽车用品" in [row[0] for row in bundle.rows]
    assert "不是已知品类" in bundle.chart_labels  # 未知取值原样返回

    months = to_frame(
        ("category", "month", "value"),
        (("beleza_saude", "2024-01", 10.0), ("automotivo", "2024-01", 5.0),
         ("beleza_saude", "2024-02", 4.0), ("automotivo", "2024-02", 9.0)),
    )
    attributed = analyse(months, "为什么变化")
    assert attributed.kind == "attribution"
    assert "美妆个护" in attributed.summary and "汽车用品" in attributed.summary


def test_comparison_label_reads_the_months_not_the_wording():
    """同比/环比由月份差决定，问句里怎么说都不影响判断。"""
    from bi_agent.tools.analytics import comparison_label

    assert comparison_label("2017-11", "2017-12") == "环比"
    assert comparison_label("2017-01", "2018-01") == "同比"
    assert comparison_label("2017-12", "2018-12") == "同比"  # 跨年也不错
    assert comparison_label("bad", "2018-01") == "环比"      # 格式坏了不崩


def test_dimension_label_lets_the_caller_choose_the_region_word():
    """同一个 state 列，巴西数据叫州，国内数据叫地区。"""
    from bi_agent.tools.analytics import dimension_label

    assert dimension_label("category") == "品类"
    assert dimension_label("state") == "州"
    assert dimension_label("state", region_word="地区") == "地区"
    assert dimension_label("customer_state", region_word="地区") == "地区"
    assert dimension_label("channel") == "渠道"


def test_analyse_handles_an_empty_result():
    bundle = analyse(to_frame(("a", "b"), ()), "空结果")
    assert bundle.kind == "table"
    assert "没有返回数据" in bundle.summary


def test_verify_numbers_catches_a_fabricated_value():
    result = verify_numbers("合计 999.00，最高 100.00。", [100.0])
    assert result["ok"] is False
    assert "999.00" in result["unmatched"]


def test_verify_numbers_ignores_dates_and_accepts_real_values():
    result = verify_numbers("2024-01 至 2024-03 累计 260.00。", [260.0])
    assert result["ok"] is True


def test_verify_numbers_ignores_group_codes_but_checks_counts():
    result = verify_numbers("「D01」 10 人、「D02」 8 人，合计 999 人。", [10, 8, 18], labels=("D01", "D02"))
    assert result["unmatched"] == ["999"]


# ------------------------------------------------------------ 图表生成


def test_plotly_spec_is_serialisable_for_every_kind():
    for kind in ("line", "bar", "delta"):
        spec = generate_plotly_chart(kind, ["a", "b"], [1.0, 2.0], title="t")
        assert isinstance(spec, dict)
        assert spec["data"] and "layout" in spec
    assert generate_plotly_chart("line", [], []) is None


# ------------------------------------------------------------ 受限执行


def test_sandbox_runs_an_allowed_computation():
    output = run_restricted_pandas(
        "result = df['amount'].mean()",
        ("amount",),
        ((100.0,), (200.0,), (300.0,)),
    )
    assert output.kind == "scalar"
    assert output.scalar == 200.0


def test_sandbox_returns_a_dataframe_result():
    output = run_restricted_pandas(
        "result = df.groupby('kind')['amount'].sum().reset_index()",
        ("kind", "amount"),
        (("a", 1.0), ("a", 2.0), ("b", 5.0)),
    )
    assert output.kind == "frame"
    assert output.columns == ("kind", "amount")
    assert len(output.rows) == 2


@pytest.mark.parametrize(
    "code",
    [
        "result = open('.env').read()",
        "import os\nresult = os.system('whoami')",
        "import subprocess\nresult = subprocess.run(['cmd'])",
        "result = df.__class__.__mro__",
        "result = eval('1+1')",
        "while True:\n    pass",
        "result = df.to_csv('leak.csv')",
        "class Evil:\n    pass",
        "import socket\nresult = 1",
    ],
)
def test_sandbox_rejects_unsafe_code(code):
    with pytest.raises(SandboxError):
        check_code(code)


def test_sandbox_stops_an_infinite_loop_by_timeout():
    code = "total = 0\nfor i in range(10**12):\n    total += i\nresult = total"
    with pytest.raises(SandboxError) as caught:
        run_restricted_pandas(code, ("amount",), ((1.0,),), timeout=0.8)
    assert caught.value.code == "timeout"


def test_sandbox_reports_a_runtime_error():
    with pytest.raises(SandboxError) as caught:
        run_restricted_pandas("result = df['missing'].sum()", ("amount",), ((1.0,),))
    assert caught.value.code == "runtime"


# ------------------------------------------------------------ 分析专员


def hr_result() -> QueryResult:
    return QueryResult(
        columns=("department_name", "total"),
        rows=(("研发部", 260_000.0), ("销售部", 180_000.0), ("市场部", 86_000.0)),
        row_count=3,
    )


def test_analyst_produces_a_chart_for_deterministic_questions():
    result = run_analyst("各部门预算对比", result=hr_result())
    assert result.status == "ok"
    assert result.route == "deterministic"
    assert result.analysis.kind == "contribution"
    assert result.analysis.chart_spec is not None
    assert result.analysis.verification["ok"] is True


def test_analyst_answers_headcount_for_each_department():
    rows = (
        ("D01", "研发部", 10), ("D02", "销售部", 8), ("D03", "市场部", 6),
        ("D04", "人力资源部", 5), ("D05", "财务部", 5), ("D06", "客服部", 6),
    )
    query = QueryResult(columns=("department_id", "department_name", "employee_count"), rows=rows, row_count=len(rows))
    result = run_analyst("每个部门有多少员工", result=query)

    assert result.status == "ok"
    assert result.analysis.summary.startswith("各部门员工人数分别为")
    for code, name, count in rows:
        assert f"「{name}」 {count} 人" in result.analysis.summary
        assert code not in result.analysis.summary
    assert result.analysis.metrics["合计"] == "40"
    assert result.analysis.chart_spec is not None
    assert result.analysis.verification["ok"] is True


def test_analyst_uses_the_sandbox_for_open_statistics():
    model = ScriptedModel([{"code": "result = df['total'].std()", "rationale": "样本标准差"}])
    result = run_analyst("预算的标准差是多少", result=hr_result(), model=model)
    assert result.route == "sandbox"
    assert result.analysis.kind == "table"
    assert result.analysis.summary.startswith("自定义分析结果为")
    assert result.analysis.metrics["方法说明"] == "样本标准差"
    assert result.analysis.verification["ok"] is True
    assert model.prompts


def test_analyst_repairs_generated_code_once():
    model = ScriptedModel(
        [
            {"code": "result = df['nope'].sum()"},
            {"code": "result = df['total'].max()"},
        ]
    )
    result = run_analyst("预算分位数情况", result=hr_result(), model=model)
    assert result.route == "sandbox"
    assert len(model.prompts) == 2
    assert "previous code failed" in model.prompts[1]


def test_analyst_falls_back_to_deterministic_when_the_sandbox_keeps_failing():
    model = ScriptedModel([{"code": "result = open('x')"}, {"code": "result = eval('1')"}])
    result = run_analyst("预算的离散程度", result=hr_result(), model=model)
    assert result.status == "ok"
    assert result.route == "deterministic"
    assert result.analysis.kind == "contribution"
    assert any("确定性统计" in note for note in result.notes)


def test_analyst_refuses_an_empty_result():
    result = run_analyst("没有数据", result=QueryResult(columns=(), rows=(), row_count=0))
    assert result.status == "error"


def test_fmt_is_readable_and_stable():
    assert fmt(804_500.0) == "804,500"
    assert fmt(1234.5) == "1,234.50"
    assert fmt(None) == "不可计算"
    assert fmt(0.1 + 0.2) == "0.30"
