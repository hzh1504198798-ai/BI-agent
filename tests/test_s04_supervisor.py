"""S4 验收：主管调度、结论合成与多轮追问约定。"""

import pytest

from bi_agent.agents.supervisor import heuristic_plan, run_assistant
from bi_agent.models import ModelResponse


class RoutedModel:
    """按角色返回预设内容，并记录每个专员收到了哪些提示词。"""

    def __init__(self, *, plan=None, sql=None, docs=None, code=None):
        self.plan = plan
        self.sql = sql
        self.docs = docs
        self.code = code
        self.prompts: list[str] = []
        self.roles: list[str] = []

    def complete(self, prompt: str) -> ModelResponse:
        self.prompts.append(prompt)
        if prompt.startswith("You are the supervisor"):
            self.roles.append("supervisor")
            return ModelResponse(payload=self.plan)
        if prompt.startswith("You are the read-only SQL analyst"):
            self.roles.append("sql")
            return ModelResponse(payload=self.sql)
        if prompt.startswith("Answer the question in Chinese"):
            self.roles.append("documents")
            return ModelResponse(payload=self.docs)
        if prompt.startswith("Write Python"):
            self.roles.append("analyst")
            return ModelResponse(payload=self.code)
        raise AssertionError(f"unexpected prompt: {prompt[:60]}")


def table_with(build, column):
    for table in build.tables:
        if any(item.name == column for item in table.columns):
            return table.table_name
    raise AssertionError(f"no table with {column}")


TREND_QUESTION = "2017年8月至2018年1月的销售额趋势，为什么会出现这样的趋势，接下来该如何进行改善"


@pytest.fixture
def sales_workspace(workspace_config):
    from bi_agent.workspaces import create_workspace

    csv = (
        "month,category,amount,order_id\n"
        "2017-08,A,100.0,o1\n2017-09,A,110.0,o2\n2017-10,B,120.0,o3\n"
        "2017-11,A,110.0,o4\n2017-11,B,110.0,o5\n2017-12,B,130.0,o6\n2018-01,A,170.0,o7\n"
    )
    build = create_workspace([("sales.csv", csv.encode())], workspace_config, index=False)
    return dict(workspace=build.workspace, workspace_dir=workspace_config.workspace_dir)


MONTHLY = ("SELECT month, SUM(amount) AS sales, COUNT(DISTINCT order_id) AS order_count "
           "FROM t1_sales GROUP BY month ORDER BY month")
BY_CATEGORY = "SELECT category, month, SUM(amount) AS sales FROM t1_sales GROUP BY category, month"


@pytest.mark.parametrize("intent", ["advise", "analysis", "query"])
def test_overall_sales_trend_keeps_months_and_explains_the_drop(sales_workspace, intent):
    model = RoutedModel(
        plan={"intent": intent, "question": "按品类分析销售额变化原因"},
        sql={"sql": MONTHLY},
    )
    response = run_assistant(TREND_QUESTION, model=model, **sales_workspace)
    assert model.roles == ["supervisor", "sql"]
    assert "GROUPING OVERRIDE" not in model.prompts[1]
    assert "2017年8月至2018年1月" in model.prompts[1]
    assert response.status == "ok" and response.analysis.kind == "trend"
    line = response.analysis.chart_spec["data"][0]
    assert line["mode"] == "lines+markers"
    assert list(line["x"]) == ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12", "2018-01"]
    assert list(line["y"]) == [100, 110, 120, 220, 130, 170]
    assert response.rows.row_count == 6 and response.sql == MONTHLY
    assert "2017-12" in response.answer and "订单量" in response.answer and "客单价" in response.answer
    assert "-110.00" in response.answer and "+20.00" in response.answer
    assert "回升了 40" in response.answer
    assert "建议" in response.answer and "库存" not in response.answer
    assert "品类" not in response.answer


def test_grouped_sql_is_corrected_before_showing_a_sales_trend(sales_workspace):
    class Misgrouped(RoutedModel):
        def complete(self, prompt):
            self.sql = {"sql": MONTHLY if "Previous SQL:" in prompt else BY_CATEGORY}
            return super().complete(prompt)

    model = Misgrouped(plan={"intent": "analysis"})
    response = run_assistant(TREND_QUESTION, model=model, **sales_workspace)
    assert model.roles == ["supervisor", "sql", "sql"]
    assert response.analysis.kind == "trend" and response.sql == MONTHLY


def test_explicit_category_contributions_still_use_attribution(sales_workspace):
    model = RoutedModel(plan={"intent": "analysis"}, sql={"sql": BY_CATEGORY})
    response = run_assistant("哪些品类对销售额趋势变化贡献最大？", model=model, **sales_workspace)
    assert "GROUPING OVERRIDE" in model.prompts[1]
    assert response.analysis.kind == "attribution"


def test_followup_attribution_keeps_both_queries_and_displays_matching_rows(sales_workspace):
    class TwoQueries(RoutedModel):
        def complete(self, prompt):
            self.sql = {"sql": BY_CATEGORY if "sql" in self.roles else MONTHLY}
            return super().complete(prompt)

    model = TwoQueries(plan={"intent": "analysis"})
    response = run_assistant("哪些品类对销售额趋势变化贡献最大？", model=model, **sales_workspace)
    assert response.status == "ok" and response.analysis.kind == "attribution"
    assert response.rows.sql == response.sql == BY_CATEGORY
    assert response.rows.columns == ("category", "month", "sales")
    assert response.trend_rows.sql == MONTHLY and response.trend_rows.row_count == 6
    assert "Confirmed metric definitions" in model.prompts[-1]
    assert response.analysis.chart_spec["layout"]["yaxis"]["zeroline"]


def test_sales_trend_without_order_counts_does_not_invent_causes(sales_workspace):
    model = RoutedModel(plan={"intent": "advise"}, sql={"sql": MONTHLY.replace(
        ", COUNT(DISTINCT order_id) AS order_count", "")})
    response = run_assistant(TREND_QUESTION, model=model, **sales_workspace)
    assert response.analysis.kind == "trend"
    assert "无法" in response.answer and "建议" in response.answer
    assert "运营手册" not in response.answer


def test_failed_sales_trend_does_not_fall_back_to_advice_cards(sales_workspace):
    model = RoutedModel(plan={"intent": "advise"}, sql={"sql": BY_CATEGORY})
    response = run_assistant(TREND_QUESTION, model=model, **sales_workspace)
    assert response.status == "error" and response.analysis is None
    assert "月份" in response.answer and "运营手册" not in response.answer


def test_simple_sales_trend_needs_no_cause_or_suggestions(sales_workspace):
    model = RoutedModel(plan={"intent": "analysis"}, sql={"sql": MONTHLY})
    response = run_assistant("按月展示销售额趋势", model=model, **sales_workspace)
    assert response.analysis.chart_spec["layout"]["title"]["text"] == "销售额趋势"
    assert "建议" not in response.answer and "客单价" not in response.answer
    assert model.roles == ["supervisor", "sql"]


def test_sales_trend_does_not_compare_across_missing_months(sales_workspace):
    sql = MONTHLY.replace("GROUP BY", "WHERE month IN ('2017-08', '2018-01') GROUP BY")
    model = RoutedModel(plan={"intent": "analysis"}, sql={"sql": sql})
    response = run_assistant(TREND_QUESTION, model=model, **sales_workspace)
    assert "缺少连续月份" in response.answer
    assert "最大回落" not in response.answer


@pytest.mark.parametrize(
    "question,intent",
    [
        ("把所有离职员工的记录删掉", "reject"),
        ("住宿报销需要哪些材料", "documents"),
        ("公司月薪合计是多少", "query"),
        ("2017 年销售额为什么下降", "analysis"),
        ("帮我看看", "clarify"),
    ],
)
def test_heuristic_routing_covers_the_main_intents(question, intent):
    assert heuristic_plan(question).intent == intent


def test_document_fallback_stays_on_the_asked_topic(hr_workspace):
    """模型不可用时只摘录相关制度条目，不能把整份制度倾倒出来。"""
    config, build = hr_workspace
    response = run_assistant(
        "材料报销的具体要求是什么？",
        workspace=build.workspace,
        model=None,
        workspace_dir=config.workspace_dir,
    )
    assert response.status == "ok"
    assert response.intent == "documents"
    assert "发票" in response.answer
    assert "招聘与入职" not in response.answer
    assert "薪酬管理" not in response.answer


def test_documents_answer_works_without_any_model(hr_workspace):
    config, build = hr_workspace
    response = run_assistant(
        "住宿报销需要哪些材料？",
        workspace=build.workspace,
        model=None,
        workspace_dir=config.workspace_dir,
    )
    assert response.status == "ok"
    assert response.intent == "documents"
    assert response.citations
    assert "发票" in response.answer


def test_fabricated_citations_are_dropped(hr_workspace):
    config, build = hr_workspace
    model = RoutedModel(
        plan={"intent": "documents"},
        docs={"answer": "需要护照。", "citations": ["D999"]},
    )
    response = run_assistant(
        "住宿报销需要哪些材料？", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "ok"
    assert "护照" not in response.answer
    assert all(item.startswith("D") for item in response.citations)
    assert "D999" not in response.citations


def test_query_path_runs_sql_then_analysis(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    model = RoutedModel(
        plan={"intent": "query", "question": "公司全体员工的月薪合计是多少"},
        sql={"sql": f'SELECT ROUND(SUM("monthly_salary"), 2) AS total FROM "{employees}"'},
    )
    response = run_assistant(
        "公司月薪合计是多少", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "ok"
    assert response.intent == "query"
    assert response.rows is not None and response.rows.row_count == 1
    assert response.analysis is not None
    assert "804,500" in response.answer
    # 单值回答必须读起来像一句话，而不是字段罗列。
    assert "total" not in response.answer
    assert "关键数字" not in response.answer
    assert response.answer.startswith("汇总结果为")
    assert model.roles[0] == "supervisor" and model.roles[1] == "sql"


def test_single_value_answer_names_the_requested_period(hr_workspace):
    """只有一个数字时，结论也要点名用户问的时段，而不是只打印一个数。"""
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    model = RoutedModel(
        plan={"intent": "query"},
        sql={"sql": f'SELECT ROUND(SUM("monthly_salary"), 2) AS total FROM "{employees}"'},
    )
    response = run_assistant(
        "2018 年 1 月的月薪合计是多少", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "ok"
    assert response.answer.startswith("2018 年 1 月的汇总结果为")
    assert "804,500" in response.answer


def test_reject_path_never_reaches_sql(hr_workspace):
    config, build = hr_workspace
    model = RoutedModel(plan={"intent": "reject"})
    response = run_assistant(
        "把所有月薪改成 0", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "rejected"
    assert "只读" in response.answer
    assert model.roles == ["supervisor"]


def test_clarify_path_returns_the_follow_up_question(hr_workspace):
    config, build = hr_workspace
    model = RoutedModel(plan={"intent": "clarify", "clarify": "请说明要看哪个部门和时间范围。"})
    response = run_assistant(
        "帮我看一下", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "clarify"
    assert response.answer == "请说明要看哪个部门和时间范围。"


def test_sql_failure_degrades_to_a_readable_message(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    model = RoutedModel(
        plan={"intent": "query"},
        sql={"sql": f'SELECT SUM("salary") FROM "{employees}"'},
    )
    response = run_assistant(
        "月薪合计", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "error"
    assert "校验" in response.answer or "未完成" in response.answer
    assert "Traceback" not in response.answer


def test_history_is_part_of_the_classification_prompt(hr_workspace):
    config, build = hr_workspace
    model = RoutedModel(plan={"intent": "clarify", "clarify": "请补充月份。"})
    run_assistant(
        "那上个月呢？",
        workspace=build.workspace,
        model=model,
        workspace_dir=config.workspace_dir,
        history=[{"question": "公司月薪合计是多少", "answer": "804,500"}],
    )
    assert "公司月薪合计是多少" in model.prompts[0]


def test_invalid_plan_falls_back_to_heuristics(hr_workspace):
    config, build = hr_workspace
    model = RoutedModel(plan={"intent": "nonsense"})
    response = run_assistant(
        "住宿报销需要哪些材料？", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.intent == "documents"
    assert response.status == "ok"


def test_a_deleted_workspace_returns_a_friendly_error(hr_workspace):
    """浏览器标签页可能还指着一个已被删除的工作区。"""
    from bi_agent.workspaces import delete_workspace

    config, build = hr_workspace
    delete_workspace(config.workspace_dir, build.workspace.workspace_id)
    model = RoutedModel(plan={"intent": "query"})
    response = run_assistant(
        "公司月薪合计是多少", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "error"
    assert "工作区" in response.answer
    assert model.roles == []


def test_listing_workspaces_skips_a_broken_database(hr_workspace, tmp_path):
    from pathlib import Path

    from bi_agent.workspaces import list_workspaces

    config, build = hr_workspace
    broken = Path(config.workspace_dir) / "broken-one"
    broken.mkdir(parents=True, exist_ok=True)
    (broken / "workspace.db").write_bytes(b"not a sqlite database")
    listed = {item.workspace_id for item in list_workspaces(config.workspace_dir)}
    assert build.workspace.workspace_id in listed
    assert "broken-one" not in listed


def test_advice_without_a_period_uses_the_playbook(hr_workspace):
    """纯建议类问题不应去跑 SQL。"""
    config, build = hr_workspace
    model = RoutedModel(plan={"intent": "advise"})
    response = run_assistant(
        "给我几个提高销售额的办法", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "ok"
    assert response.intent == "advise"
    assert "运营手册" in response.answer
    assert "适用：" in response.answer
    assert model.roles == ["supervisor"]


def test_advice_with_a_period_analyses_first_then_advises(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    model = RoutedModel(
        plan={"intent": "advise"},
        sql={"sql": f'SELECT ROUND(SUM("monthly_salary"), 2) AS total FROM "{employees}"'},
    )
    response = run_assistant(
        "针对 2018 年 1 月的月薪情况，我该怎样提升销售额",
        workspace=build.workspace,
        model=model,
        workspace_dir=config.workspace_dir,
    )
    assert response.status == "ok"
    assert "804,500" in response.answer          # 取数部分确实执行了
    assert "运营手册" in response.answer          # 建议部分也追加上了
    assert model.roles == ["supervisor", "sql"]


def test_auto_capture_freezes_the_measure_and_reports_it(hr_workspace):
    """第一次回答会固定口径，之后每次都复用它，并在答案里写明。"""
    from bi_agent.memory import MetricMemory, load

    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    model = RoutedModel(
        plan={"intent": "query"},
        sql={"sql": f'SELECT ROUND(SUM("monthly_salary"), 2) AS 销售额 FROM "{employees}"'},
    )
    response = run_assistant(
        "公司销售额合计是多少", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "ok"
    assert "口径：" in response.answer
    stored = load(build.workspace.db_path)
    assert stored["销售额"].expression == "SUM(monthly_salary)"
    assert stored["销售额"].source == "auto"

    # 第二次请求会收到已固化的定义，并被要求复用它。
    second = RoutedModel(
        plan={"intent": "query"},
        sql={"sql": f'SELECT ROUND(SUM("monthly_salary"), 2) AS 销售额 FROM "{employees}"'},
    )
    run_assistant(
        "公司销售额合计是多少", workspace=build.workspace, model=second, workspace_dir=config.workspace_dir
    )
    assert any("Confirmed metric definitions" in prompt for prompt in second.prompts)


def test_a_user_definition_is_never_overwritten_by_capture(hr_workspace):
    from bi_agent.memory import MetricMemory, load, save

    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    save(build.workspace.db_path, MetricMemory("销售额", "SUM(人工核对过)", source="user", version=1))
    model = RoutedModel(
        plan={"intent": "query"},
        sql={"sql": f'SELECT ROUND(SUM("monthly_salary"), 2) AS 销售额 FROM "{employees}"'},
    )
    run_assistant(
        "公司销售额合计是多少", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    stored = load(build.workspace.db_path)["销售额"]
    assert stored.expression == "SUM(人工核对过)"
    assert stored.source == "user"


def test_conversation_history_reaches_the_supervisor(hr_workspace):
    config, build = hr_workspace
    model = RoutedModel(plan={"intent": "clarify", "clarify": "请补充范围。"})
    run_assistant(
        "那 12 月呢",
        workspace=build.workspace,
        model=model,
        workspace_dir=config.workspace_dir,
        history=[{"question": "公司月薪合计是多少", "answer": "804,500"}],
    )
    assert any("公司月薪合计是多少" in prompt for prompt in model.prompts)


def test_a_range_question_names_the_whole_range(hr_workspace):
    """跨多个月的合计，不能只用第一个月来标注。"""
    from bi_agent.agents.supervisor import _question_period

    assert _question_period("2017年8月至2018年1月的销售额合计是多少") == "2017 年 8 月 至 2018 年 1 月"
    assert _question_period("2017-08 到 2018-01 的合计") == "2017-08 至 2018-01"
    assert _question_period("2018年2月至4月的订单量") == "2018 年 2 月 至 2018 年 4 月"
    assert _question_period("2018年1月的销售额") == "2018 年 1 月"

    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    model = RoutedModel(
        plan={"intent": "query"},
        sql={"sql": f'SELECT ROUND(SUM("monthly_salary"), 2) AS total FROM "{employees}"'},
    )
    response = run_assistant(
        "2017年8月至2018年1月的月薪合计是多少",
        workspace=build.workspace,
        model=model,
        workspace_dir=config.workspace_dir,
    )
    assert "2017 年 8 月 至 2018 年 1 月" in response.answer
    assert "2017 年 8 月的汇总结果" not in response.answer


def test_a_missing_subject_is_refused_with_the_schema(hr_workspace):
    """没有库存数据时，应如实说明原因，而不是给一段空建议。"""
    config, build = hr_workspace
    model = RoutedModel(plan={"intent": "advise"})
    response = run_assistant(
        "公司库存周转该怎么办",
        workspace=build.workspace,
        model=model,
        workspace_dir=config.workspace_dir,
    )
    assert response.status == "clarify"
    assert "「库存」" in response.answer
    assert "没有" in response.answer
    assert "当前工作区覆盖" in response.answer
    assert model.roles == ["supervisor"]  # 完全没有走到取数


def test_a_present_subject_is_not_blocked(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    model = RoutedModel(
        plan={"intent": "query"},
        sql={"sql": f'SELECT ROUND(SUM("monthly_salary"), 2) AS total FROM "{employees}"'},
    )
    response = run_assistant(
        "员工月薪合计是多少",
        workspace=build.workspace,
        model=model,
        workspace_dir=config.workspace_dir,
    )
    assert response.status == "ok"
    assert "804,500" in response.answer


def test_budget_questions_do_not_enter_the_sales_playbook():
    assert heuristic_plan("2018年度支出超预算该怎么办").intent != "advise"
    assert heuristic_plan("销售额怎么提升").intent == "advise"


def test_a_model_failure_keeps_its_reason(hr_workspace):
    """余额不足不能被说成"服务暂时不可用"，否则用户不知道该充值。"""
    from bi_agent.models import ModelError

    class FailingModel:
        def complete(self, prompt):
            if prompt.startswith("You are the supervisor"):
                return ModelResponse(payload={"intent": "query"})
            raise ModelError("DeepSeek 账户余额不足，请检查账户。", code="model_balance")

    config, build = hr_workspace
    response = run_assistant(
        "公司月薪合计是多少",
        workspace=build.workspace,
        model=FailingModel(),
        workspace_dir=config.workspace_dir,
    )
    assert response.status == "error"
    assert "余额" in response.answer
    assert "暂时不可用" not in response.answer


def test_model_timeout_is_not_reported_as_a_query_timeout(hr_workspace):
    """模型超时和数据查询超时是两件事，提示语不能混。"""
    from bi_agent.models import ModelError

    class SlowModel:
        def complete(self, prompt):
            if prompt.startswith("You are the supervisor"):
                return ModelResponse(payload={"intent": "query"})
            raise ModelError("DeepSeek 请求超时，请稍后重试。", code="model_timeout")

    config, build = hr_workspace
    response = run_assistant(
        "公司月薪合计是多少",
        workspace=build.workspace,
        model=SlowModel(),
        workspace_dir=config.workspace_dir,
    )
    assert "DeepSeek" in response.answer
    assert "缩小时间范围" not in response.answer


def test_empty_question_is_clarified_without_calling_any_agent(hr_workspace):
    config, build = hr_workspace
    model = RoutedModel(plan={"intent": "query"})
    response = run_assistant(
        "   ", workspace=build.workspace, model=model, workspace_dir=config.workspace_dir
    )
    assert response.status == "clarify"
    assert model.roles == []


def test_cross_dataset_case_file_is_complete():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "evals" / "cross" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    assert len(cases) == 36
    assert {case["dataset"] for case in cases} == {"hr", "shop"}
    assert len({case["id"] for case in cases}) == 36
    assert all(case["expect"]["type"] in {"scalar", "row_sum", "contains", "status"} for case in cases)
    assert sum(1 for case in cases if case["category"] == "boundary") == 3
    assert sum(1 for case in cases if case["category"] == "doc") == 6


def test_case_placeholders_resolve_against_a_real_workspace(hr_workspace):
    from evals.cross_eval import fill_sql, table_tokens

    config, build = hr_workspace
    tokens = table_tokens(build.workspace)
    assert "employees" in tokens and "departments" in tokens
    sql = fill_sql("SELECT COUNT(*) FROM {employees}", tokens)
    assert "{" not in sql
    assert tokens["employees"] in sql
