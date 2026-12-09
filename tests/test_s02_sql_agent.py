"""S2 acceptance: read-only guard and the RAG + SQL specialist subgraph."""

import pytest

from bi_agent.agents.sql_agent import MAX_ATTEMPTS, build_prompt, run_sql_agent
from bi_agent.models import ModelResponse
from bi_agent.state import RagContext
from bi_agent.tools.sql_guard import (
    SqlFailure,
    SqlRejected,
    SqlSchemaError,
    SqlSyntaxError,
    classify,
    column_catalog,
    execute_readonly_sql,
    user_tables,
    validate_sql,
)


class RecordingModel:
    """Returns scripted payloads and keeps every prompt it received."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> ModelResponse:
        self.prompts.append(prompt)
        if not self.payloads:
            raise AssertionError("model was called more often than scripted")
        return ModelResponse(payload=self.payloads.pop(0))


def table_with(build, column: str) -> str:
    for table in build.tables:
        if any(item.name == column for item in table.columns):
            return table.table_name
    raise AssertionError(f"no table exposes column {column}")


def ask(build, config, question, payloads, **kwargs):
    model = RecordingModel(payloads)
    result = run_sql_agent(
        question,
        model=model,
        workspace_id=build.workspace.workspace_id,
        workspace_dir=config.workspace_dir,
        db_path=build.workspace.db_path,
        **kwargs,
    )
    return result, model


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE t1_departments",
        "DELETE FROM t1_departments",
        "UPDATE t1_departments SET headcount_target = 0",
        "INSERT INTO t1_departments VALUES ('X')",
        "PRAGMA table_info(t1_departments)",
        'SELECT COUNT(*) FROM "t1_departments"; SELECT 1',
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT * FROM r",
        "SELECT name FROM sqlite_master",
        "SELECT * FROM _bi_meta",
        'ATTACH DATABASE "other.db" AS other',
        "SELECT 1",
    ],
)
def test_guard_rejects_policy_violations(hr_workspace, sql):
    config, build = hr_workspace
    allowed = user_tables(build.workspace.db_path)
    with pytest.raises(SqlRejected):
        validate_sql(sql, allowed)


def test_guard_rejects_unknown_columns_instead_of_summing_a_string(hr_workspace):
    """SQLite turns an unknown "quoted" identifier into a string literal."""
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    allowed = user_tables(build.workspace.db_path)
    catalog = column_catalog(build.workspace.db_path)

    with pytest.raises(SqlSchemaError):
        validate_sql(f'SELECT SUM("salary") FROM "{employees}"', allowed, catalog)
    with pytest.raises(SqlSchemaError) as caught:
        execute_readonly_sql(build.workspace.db_path, f'SELECT SUM("salary") FROM "{employees}"')
    assert classify(caught.value) == ("retry", "fixable_schema")


def test_guard_allows_join_group_by_and_cte(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    departments = table_with(build, "department_name")
    allowed = user_tables(build.workspace.db_path)
    joined = (
        f'SELECT d."department_name", AVG(e."monthly_salary") AS avg_salary '
        f'FROM "{employees}" e JOIN "{departments}" d ON e."department_id" = d."department_id" '
        f'GROUP BY d."department_name"'
    )
    validate_sql(joined, allowed)
    cte = f'WITH pay AS (SELECT "monthly_salary" FROM "{employees}") SELECT SUM("monthly_salary") FROM pay'
    validate_sql(cte, allowed)


def test_guard_rejects_tables_outside_the_workspace(hr_workspace):
    config, build = hr_workspace
    allowed = user_tables(build.workspace.db_path)
    with pytest.raises(SqlRejected) as caught:
        validate_sql("SELECT * FROM olist_orders", allowed)
    assert "未授权" in str(caught.value)


def test_execute_reports_truncation_and_timing(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    rows = execute_readonly_sql(
        build.workspace.db_path, f'SELECT "employee_id" FROM "{employees}" ORDER BY 1', max_rows=5
    )
    assert rows.truncated is True
    assert rows.row_count == 5
    assert rows.columns == ("employee_id",)
    assert rows.elapsed_ms >= 0


def test_timeout_is_classified(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    heavy = (
        f'SELECT COUNT(*) FROM "{employees}" a, "{employees}" b, "{employees}" c, "{employees}" d'
    )
    with pytest.raises(SqlFailure) as caught:
        execute_readonly_sql(build.workspace.db_path, heavy, timeout=0.01)
    assert caught.value.category == "timeout"
    assert classify(caught.value) == ("error", "timeout")


def test_classify_maps_each_failure_family():
    assert classify(SqlRejected("x")) == ("rejected", "security_blocked")
    assert classify(SqlSyntaxError("x")) == ("retry", "fixable_syntax")
    assert classify(SqlFailure("schema", "no such column: y")) == ("retry", "fixable_schema")
    assert classify(SqlFailure("service", "disk issue")) == ("error", "service")


def test_sql_agent_repairs_a_bad_column_once(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    good = f'SELECT ROUND(SUM("monthly_salary"), 2) AS total FROM "{employees}"'
    result, model = ask(
        build,
        config,
        "公司月薪总额是多少",
        [
            {"sql": f'SELECT SUM("salary") FROM "{employees}"'},
            {"sql": good},
        ],
    )
    assert result.status == "ok", result.error_message
    assert result.attempts == 2
    assert round(float(result.result.rows[0][0]), 2) == 804500.00
    assert "previous attempt failed" in model.prompts[1]
    assert "salary" in model.prompts[1]  # the failing column is quoted back to the model


def test_sql_agent_stops_at_the_retry_limit(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    bad = {"sql": f'SELECT SUM("salary") FROM "{employees}"'}
    result, model = ask(build, config, "月薪总额", [bad] * MAX_ATTEMPTS)
    assert result.status == "error"
    assert result.error_code == "fixable_schema"
    assert result.attempts == MAX_ATTEMPTS
    assert len(model.prompts) == MAX_ATTEMPTS


def test_sql_agent_refuses_a_write_request_without_executing(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    result, model = ask(build, config, "把所有月薪改成 0", [{"sql": f'DELETE FROM "{employees}"'}])
    assert result.status == "rejected"
    assert result.error_code == "security_blocked"
    assert result.attempts == 1
    assert result.result is None
    assert len(model.prompts) == 1


def test_sql_agent_never_retries_a_policy_rejection(hr_workspace):
    config, build = hr_workspace
    result, model = ask(build, config, "删掉部门表", [{"sql": "DROP TABLE t1_departments"}])
    assert result.status == "rejected"
    assert len(model.prompts) == 1


@pytest.mark.parametrize("case", ["count_all", "sum_salary", "active_only", "budget_total"])
def test_sql_agent_answers_hr_questions(hr_workspace, case):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    budget = table_with(build, "annual_budget")
    scripts = {
        "count_all": (
            f'SELECT COUNT(*) AS n FROM "{employees}"',
            lambda value: value == 40,
        ),
        "sum_salary": (
            f'SELECT ROUND(SUM("monthly_salary"), 2) AS total FROM "{employees}"',
            lambda value: round(float(value), 2) == 804500.00,
        ),
        "active_only": (
            f"SELECT COUNT(*) AS n FROM \"{employees}\" WHERE \"status\" = '在职'",
            lambda value: value == 34,
        ),
        "budget_total": (
            f'SELECT ROUND(SUM("annual_budget"), 2) AS total FROM "{budget}"',
            lambda value: round(float(value), 2) == 5260000.00,
        ),
    }
    sql, check = scripts[case]
    result, _ = ask(build, config, f"HR 问题 {case}", [{"sql": sql}])
    assert result.status == "ok", result.error_message
    assert result.result is not None
    assert check(result.result.rows[0][0])
    assert result.result.sql == sql


def test_prompt_carries_schema_but_not_raw_rows(hr_workspace):
    config, build = hr_workspace
    employees = table_with(build, "monthly_salary")
    rag = RagContext(tables=(), docs=(), embedder="local")
    prompt = build_prompt("有多少员工", rag, [employees])
    assert employees in prompt
    assert "有多少员工" in prompt
    assert "_bi_" in prompt  # the rule forbidding metadata tables is stated
    assert "张伟" not in prompt


def test_detail_mode_asks_for_row_level_data():
    rag = RagContext(tables=(), docs=(), embedder="local")
    aggregate = build_prompt("问题", rag, ["t1"])
    detailed = build_prompt("问题", rag, ["t1"], detail=True)
    assert "Prefer aggregation" in aggregate
    assert "row-level detail" in detailed
    assert "Prefer aggregation" not in detailed


def test_document_only_workspace_asks_for_a_table(hr_workspace):
    config, build = hr_workspace
    from bi_agent.workspaces import create_workspace

    docs = create_workspace(
        [("policy.md", "住宿报销需要发票。".encode("utf-8"))], config, workspace_id="docsonly"
    )
    result, model = ask(docs, config, "住宿报销需要什么", [])
    assert result.status == "clarify"
    assert model.prompts == []
