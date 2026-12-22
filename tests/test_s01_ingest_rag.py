"""S1 验收：通用数据接入、结构剖析与检索基础层。"""

import shutil
import sqlite3
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from openpyxl import Workbook

from bi_agent.config import Config
from bi_agent.ingestion.doc_loader import load_documents, read_documents, split_passages
from bi_agent.ingestion.profiler import read_profiles
from bi_agent.ingestion.sources import SourceError, normalise_sources
from bi_agent.ingestion.table_loader import infer_types, ingest_tabular_files, normalise_column
from bi_agent.rag.embedding import (
    DashScopeEmbedder,
    EmbeddingError,
    LocalHashingEmbedder,
    prepare_embedder,
    probe,
)
from bi_agent.rag.retriever import retrieve_rag_context
from bi_agent.workspaces import create_workspace, delete_workspace, list_workspaces, rebuild_index


def make_config(tmp_path, **overrides) -> Config:
    values = dict(
        db_path=tmp_path / "unused.db",
        trace_path=tmp_path / "trace.jsonl",
        base_url="https://example.invalid",
        model="fake",
        api_key="",
        workspace_dir=tmp_path / "workspaces",
        embedding_backend="local",
    )
    values.update(overrides)
    return Config(**values)


EMPLOYEES = (
    "员工编号,姓名,部门编号,入职日期,月薪,在职状态\n"
    "E001,张三,D01,2020-03-01,25000.50,在职\n"
    "E002,李四,D02,2021-07-15,18000,在职\n"
    "E003,王五,D01,2019-01-20,32000,离职\n"
).encode("utf-8")
DEPARTMENTS = (
    "部门编号,部门名称,年度预算\n"
    "D01,研发部,1200000\n"
    "D02,销售部,800000\n"
).encode("utf-8")
POLICY = (
    "差旅制度\n"
    "住宿报销需要住宿发票和付款记录。\n"
    "一线城市每晚住宿上限 600 元，其他城市 400 元。\n"
    "年度预算超支 10% 以上需财务部审批。\n"
).encode("utf-8")


def test_csv_ingest_types_and_profile(tmp_path):
    db = tmp_path / "ws.db"
    result = ingest_tabular_files(
        [("employees.csv", EMPLOYEES), ("departments.csv", DEPARTMENTS)], db
    )
    assert db.is_file()
    assert [profile.table_name for profile in result.tables] == ["t1_employees", "t2_departments"]

    employees = result.tables[0]
    kinds = {column.name: column.logical_type for column in employees.columns}
    assert kinds["员工编号"] == "identifier"  # 编码类字段保持文本形态
    assert kinds["入职日期"] == "date"        # 库里存为 TEXT，但逻辑上是日期
    assert kinds["月薪"] == "number"
    assert kinds["在职状态"] == "text"
    assert employees.row_count == 3

    departments = result.tables[1]
    budget = next(column for column in departments.columns if column.name == "年度预算")
    assert budget.logical_type == "integer"
    assert budget.minimum == "800000"


def test_leading_zero_codes_stay_text(tmp_path):
    payload = "编号,数量\n00123,5\n00456,7\n".encode("utf-8")
    result = ingest_tabular_files([("codes.csv", payload)], tmp_path / "codes.db")
    columns = {column.name: column.logical_type for column in result.tables[0].columns}
    assert columns["编号"] == "identifier"
    assert columns["数量"] == "integer"


def test_gbk_csv_and_zip_document_are_accepted(tmp_path):
    gbk = "部门,成本\n研发,120.25\n销售,60\n".encode("gb18030")
    archive = BytesIO()
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("成本/部门.csv", gbk)
        bundle.writestr("制度/报销.md", "住宿报销需要发票。".encode("utf-8"))
    build = create_workspace([("资料.zip", archive.getvalue())], make_config(tmp_path))
    assert build.workspace.table_count == 1
    assert build.workspace.doc_count == 1
    assert "成本/部门.csv" in build.workspace.sources or any(
        "部门.csv" in table.source for table in build.tables
    )
    assert build.passages[0].source.endswith("报销.md")


def test_unsafe_archive_member_is_rejected(tmp_path):
    archive = BytesIO()
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape.csv", "a,b\n1,2\n")
    with pytest.raises(SourceError):
        create_workspace([("evil.zip", archive.getvalue())], make_config(tmp_path))


def test_headers_are_normalised_without_losing_alias(tmp_path):
    payload = " 部门 ,部门,2024 年成本 \n 研发 ,销售,100\n".encode("utf-8")
    result = ingest_tabular_files([("odd.csv", payload)], tmp_path / "odd.db")
    names = [column.name for column in result.tables[0].columns]
    assert names == ["部门", "部门_2", "c_2024_年成本"]
    assert len(set(names)) == len(names)


def test_normalise_column_rules():
    used: set[str] = set()
    assert normalise_column("Order ID", 1, used) == "Order_ID"
    assert normalise_column("order id", 2, used) == "order_id_2"
    assert normalise_column("   ", 3, used) == "col_3"
    assert normalise_column("2024年", 4, used) == "c_2024年"


def test_infer_types_degrades_on_noise():
    rows = [["1", "1.5", "2020-01-01", "abc"], ["2", "总", "2020-02-01", "def"]]
    assert infer_types(rows, 4) == ["integer", "text", "date", "text"]


def test_excel_multi_sheet_becomes_multiple_tables(tmp_path):
    book = Workbook()
    first = book.active
    first.title = "差旅报销"
    first.append(["单号", "金额"])
    first.append(["X1", 120.5])
    second = book.create_sheet("部门预算")
    second.append(["部门", "预算"])
    second.append(["研发", 900000])
    payload = BytesIO()
    book.save(payload)
    result = ingest_tabular_files([("费用.xlsx", payload.getvalue())], tmp_path / "xlsx.db")
    assert len(result.tables) == 2
    assert "差旅报销" in result.tables[0].source
    assert "部门预算" in result.tables[1].source


def test_join_hints_link_shared_identifier(tmp_path):
    result = ingest_tabular_files(
        [("employees.csv", EMPLOYEES), ("departments.csv", DEPARTMENTS)], tmp_path / "join.db"
    )
    hints = [hint for table in result.tables for hint in table.join_hints]
    assert any("部门编号" in hint for hint in hints)
    assert any("样本可关联" in hint for hint in hints)


def test_split_passages_keeps_line_locations():
    text = "\n".join(f"第 {index} 行内容" for index in range(1, 60))
    chunks = list(split_passages(text))
    assert chunks
    assert all(len(chunk) <= 900 for _, chunk in chunks)
    assert chunks[0][0].startswith("第 1")
    assert load_documents([("doc.md", text.encode())])[0].source == "doc.md"


def test_markdown_headings_start_new_passages():
    text = "# 制度\n## 一、总则\n员工应遵守制度。\n## 二、报销\n报销凭证需提供发票。\n## 三、考勤\n每天九点上班。\n"
    chunks = list(split_passages(text))
    assert len(chunks) == 3
    assert chunks[0][0] == "第 1–3 行"
    assert chunks[1][0] == "第 4–5 行"
    assert "报销" in chunks[1][1] and "总则" not in chunks[1][1]
    assert "考勤" in chunks[2][1] and "报销" not in chunks[2][1]


def test_local_embedder_is_deterministic_and_normalised():
    embedder = LocalHashingEmbedder(256)
    first = embedder.embed(["成本 汇总 部门"])[0]
    second = LocalHashingEmbedder(256).embed(["成本 汇总 部门"])[0]
    assert first == second
    assert len(first) == 256
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9
    assert embedder.embed(["完全不同的话题"])[0] != first


class _EmbeddingItem:
    def __init__(self, index, embedding):
        self.index = index
        self.embedding = embedding


class _EmbeddingResponse:
    def __init__(self, items):
        self.data = items


class _FakeEmbeddings:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return _EmbeddingResponse([_EmbeddingItem(i, self.outcome) for i, _ in enumerate(kwargs["input"])])


class _FakeClient:
    def __init__(self, outcome):
        self.embeddings = _FakeEmbeddings(outcome)


def test_dashscope_quota_failure_is_classified_and_degrades():
    error = RuntimeError(
        "Error code: 400 - {'error': {'code': 'AllocationQuota.FreeTierOnly', 'message': 'Free quota exhausted.'}}"
    )
    embedder = DashScopeEmbedder("key", "https://example.invalid", "text-embedding-v3", client=_FakeClient(error))
    with pytest.raises(EmbeddingError) as caught:
        embedder.embed(["探针"])
    assert caught.value.code == "quota_exhausted"
    assert "免费额度" in caught.value.message

    status = probe(embedder)
    assert status.degraded is True
    assert status.backend == "local"


def test_dashscope_success_returns_normalised_vectors():
    embedder = DashScopeEmbedder(
        "key", "https://example.invalid", "text-embedding-v3", dimensions=4, client=_FakeClient([3.0, 0.0, 0.0, 0.0])
    )
    vectors = embedder.embed(["一段文字"])
    assert len(vectors) == 1 and len(vectors[0]) == 4


def test_prepare_embedder_falls_back_to_local_without_key(tmp_path):
    provider, status = prepare_embedder(make_config(tmp_path, embedding_backend="auto"), use_cache=False)
    assert provider.name == "local"
    assert status.dimensions == 1024


def test_vector_retrieval_and_keyword_fallback(tmp_path):
    config = make_config(tmp_path)
    build = create_workspace(
        [("employees.csv", EMPLOYEES), ("departments.csv", DEPARTMENTS), ("policy.md", POLICY)], config
    )
    assert build.workspace.index_status == "ok"
    embedder, status = prepare_embedder(config)
    assert embedder.name == "local"

    context = retrieve_rag_context(
        config.workspace_dir, build.workspace.workspace_id, "哪个部门年度预算最高", embedder=embedder, status=status
    )
    assert not context.degraded
    assert context.tables
    assert context.tables[0].table_name in {"t2_departments", "t1_employees"}
    assert "t2_departments" in context.table_names()

    fallback = retrieve_rag_context(
        config.workspace_dir, build.workspace.workspace_id, "住宿报销需要什么材料", embedder=None
    )
    assert fallback.degraded is True
    assert fallback.docs and "住宿" in fallback.docs[0].text


def test_retrieval_survives_a_missing_index(tmp_path):
    config = make_config(tmp_path)
    build = create_workspace([("policy.md", POLICY), ("employees.csv", EMPLOYEES)], config)
    from bi_agent.rag.vector_store import release_clients

    release_clients()
    shutil.rmtree(config.workspace_dir / build.workspace.workspace_id / "chroma")
    embedder, status = prepare_embedder(config)
    context = retrieve_rag_context(
        config.workspace_dir, build.workspace.workspace_id, "住宿报销", embedder=embedder, status=status
    )
    assert context.degraded is True
    assert context.docs


def test_workspaces_are_listed_newest_first(tmp_path):
    """侧栏按创建时间倒序，新建的工作区要出现在最前面。"""
    from bi_agent.workspaces import list_workspaces

    config = make_config(tmp_path)
    first = create_workspace([("employees.csv", EMPLOYEES)], config, workspace_id="older-one")
    second = create_workspace([("departments.csv", DEPARTMENTS)], config, workspace_id="newer-one")
    listed = [item.workspace_id for item in list_workspaces(config.workspace_dir)]
    assert listed == ["newer-one", "older-one"]
    assert second.workspace.created_at >= first.workspace.created_at


def test_workspace_rebuild_replaces_previous_snapshot(tmp_path):
    config = make_config(tmp_path)
    first = create_workspace([("employees.csv", EMPLOYEES)], config, workspace_id="hr")
    profiles = read_profiles(first.workspace.db_path)
    assert len(profiles) == 1

    second = create_workspace([("departments.csv", DEPARTMENTS)], config, workspace_id="hr")
    assert second.workspace.workspace_id == "hr"
    profiles = read_profiles(second.workspace.db_path)
    assert [profile.table_name for profile in profiles] == ["t1_departments"]
    assert list_workspaces(config.workspace_dir)[0].workspace_id == "hr"

    rebuilt = rebuild_index(config, "hr")
    assert rebuilt["status"] == "ok" and rebuilt["schema_chunks"] == 1
    assert delete_workspace(config.workspace_dir, "hr") is True
    assert list_workspaces(config.workspace_dir) == []


def test_document_only_workspace_is_allowed(tmp_path):
    config = make_config(tmp_path)
    build = create_workspace([("policy.md", POLICY)], config)
    assert build.workspace.table_count == 0
    assert build.workspace.doc_count >= 1
    context = retrieve_rag_context(
        config.workspace_dir, build.workspace.workspace_id, "住宿报销", embedder=None
    )
    assert context.docs


def test_documents_are_persisted_for_offline_retrieval(tmp_path):
    db = tmp_path / "docs.db"
    passages = load_documents([("policy.md", POLICY)])
    from bi_agent.ingestion.doc_loader import store_documents

    store_documents(db, passages)
    restored = read_documents(db)
    assert [item.doc_id for item in restored] == [item.doc_id for item in passages]
    assert restored[0].location.startswith("第 1")


def test_month_only_dates_keep_their_granularity(tmp_path):
    """只有月份的列必须保持 ``YYYY-MM``，不能被补成某月 1 日。"""
    payload = "月份,销售额\n2023-12,100\n2024-01,120\n2024-02,90\n".encode("utf-8")
    result = ingest_tabular_files([("monthly.csv", payload)], tmp_path / "month.db")
    column = next(c for c in result.tables[0].columns if c.name == "月份")
    assert column.logical_type == "date"
    assert column.minimum == "2023-12"
    assert column.maximum == "2024-02"

    import sqlite3

    with sqlite3.connect(result.db_path) as db:
        rows = db.execute(f'SELECT "月份" FROM "{result.tables[0].table_name}" ORDER BY 1').fetchall()
    assert [row[0] for row in rows] == ["2023-12", "2024-01", "2024-02"]


def test_inconsistent_column_count_is_rejected_with_a_notice(tmp_path):
    payload = "部门,成本\n研发,100\n销售,60,多余\n".encode("utf-8")
    with pytest.raises(SourceError, match="列数"):
        ingest_tabular_files([("bad.csv", payload)], tmp_path / "bad.db")


def test_sources_reject_path_traversal():
    with pytest.raises(SourceError):
        normalise_sources([("../secret.csv", b"a,b\n1,2\n")])


HR_DIR = Path(__file__).resolve().parents[1] / "data" / "samples" / "hr"


def _has_column(db, table: str, column: str) -> bool:
    return any(row[1] == column for row in db.execute(f'PRAGMA table_info("{table}")'))


@pytest.mark.skipif(not HR_DIR.is_dir(), reason="HR sample data is not present")
def test_cross_domain_hr_workspace_builds_profiles_and_indexes(tmp_path):
    """第二个行业的端到端验证：两张 CSV、一个双工作表 Excel 和一份制度文档，
    应当建出可剖析、可检索、可提问的工作区。
    """
    files = [
        (f"hr/{path.name}", path.read_bytes())
        for path in sorted(HR_DIR.iterdir())
        if path.suffix in {".csv", ".xlsx", ".md"}
    ]
    config = make_config(tmp_path)
    build = create_workspace(files, config)

    assert build.workspace.table_count == 4  # 员工表、部门表、两份费用工作表
    assert build.workspace.doc_count >= 1
    assert build.workspace.index_status == "ok"
    assert build.workspace.index_chunks["schema_chunks"] == 4

    employees = next(table for table in build.tables if table.source.endswith("employees.csv"))
    assert employees.row_count == 40
    salary = next(column for column in employees.columns if column.name == "monthly_salary")
    assert salary.logical_type == "number"
    assert float(salary.maximum) >= 40000
    hire_date = next(column for column in employees.columns if column.name == "hire_date")
    assert hire_date.logical_type == "date"

    hints = [hint for table in build.tables for hint in table.join_hints]
    assert any("department_id" in hint for hint in hints)
    assert any("employee_id" in hint for hint in hints)

    with sqlite3.connect(build.workspace.db_path) as db:
        salary_total = db.execute(f'SELECT SUM("monthly_salary") FROM "{employees.table_name}"').fetchone()[0]
        budget_tables = [
            table.table_name for table in build.tables if _has_column(db, table.table_name, "annual_budget")
        ]
        assert budget_tables, "部门预算工作表应被识别为独立数据表"
        budget_total = db.execute(f'SELECT SUM("annual_budget") FROM "{budget_tables[0]}"').fetchone()[0]
    assert round(salary_total, 2) == 804500.00
    assert round(budget_total, 2) == 5260000.00

    embedder, status = prepare_embedder(config)
    context = retrieve_rag_context(
        config.workspace_dir, build.workspace.workspace_id, "差旅住宿报销上限是多少", embedder=embedder, status=status
    )
    assert context.docs and any("住宿" in hit.text for hit in context.docs)
    assert context.tables
