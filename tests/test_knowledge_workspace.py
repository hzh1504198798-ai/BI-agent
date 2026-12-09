from io import BytesIO
from zipfile import ZipFile

import pytest
from openpyxl import Workbook
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from bi_agent.knowledge_files import load_knowledge
from bi_agent.knowledge_qa import ask_knowledge
from bi_agent.models import FakeModel


def _zip(files):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def test_zip_ingests_multiple_tables_and_rules_and_keeps_sources():
    payload = _zip({
        "staff/costs.csv": "部门,成本\n研发,120.25\n销售,60\n研发,45.75\n销售,\n",
        "policies/rules.md": "# 成本口径\n成本以财务入账金额为准，研发与销售分开统计。",
        "misc.txt": "年假使用规则以人力资源手册为准。",
    })
    base = load_knowledge([("部门数据.zip", payload)])
    assert len(base.tables) == 1 and len(base.passages) == 2
    assert base.tables[0].source == "部门数据.zip/staff/costs.csv"
    answer = ask_knowledge("按部门汇总成本并说明口径", base, model=FakeModel([{
        "intent": "aggregate", "table": "T1", "op": "sum", "column": "成本", "group_by": "部门",
        "answer": "成本以财务入账金额为准。", "citations": ["D1"],
    }]))
    assert answer.rows == (("研发", "166", 2, 2), ("销售", "60", 1, 2))
    assert "成本以财务入账金额为准。 [D1]" in answer.summary
    assert any("rules.md" in item.source for item in answer.evidence)
    assert any(item.id == "T1" for item in answer.evidence)


def test_rag_uses_retrieved_passages_and_rejects_fabricated_citations():
    base = load_knowledge([("报销.md", "住宿报销需要提供发票和付款记录。".encode())])
    good = ask_knowledge("住宿报销要什么凭证？", base, model=FakeModel([{
        "type": "documents", "answer": "需要发票和付款记录。", "citations": ["D1"],
    }]))
    bad = ask_knowledge("住宿报销要什么凭证？", base, model=FakeModel([{
        "intent": "documents", "answer": "可以报销一百万元。", "citations": ["D999"],
    }]))
    unknown = ask_knowledge("木星的海拔是多少？", base)
    assert good.summary == "需要发票和付款记录。" and good.evidence[0].id == "D1"
    assert "一百万元" not in bad.summary and bad.evidence[0].source == "报销.md"
    assert unknown.status == "no_evidence"


def test_ambiguous_table_scope_never_sums_multiple_sources_implicitly():
    content = "金额\n100\n200\n".encode()
    base = load_knowledge([("甲数据.csv", content), ("乙数据.csv", content)])
    answer = ask_knowledge("金额总和是多少？", base)
    assert answer.status == "clarify" and not answer.rows


def test_unsafe_archive_member_is_rejected():
    with pytest.raises(ValueError, match="路径"):
        load_knowledge([("材料.zip", _zip({"../outside.txt": "bad"}))])


def test_xlsx_docx_and_pdf_keep_sheet_paragraph_and_page_references():
    workbook = Workbook()
    workbook.active.title = "预算"
    workbook.active.append(["项目", "金额"])
    workbook.active.append(["设计", 100.50])
    workbook.create_sheet("执行").append(["状态", "工时"])
    xlsx = BytesIO()
    workbook.save(xlsx)
    docx = _zip({"word/document.xml": (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body><w:p><w:r><w:t>发票原件由财务存档。</w:t></w:r></w:p></w:body></w:document>'
    )})

    pdf = BytesIO()
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({
        NameObject("/F1"): DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                             NameObject("/Subtype"): NameObject("/Type1"),
                                             NameObject("/BaseFont"): NameObject("/Helvetica")}),
    })})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 25 100 Td (Budget approval requires a signature.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(pdf)

    base = load_knowledge([("项目.xlsx", xlsx.getvalue()), ("制度.docx", docx), ("Policy.pdf", pdf.getvalue())])
    assert not base.notices
    assert [table.source for table in base.tables] == ["项目.xlsx / 预算", "项目.xlsx / 执行"]
    assert base.tables[0].rows == (("设计", "100.5"),)
    assert ask_knowledge("发票怎样存档？", base).evidence[0].location == "第 1 段"
    assert ask_knowledge("budget approval signature", base).evidence[0].location == "第 1 页"


def test_grouped_calculation_is_available_without_model():
    base = load_knowledge([
        ("项目.tsv", "部门\t成本\n研发\t120\n研发\t20\n销售\t30\n".encode()),
        ("成本口径.txt", "成本按财务入账金额统计。".encode()),
    ])
    result = ask_knowledge("按部门汇总成本，并说明成本统计口径。", base)
    assert result.rows == (("研发", "140", 2, 2), ("销售", "30", 1, 1))
    assert [item.id for item in result.evidence] == ["T1", "D1"]
