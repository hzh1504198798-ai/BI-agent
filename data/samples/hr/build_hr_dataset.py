#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构造一套小而规整、可精确对账的人事（HR）合成数据集。

设计原则
--------
1. 完全确定性：不使用任何随机数，所有明细来自脚本内的常量表。
2. 关系一致：员工 -> 部门、报销 -> 员工、预算 -> 部门 均满足包含关系。
3. 业务自洽：职级与薪资区间匹配；每个部门各有 1 名离职员工；
   在职员工的报销日期不早于入职日期；住宿金额与员工所在城市的上限匹配，
   超标的三笔住宿报销均标记为“否”。
4. 字节级可复现：CSV 固定 utf-8（无 BOM）与 "\\n" 换行；XLSX 固定文档属性，
   并在保存后重写 ZIP 内各条目的时间戳。

住宿口径
--------
差旅报销按“一条 = 一晚/一程/一餐”的单据建模，因此住宿上限可直接用金额核对：
一线城市（北京/上海/深圳）不超过 600 元/晚，其他城市（杭州）不超过 400 元/晚。
出差目的地未单独建模，核验时以员工常驻城市作为城市口径。

用法
----
    python build_hr_dataset.py           # 生成全部数据文件
    python build_hr_dataset.py --check   # 只读回数据并打印核对结果
"""

from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

BASE_DIR = Path(__file__).resolve().parent
EMPLOYEES_CSV = BASE_DIR / "employees.csv"
DEPARTMENTS_CSV = BASE_DIR / "departments.csv"
EXPENSES_XLSX = BASE_DIR / "expenses.xlsx"
POLICY_MD = BASE_DIR / "hr_policy.md"

SHEET_TRAVEL = "差旅报销"
SHEET_BUDGET = "部门预算"

FIXED_ZIP_DT = (1980, 1, 1, 0, 0, 0)
FIXED_TIMESTAMP = datetime(2024, 1, 1, 0, 0, 0)
AUTHOR = "HR Dataset Builder"

CITY_HOTEL_LIMIT = {"北京": 600, "上海": 600, "深圳": 600, "杭州": 400}
JOB_LEVEL_BANDS = {
    "P1": (8000, 14000),
    "P2": (14000, 22000),
    "P3": (22000, 32000),
    "M1": (32000, 45000),
}

EMPLOYEE_COLUMNS = [
    "employee_id",
    "employee_name",
    "department_id",
    "hire_date",
    "job_level",
    "monthly_salary",
    "status",
    "city",
]
DEPARTMENT_COLUMNS = [
    "department_id",
    "department_name",
    "cost_center",
    "headcount_target",
]
TRAVEL_COLUMNS = [
    "expense_id",
    "employee_id",
    "expense_date",
    "category",
    "amount",
    "approved",
]
BUDGET_COLUMNS = ["department_id", "annual_budget"]

# (employee_id, employee_name, department_id, hire_date, job_level,
#  monthly_salary, status, city)
EMPLOYEE_ROWS = [
    ("E0001", "张伟", "D01", "2018-03-12", "M1", 42000.00, "在职", "北京"),
    ("E0002", "李娜", "D01", "2019-06-03", "P3", 28500.00, "在职", "北京"),
    ("E0003", "王强", "D01", "2018-11-19", "P3", 27000.00, "在职", "深圳"),
    ("E0004", "刘洋", "D01", "2020-02-17", "P2", 19500.00, "在职", "北京"),
    ("E0005", "陈静", "D01", "2021-05-10", "P2", 17800.00, "在职", "杭州"),
    ("E0006", "杨帆", "D01", "2019-09-23", "P2", 18800.00, "在职", "深圳"),
    ("E0007", "赵磊", "D01", "2022-07-04", "P1", 12500.00, "在职", "北京"),
    ("E0008", "黄敏", "D01", "2023-03-20", "P1", 11200.00, "在职", "杭州"),
    ("E0009", "周杰", "D01", "2024-06-11", "P1", 10800.00, "在职", "深圳"),
    ("E0010", "吴丹", "D01", "2018-08-06", "P2", 17200.00, "离职", "北京"),
    ("E0011", "徐涛", "D02", "2018-05-14", "M1", 38000.00, "在职", "上海"),
    ("E0012", "孙丽", "D02", "2019-10-08", "P3", 25800.00, "在职", "上海"),
    ("E0013", "马超", "D02", "2020-12-01", "P2", 20500.00, "在职", "北京"),
    ("E0014", "朱婷", "D02", "2021-09-15", "P2", 18200.00, "在职", "上海"),
    ("E0015", "胡军", "D02", "2019-04-22", "P2", 19200.00, "在职", "深圳"),
    ("E0016", "郭芳", "D02", "2022-11-07", "P1", 13000.00, "在职", "上海"),
    ("E0017", "何伟", "D02", "2023-08-28", "P1", 11800.00, "在职", "北京"),
    ("E0018", "高媛", "D02", "2021-01-25", "P1", 12200.00, "离职", "上海"),
    ("E0019", "林峰", "D03", "2019-02-18", "M1", 35000.00, "在职", "上海"),
    ("E0020", "罗颖", "D03", "2020-06-29", "P3", 24500.00, "在职", "北京"),
    ("E0021", "郑凯", "D03", "2021-03-08", "P2", 18500.00, "在职", "上海"),
    ("E0022", "梁雪", "D03", "2022-04-18", "P2", 16800.00, "在职", "杭州"),
    ("E0023", "谢晨", "D03", "2023-06-05", "P1", 12000.00, "在职", "深圳"),
    ("E0024", "宋佳", "D03", "2018-12-10", "P2", 17600.00, "离职", "上海"),
    ("E0025", "唐磊", "D04", "2018-07-02", "M1", 33000.00, "在职", "北京"),
    ("E0026", "许静", "D04", "2020-09-14", "P3", 23500.00, "在职", "北京"),
    ("E0027", "邓飞", "D04", "2021-12-06", "P2", 16500.00, "在职", "上海"),
    ("E0028", "冯丽", "D04", "2019-05-27", "P2", 17000.00, "在职", "深圳"),
    ("E0029", "曹阳", "D04", "2022-10-17", "P1", 11500.00, "离职", "北京"),
    ("E0030", "彭勇", "D05", "2018-01-15", "M1", 36000.00, "在职", "北京"),
    ("E0031", "苏娜", "D05", "2019-11-11", "P3", 25000.00, "在职", "上海"),
    ("E0032", "蒋涛", "D05", "2021-07-19", "P2", 18000.00, "在职", "深圳"),
    ("E0033", "韩梅", "D05", "2020-03-02", "P2", 17500.00, "在职", "北京"),
    ("E0034", "沈浩", "D05", "2023-04-24", "P1", 11000.00, "离职", "杭州"),
    ("E0035", "姚远", "D06", "2019-08-12", "M1", 32000.00, "在职", "杭州"),
    ("E0036", "卢婷", "D06", "2020-11-23", "P3", 22800.00, "在职", "杭州"),
    ("E0037", "崔健", "D06", "2021-06-08", "P2", 15800.00, "在职", "杭州"),
    ("E0038", "潘悦", "D06", "2022-02-14", "P2", 16200.00, "在职", "上海"),
    ("E0039", "范晓", "D06", "2023-09-19", "P1", 10500.00, "在职", "杭州"),
    ("E0040", "石晶", "D06", "2024-04-02", "P1", 9800.00, "离职", "杭州"),
]

# (department_id, department_name, cost_center, headcount_target)
DEPARTMENT_ROWS = [
    ("D01", "研发部", "CC-101", 10),
    ("D02", "销售部", "CC-102", 8),
    ("D03", "市场部", "CC-103", 6),
    ("D04", "人力资源部", "CC-104", 5),
    ("D05", "财务部", "CC-105", 5),
    ("D06", "客服部", "CC-106", 6),
]

# 一次出差 = 交通 + 住宿 + 餐饮 三条单据。
# (employee_id, expense_date, transport, hotel, meal, hotel_approved)
TRIP_ROWS = [
    ("E0011", "2024-01-16", 1450.50, 760.00, 168.50, False),
    ("E0013", "2024-01-29", 980.00, 480.00, 150.00, True),
    ("E0026", "2024-02-19", 1200.50, 520.00, 180.50, True),
    ("E0002", "2024-03-05", 1680.00, 600.00, 220.00, True),
    ("E0021", "2024-03-18", 860.50, 580.00, 140.50, True),
    ("E0006", "2024-04-08", 1320.00, 450.00, 130.00, True),
    ("E0022", "2024-04-22", 520.50, 460.00, 120.50, False),
    ("E0037", "2024-05-13", 380.00, 400.00, 110.00, True),
    ("E0012", "2024-05-27", 1560.50, 540.00, 190.50, True),
    ("E0003", "2024-06-11", 2240.00, 560.00, 210.00, True),
    ("E0033", "2024-06-24", 760.50, 880.00, 160.50, False),
    ("E0038", "2024-07-09", 1120.00, 600.00, 175.00, True),
    ("E0036", "2024-07-23", 460.50, 360.00, 105.50, True),
    ("E0004", "2024-08-06", 1880.00, 580.00, 200.00, True),
    ("E0015", "2024-08-20", 1420.50, 520.00, 165.50, True),
    ("E0039", "2024-09-03", 300.00, 340.00, 95.00, True),
    ("E0031", "2024-09-17", 1760.50, 560.00, 185.50, True),
    ("E0023", "2024-10-08", 1240.00, 480.00, 145.00, True),
    ("E0017", "2024-10-22", 1540.50, 600.00, 155.50, True),
    ("E0035", "2024-11-12", 420.00, 390.00, 100.00, True),
]

# (department_id, annual_budget)
BUDGET_ROWS = [
    ("D01", 1800000.00),
    ("D02", 1200000.00),
    ("D03", 900000.00),
    ("D04", 480000.00),
    ("D05", 520000.00),
    ("D06", 360000.00),
]

POLICY_TEXT = """# 人事管理制度

## 一、总则
本制度适用于公司全体正式员工。
员工应遵守国家法律法规和公司各项规章制度。
本制度由人力资源部负责解释与修订。

## 二、招聘与入职
新员工入职当日签收员工手册。
试用期为三个月，试用期工资按转正工资的 80% 发放。
入职材料包括身份证复印件、学历证明和银行卡信息。

## 三、薪酬管理
月度工资以自然月为周期核算，当月 15 日发放。
工资通过银行转账发放至员工本人账户。
员工对工资有异议，应在发放后 5 个工作日内提出。

## 四、差旅与报销
出差前须在系统中提交出差申请。
差旅住宿报销上限：一线城市每晚不超过 600 元，其他城市每晚不超过 400 元。
一线城市包括北京、上海、深圳。
差旅报销需在出行结束后 15 个工作日内提交，逾期不予受理。
报销凭证需要提供发票原件及付款记录。
交通费按实际发生金额报销，超标部分由个人承担。
餐饮补贴按每人每天 100 元标准执行。

## 五、预算管理
各部门于每年 12 月提交下一年度预算。
年度预算超支 10% 及以上的部门需提交书面说明并经财务部审批。
预算调整须经部门负责人和财务部共同确认。

## 六、考勤与休假
工作时间实行标准工时制。
员工请假须提前在系统中提交申请。
年假按工龄核定，入职满一年可享受年假。
加班须提前申请并记录工时。

## 七、离职管理
员工离职须提前 30 日提交书面申请。
离职交接完成后办理工资结算和社保转移。
离职员工须交回公司资产和门禁卡。

## 八、附则
本制度自发布之日起施行。
未尽事宜按公司相关规定执行。
"""

POLICY_CLAUSES = [
    "差旅住宿报销上限：一线城市每晚不超过 600 元，其他城市每晚不超过 400 元。",
    "差旅报销需在出行结束后 15 个工作日内提交，逾期不予受理。",
    "报销凭证需要提供发票原件及付款记录。",
    "年度预算超支 10% 及以上的部门需提交书面说明并经财务部审批。",
    "月度工资以自然月为周期核算，当月 15 日发放。",
]


def build_employees() -> pd.DataFrame:
    df = pd.DataFrame(EMPLOYEE_ROWS, columns=EMPLOYEE_COLUMNS)
    df["monthly_salary"] = df["monthly_salary"].astype(float)
    return df


def build_departments() -> pd.DataFrame:
    df = pd.DataFrame(DEPARTMENT_ROWS, columns=DEPARTMENT_COLUMNS)
    df["headcount_target"] = df["headcount_target"].astype("int64")
    return df


def build_expenses() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for employee_id, expense_date, transport, hotel, meal, hotel_ok in TRIP_ROWS:
        rows.append(
            {
                "employee_id": employee_id,
                "expense_date": expense_date,
                "category": "交通",
                "amount": transport,
                "approved": "是",
            }
        )
        rows.append(
            {
                "employee_id": employee_id,
                "expense_date": expense_date,
                "category": "住宿",
                "amount": hotel,
                "approved": "是" if hotel_ok else "否",
            }
        )
        rows.append(
            {
                "employee_id": employee_id,
                "expense_date": expense_date,
                "category": "餐饮",
                "amount": meal,
                "approved": "是",
            }
        )

    df = pd.DataFrame(rows)
    category_order = {"交通": 0, "住宿": 1, "餐饮": 2}
    df["_category_order"] = df["category"].map(category_order)
    df = (
        df.sort_values(
            ["expense_date", "employee_id", "_category_order"],
            kind="mergesort",
        )
        .drop(columns="_category_order")
        .reset_index(drop=True)
    )
    df.insert(0, "expense_id", [f"X{i:04d}" for i in range(1, len(df) + 1)])
    return df[TRAVEL_COLUMNS]


def build_budget() -> pd.DataFrame:
    df = pd.DataFrame(BUDGET_ROWS, columns=BUDGET_COLUMNS)
    df["annual_budget"] = df["annual_budget"].astype(float)
    return df


def validate(
    employees: pd.DataFrame,
    departments: pd.DataFrame,
    travel: pd.DataFrame,
    budget: pd.DataFrame,
) -> None:
    """在写盘前校验结构、范围和全部业务约束。"""
    assert list(employees.columns) == EMPLOYEE_COLUMNS
    assert list(departments.columns) == DEPARTMENT_COLUMNS
    assert list(travel.columns) == TRAVEL_COLUMNS
    assert list(budget.columns) == BUDGET_COLUMNS

    assert len(employees) == 40
    assert len(departments) == 6
    assert len(travel) == 60
    assert len(budget) == 6

    assert employees["employee_id"].is_unique
    assert set(employees["employee_id"]) == {f"E{i:04d}" for i in range(1, 41)}
    assert set(departments["department_id"]) == {f"D{i:02d}" for i in range(1, 7)}
    assert travel["expense_id"].is_unique
    assert set(travel["expense_id"]) == {f"X{i:04d}" for i in range(1, 61)}

    # 外键包含关系
    assert set(employees["department_id"]) <= set(departments["department_id"])
    assert set(travel["employee_id"]) <= set(employees["employee_id"])
    assert set(budget["department_id"]) <= set(departments["department_id"])

    # 员工字段范围
    assert employees["monthly_salary"].between(8000, 45000).all()
    assert set(employees["job_level"]) <= {"P1", "P2", "P3", "M1"}
    for level, (low, high) in JOB_LEVEL_BANDS.items():
        level_salaries = employees.loc[
            employees["job_level"] == level, "monthly_salary"
        ]
        assert not level_salaries.empty, level
        assert level_salaries.between(low, high).all(), level
    assert set(employees["status"]) <= {"在职", "离职"}
    assert set(employees["city"]) <= set(CITY_HOTEL_LIMIT)
    assert (employees["hire_date"] >= "2018-01-01").all()
    assert (employees["hire_date"] <= "2024-12-31").all()
    assert employees["status"].value_counts().to_dict() == {"在职": 34, "离职": 6}

    # 部门字段范围
    assert departments["headcount_target"].between(5, 12).all()
    expected_cost_center = departments["department_id"].str[1:].astype(int).map(
        lambda number: f"CC-{100 + number}"
    )
    assert (departments["cost_center"] == expected_cost_center).all()
    assert (
        departments.set_index("department_id")["headcount_target"]
        == employees.groupby("department_id").size()
    ).all()

    # 报销字段范围
    assert set(travel["category"]) == {"交通", "住宿", "餐饮"}
    assert set(travel["approved"]) <= {"是", "否"}
    assert travel["amount"].between(80, 6000).all()
    assert (travel["expense_date"] >= "2024-01-01").all()
    assert (travel["expense_date"] <= "2024-12-31").all()

    merged = travel.merge(
        employees[["employee_id", "hire_date", "city"]],
        on="employee_id",
        how="left",
        validate="many_to_one",
    )
    assert merged["hire_date"].notna().all()
    assert (merged["expense_date"] >= merged["hire_date"]).all()

    hotels = merged[merged["category"] == "住宿"].copy()
    hotels["limit"] = hotels["city"].map(CITY_HOTEL_LIMIT)
    approved_hotels = hotels[hotels["approved"] == "是"]
    assert (approved_hotels["amount"] <= approved_hotels["limit"]).all()
    rejected_hotels = hotels[hotels["approved"] == "否"]
    assert (rejected_hotels["amount"] > rejected_hotels["limit"]).all()

    assert budget["annual_budget"].between(200000, 2000000).all()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format="%.2f",
    )


def _style_sheet(
    worksheet,
    decimal_columns: tuple[int, ...],
    widths: dict[int, float],
) -> None:
    header_fill = PatternFill("solid", fgColor="DDEBF7")
    header_font = Font(bold=True)
    for cell in worksheet[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for column, width in widths.items():
        worksheet.column_dimensions[get_column_letter(column)].width = width
    for row in range(2, worksheet.max_row + 1):
        for column in decimal_columns:
            worksheet.cell(row=row, column=column).number_format = "0.00"
    worksheet.freeze_panes = "A2"


def _normalize_core_xml(data: bytes) -> bytes:
    """固定 core.xml 中的创建/修改时间（openpyxl 保存时会重写 modified）。"""
    text = data.decode("utf-8")
    text = re.sub(
        r"(<dcterms:created[^>]*>).*?(</dcterms:created>)",
        r"\g<1>2024-01-01T00:00:00Z\g<2>",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"(<dcterms:modified[^>]*>).*?(</dcterms:modified>)",
        r"\g<1>2024-01-01T00:00:00Z\g<2>",
        text,
        flags=re.DOTALL,
    )
    return text.encode("utf-8")


def _normalize_xlsx(path: Path) -> None:
    """重写 XLSX 的 ZIP 容器，固定时间戳，保证字节级可复现。"""
    with zipfile.ZipFile(path, "r") as source:
        entries = [
            (info.filename, source.read(info.filename)) for info in source.infolist()
        ]

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for name, data in entries:
            if name == "docProps/core.xml":
                data = _normalize_core_xml(data)
            info = zipfile.ZipInfo(name, date_time=FIXED_ZIP_DT)
            info.create_system = 0
            info.external_attr = 0o600 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            target.writestr(info, data)


def write_xlsx(travel: pd.DataFrame, budget: pd.DataFrame, path: Path) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        travel.to_excel(writer, sheet_name=SHEET_TRAVEL, index=False)
        budget.to_excel(writer, sheet_name=SHEET_BUDGET, index=False)

        workbook = writer.book
        workbook.properties.creator = AUTHOR
        workbook.properties.lastModifiedBy = AUTHOR
        workbook.properties.title = "HR 合成数据集"
        workbook.properties.subject = "BI 智能体跨行业通用性验证数据"
        workbook.properties.created = FIXED_TIMESTAMP
        workbook.properties.modified = FIXED_TIMESTAMP

        _style_sheet(
            writer.sheets[SHEET_TRAVEL],
            decimal_columns=(5,),
            widths={1: 11, 2: 12, 3: 13, 4: 9, 5: 11, 6: 9},
        )
        _style_sheet(
            writer.sheets[SHEET_BUDGET],
            decimal_columns=(2,),
            widths={1: 14, 2: 16},
        )

    _normalize_xlsx(path)


def write_policy(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(POLICY_TEXT)


def generate() -> None:
    employees = build_employees()
    departments = build_departments()
    travel = build_expenses()
    budget = build_budget()
    validate(employees, departments, travel, budget)

    write_csv(employees, EMPLOYEES_CSV)
    write_csv(departments, DEPARTMENTS_CSV)
    write_xlsx(travel, budget, EXPENSES_XLSX)
    write_policy(POLICY_MD)

    print("已生成：")
    for path in (EMPLOYEES_CSV, DEPARTMENTS_CSV, EXPENSES_XLSX, POLICY_MD):
        print(f"  {path.relative_to(BASE_DIR.parent.parent.parent)}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _print_frame(name: str, frame: pd.DataFrame) -> None:
    print(f"\n[{name}] shape={frame.shape}")
    print("columns:", list(frame.columns))
    print("dtypes:")
    print(frame.dtypes.to_string())


def check() -> None:
    employees = pd.read_csv(EMPLOYEES_CSV, encoding="utf-8")
    departments = pd.read_csv(DEPARTMENTS_CSV, encoding="utf-8")
    travel = pd.read_excel(EXPENSES_XLSX, sheet_name=SHEET_TRAVEL)
    budget = pd.read_excel(EXPENSES_XLSX, sheet_name=SHEET_BUDGET)
    policy = POLICY_MD.read_text(encoding="utf-8")

    print("=" * 68)
    print("HR 合成数据集核对报告")
    print("=" * 68)

    _print_frame("employees.csv", employees)
    _print_frame("departments.csv", departments)
    _print_frame("expenses.xlsx / 差旅报销", travel)
    _print_frame("expenses.xlsx / 部门预算", budget)

    print("\n[hr_policy.md]")
    print(f"lines={len(policy.splitlines())}, chars={len(policy)}")

    print("\n--- 外键包含关系 ---")
    print(
        "employees.department_id ⊆ departments.department_id:",
        set(employees["department_id"]) <= set(departments["department_id"]),
    )
    print(
        "expenses(差旅报销).employee_id ⊆ employees.employee_id:",
        set(travel["employee_id"]) <= set(employees["employee_id"]),
    )
    print(
        "expenses(部门预算).department_id ⊆ departments.department_id:",
        set(budget["department_id"]) <= set(departments["department_id"]),
    )

    merged = travel.merge(
        employees[["employee_id", "city", "hire_date", "status"]],
        on="employee_id",
        how="left",
    )
    hotels = merged[merged["category"] == "住宿"].copy()
    hotels["limit"] = hotels["city"].map(CITY_HOTEL_LIMIT)
    approved_hotels = hotels[hotels["approved"] == "是"]
    rejected_hotels = hotels[hotels["approved"] == "否"]
    active = employees[employees["status"] == "在职"]

    print("\n--- 业务一致性 ---")
    print(
        "报销日期不早于入职日期:",
        bool((merged["expense_date"] >= merged["hire_date"]).all()),
    )
    print(
        "已批准住宿均未超城市上限:",
        bool((approved_hotels["amount"] <= approved_hotels["limit"]).all()),
    )
    print(
        "未批准住宿均因超上限:",
        bool((rejected_hotels["amount"] > rejected_hotels["limit"]).all()),
    )
    print(
        "报销人均为在职员工:",
        set(travel["employee_id"]) <= set(active["employee_id"]),
    )
    print(
        "部门编制与在册人数一致:",
        (
            departments.set_index("department_id")["headcount_target"]
            == employees.groupby("department_id").size()
        ).all(),
    )
    print(
        "在职员工的部门都有效:",
        set(active["department_id"]) <= set(departments["department_id"]),
    )

    print("\n--- 文件格式 ---")
    raw = EMPLOYEES_CSV.read_bytes()
    print("employees.csv 无 BOM:", not raw.startswith(b"\xef\xbb\xbf"))
    print(
        "CSV/Markdown 使用 LF 换行:",
        b"\r\n" not in raw and b"\r\n" not in POLICY_MD.read_bytes(),
    )
    workbook = load_workbook(EXPENSES_XLSX)
    print("expenses.xlsx 工作表:", workbook.sheetnames)
    for sheet_name, column in ((SHEET_TRAVEL, 5), (SHEET_BUDGET, 2)):
        sheet = workbook[sheet_name]
        formats = {
            sheet.cell(row=row, column=column).number_format
            for row in range(2, sheet.max_row + 1)
        }
        print(f"{sheet_name} 金额列格式: {sorted(formats)}")
    workbook.close()

    print("\n--- 员工薪资基准 ---")
    print(f"员工总数: {len(employees)}")
    print(f"monthly_salary 合计: {employees['monthly_salary'].sum():.2f}")
    print(f"在职人数: {len(active)}")
    print(f"在职月薪合计: {active['monthly_salary'].sum():.2f}")
    print(f"离职人数: {(employees['status'] == '离职').sum()}")
    print(
        "各部门在职人数:",
        active.groupby("department_id").size().to_dict(),
    )

    print("\n--- 差旅报销金额基准 ---")
    print(f"amount 总额: {travel['amount'].sum():.2f}")
    category_sums = travel.groupby("category")["amount"].sum().sort_index()
    for category, amount in category_sums.items():
        print(f"  {category}: {amount:.2f}")
    print(f"approved 计数: {travel['approved'].value_counts().to_dict()}")

    print("\n--- 部门预算 ---")
    print(f"annual_budget 合计: {budget['annual_budget'].sum():.2f}")

    print("\n--- 人事制度条款 ---")
    missing = []
    for clause in POLICY_CLAUSES:
        ok = clause in policy
        print(f"[{'OK' if ok else 'MISSING'}] {clause}")
        if not ok:
            missing.append(clause)
    print(
        "5 条条款是否全部存在:",
        not missing,
        f"(命中 {len(POLICY_CLAUSES) - len(missing)}/{len(POLICY_CLAUSES)})",
    )

    print("\n--- 文件 SHA-256 ---")
    for path in (EMPLOYEES_CSV, DEPARTMENTS_CSV, EXPENSES_XLSX, POLICY_MD):
        print(f"  {path.name}: {_sha256(path)}")

    assert not missing, f"缺失条款: {missing}"
    assert len(employees) == 40 and len(departments) == 6
    assert len(travel) == 60 and len(budget) == 6
    assert 30 <= len(policy.splitlines()) <= 50
    assert set(employees["department_id"]) <= set(departments["department_id"])
    assert set(travel["employee_id"]) <= set(employees["employee_id"])
    assert set(budget["department_id"]) <= set(departments["department_id"])
    assert bool((merged["expense_date"] >= merged["hire_date"]).all())
    assert bool((approved_hotels["amount"] <= approved_hotels["limit"]).all())
    assert bool((rejected_hotels["amount"] > rejected_hotels["limit"]).all())

    print("\n全部核对通过。")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成并核对 HR 合成数据集")
    parser.add_argument(
        "--check",
        action="store_true",
        help="只读回已生成的文件并打印核对结果，不重新生成",
    )
    args = parser.parse_args()
    if args.check:
        check()
    else:
        generate()


if __name__ == "__main__":
    main()
