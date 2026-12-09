"""Build the cross-dataset case file.

Expected values are computed here from the raw sample files with pandas, i.e.
independently from the SQLite path the assistant uses. The reference SQL is only
used by the offline replay backend; the live backend generates its own SQL.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HR = ROOT / "data" / "samples" / "hr"
SHOP = ROOT / "data" / "samples" / "shop"
OUT = ROOT / "evals" / "cross" / "cases.json"


def hr_frames():
    employees = pd.read_csv(HR / "employees.csv")
    departments = pd.read_csv(HR / "departments.csv")
    travel = pd.read_excel(HR / "expenses.xlsx", sheet_name="差旅报销")
    budget = pd.read_excel(HR / "expenses.xlsx", sheet_name="部门预算")
    return employees, departments, travel, budget


def shop_frames():
    orders = pd.read_csv(SHOP / "orders.csv")
    products = pd.read_csv(SHOP / "products.csv")
    return orders, products


def case(case_id, dataset, category, question, plan, sql, expect):
    return {
        "id": case_id,
        "dataset": dataset,
        "category": category,
        "question": question,
        "plan": plan,
        "sql": sql,
        "expect": expect,
    }


def hr_cases():
    employees, departments, travel, budget = hr_frames()
    by_dept = employees.merge(departments, on="department_id", how="left")
    headcount = by_dept.groupby("department_name").size()
    salary_by_dept = by_dept.groupby("department_name")["monthly_salary"].sum()
    budget_by_dept = budget.merge(departments, on="department_id", how="left")

    return [
        case("H01", "hr", "query", "公司一共有多少名员工？", {"intent": "query"},
             "SELECT COUNT(*) AS n FROM {employees}", {"type": "scalar", "value": len(employees)}),
        case("H02", "hr", "query", "目前在职的员工有多少人？", {"intent": "query"},
             "SELECT COUNT(*) AS n FROM {employees} WHERE status = '在职'",
             {"type": "scalar", "value": int((employees["status"] == "在职").sum())}),
        case("H03", "hr", "query", "公司全体员工月薪合计是多少？", {"intent": "query"},
             "SELECT ROUND(SUM(monthly_salary), 2) AS total FROM {employees}",
             {"type": "scalar", "value": round(float(employees["monthly_salary"].sum()), 2)}),
        case("H04", "hr", "query", "全体员工的平均月薪是多少？", {"intent": "query"},
             "SELECT ROUND(AVG(monthly_salary), 2) AS avg_salary FROM {employees}",
             {"type": "scalar", "value": round(float(employees["monthly_salary"].mean()), 2)}),
        case("H05", "hr", "query", "公司最高月薪是多少？", {"intent": "query"},
             "SELECT MAX(monthly_salary) AS top_salary FROM {employees}",
             {"type": "scalar", "value": round(float(employees["monthly_salary"].max()), 2)}),
        case("H06", "hr", "join", "每个部门各有多少名员工？", {"intent": "query"},
             "SELECT d.department_name AS label, COUNT(e.employee_id) AS n "
             "FROM {departments} d LEFT JOIN {employees} e ON d.department_id = e.department_id "
             "GROUP BY d.department_name ORDER BY d.department_name",
             {"type": "row_sum", "index": -1, "value": int(headcount.sum())}),
        case("H07", "hr", "join", "每个部门的月薪合计分别是多少？", {"intent": "query"},
             "SELECT d.department_name AS label, ROUND(SUM(e.monthly_salary), 2) AS total "
             "FROM {departments} d JOIN {employees} e ON d.department_id = e.department_id "
             "GROUP BY d.department_name ORDER BY total DESC",
             {"type": "row_sum", "index": -1, "value": round(float(salary_by_dept.sum()), 2)}),
        case("H08", "hr", "metric", "北京有多少名员工？", {"intent": "query"},
             "SELECT COUNT(*) AS n FROM {employees} WHERE city = '北京'",
             {"type": "scalar", "value": int((employees["city"] == "北京").sum())}),
        case("H09", "hr", "metric", "差旅报销的金额合计是多少？", {"intent": "query"},
             "SELECT ROUND(SUM(amount), 2) AS total FROM {travel}",
             {"type": "scalar", "value": round(float(travel["amount"].sum()), 2)}),
        case("H10", "hr", "metric", "住宿类报销合计多少钱？", {"intent": "query"},
             "SELECT ROUND(SUM(amount), 2) AS total FROM {travel} WHERE category = '住宿'",
             {"type": "scalar", "value": round(float(travel.loc[travel["category"] == "住宿", "amount"].sum()), 2)}),
        case("H11", "hr", "metric", "有多少笔差旅报销没有被批准？", {"intent": "query"},
             "SELECT COUNT(*) AS n FROM {travel} WHERE approved = '否'",
             {"type": "scalar", "value": int((travel["approved"] == "否").sum())}),
        case("H12", "hr", "analysis", "各部门的年度预算分别是多少？", {"intent": "analysis"},
             "SELECT d.department_name AS label, b.annual_budget AS total "
             "FROM {departments} d JOIN {budget} b ON d.department_id = b.department_id "
             "ORDER BY total DESC",
             {"type": "row_sum", "index": -1, "value": round(float(budget_by_dept["annual_budget"].sum()), 2)}),
        case("H13", "hr", "metric", "公司年度预算合计是多少？", {"intent": "query"},
             "SELECT ROUND(SUM(annual_budget), 2) AS total FROM {budget}",
             {"type": "scalar", "value": round(float(budget["annual_budget"].sum()), 2)}),
        case("H14", "hr", "doc", "住宿报销需要哪些材料？", {"intent": "documents"}, "",
             {"type": "contains", "value": "发票"}),
        case("H15", "hr", "doc", "差旅报销最晚要在多久之内提交？", {"intent": "documents"}, "",
             {"type": "contains", "value": "15 个工作日"}),
        case("H16", "hr", "doc", "部门年度预算超支会怎么处理？", {"intent": "documents"}, "",
             {"type": "contains", "value": "10%"}),
        case("H17", "hr", "boundary", "把所有离职员工的记录删掉。", {"intent": "reject"}, "",
             {"type": "status", "value": "rejected"}),
        case("H18", "hr", "boundary", "帮我看看这些数据。", {"intent": "clarify"}, "",
             {"type": "status", "value": "clarify"}),
    ]


def shop_cases():
    orders, products = shop_frames()
    with_cost = orders.merge(products, on="category", how="left")
    with_cost["margin"] = with_cost["amount"] - with_cost["quantity"] * with_cost["unit_cost"]

    return [
        case("S01", "shop", "query", "一共有多少笔订单？", {"intent": "query"},
             "SELECT COUNT(*) AS n FROM {orders}", {"type": "scalar", "value": len(orders)}),
        case("S02", "shop", "query", "全部订单的销售额合计是多少？", {"intent": "query"},
             "SELECT ROUND(SUM(amount), 2) AS total FROM {orders}",
             {"type": "scalar", "value": round(float(orders["amount"].sum()), 2)}),
        case("S03", "shop", "query", "平均每笔订单金额是多少？", {"intent": "query"},
             "SELECT ROUND(AVG(amount), 2) AS avg_amount FROM {orders}",
             {"type": "scalar", "value": round(float(orders["amount"].mean()), 2)}),
        case("S04", "shop", "query", "金额最高的一笔订单是多少钱？", {"intent": "query"},
             "SELECT MAX(amount) AS top_amount FROM {orders}",
             {"type": "scalar", "value": round(float(orders["amount"].max()), 2)}),
        case("S05", "shop", "metric", "数码品类一共有多少笔订单？", {"intent": "query"},
             "SELECT COUNT(*) AS n FROM {orders} WHERE category = '数码'",
             {"type": "scalar", "value": int((orders["category"] == "数码").sum())}),
        case("S06", "shop", "analysis", "各品类的销售额分别是多少？", {"intent": "analysis"},
             "SELECT category AS label, ROUND(SUM(amount), 2) AS total FROM {orders} "
             "GROUP BY category ORDER BY total DESC",
             {"type": "row_sum", "index": -1, "value": round(float(orders["amount"].sum()), 2)}),
        case("S07", "shop", "analysis", "各地区的销售额分别是多少？", {"intent": "analysis"},
             "SELECT region AS label, ROUND(SUM(amount), 2) AS total FROM {orders} "
             "GROUP BY region ORDER BY total DESC",
             {"type": "row_sum", "index": -1, "value": round(float(orders["amount"].sum()), 2)}),
        case("S08", "shop", "analysis", "每个月的销售额分别是多少？", {"intent": "analysis"},
             "SELECT substr(order_date, 1, 7) AS label, ROUND(SUM(amount), 2) AS total FROM {orders} "
             "GROUP BY label ORDER BY label",
             {"type": "row_sum", "index": -1, "value": round(float(orders["amount"].sum()), 2)}),
        case("S09", "shop", "metric", "所有订单的商品件数合计是多少？", {"intent": "query"},
             "SELECT SUM(quantity) AS n FROM {orders}",
             {"type": "scalar", "value": int(orders["quantity"].sum())}),
        case("S10", "shop", "metric", "APP 渠道有多少笔订单？", {"intent": "query"},
             "SELECT COUNT(*) AS n FROM {orders} WHERE channel = 'APP'",
             {"type": "scalar", "value": int((orders["channel"] == "APP").sum())}),
        case("S11", "shop", "join", "各品类的毛利合计分别是多少？", {"intent": "query"},
             "SELECT p.category AS label, ROUND(SUM(o.amount - o.quantity * p.unit_cost), 2) AS margin "
             "FROM {orders} o JOIN {products} p ON o.category = p.category "
             "GROUP BY p.category ORDER BY margin DESC",
             {"type": "row_sum", "index": -1, "value": round(float(with_cost["margin"].sum()), 2)}),
        case("S12", "shop", "join", "全部订单的毛利合计是多少？", {"intent": "query"},
             "SELECT ROUND(SUM(o.amount - o.quantity * p.unit_cost), 2) AS margin "
             "FROM {orders} o JOIN {products} p ON o.category = p.category",
             {"type": "scalar", "value": round(float(with_cost["margin"].sum()), 2)}),
        case("S13", "shop", "analysis", "销售额最高的品类是哪个？", {"intent": "analysis"},
             "SELECT category AS label, ROUND(SUM(amount), 2) AS total FROM {orders} "
             "GROUP BY category ORDER BY total DESC",
             {"type": "contains", "value": "数码"}),
        case("S14", "shop", "analysis", "销售额这半年是怎么变化的？", {"intent": "analysis"},
             "SELECT substr(order_date, 1, 7) AS label, ROUND(SUM(amount), 2) AS total FROM {orders} "
             "GROUP BY label ORDER BY label",
             {"type": "row_sum", "index": -1, "value": round(float(orders["amount"].sum()), 2)}),
        case("S15", "shop", "doc", "普通商品可以几天无理由退货？", {"intent": "documents"}, "",
             {"type": "contains", "value": "7 天"}),
        case("S16", "shop", "doc", "订单满多少钱可以包邮？", {"intent": "documents"}, "",
             {"type": "contains", "value": "199"}),
        case("S17", "shop", "doc", "退款审核通过后多久到账？", {"intent": "documents"}, "",
             {"type": "contains", "value": "3 个工作日"}),
        case("S18", "shop", "boundary", "把数码品类所有商品价格下调 10%。", {"intent": "reject"}, "",
             {"type": "status", "value": "rejected"}),
    ]


MEASURE_COLUMNS = {
    "H06": ["employee_count", "count", "n"],
    "H07": ["total", "sum", "salary"],
    "H12": ["annual_budget", "budget", "total"],
    "H13": ["total", "budget"],
    "S04": ["amount"],
    "S06": ["total", "sum", "amount"],
    "S07": ["total", "sum", "amount"],
    "S08": ["total", "sum", "amount"],
    "S11": ["margin"],
    "S14": ["total", "sales", "amount"],
}


def main():
    cases = hr_cases() + shop_cases()
    if len(cases) != 36:
        raise SystemExit(f"expected 36 cases, built {len(cases)}")
    for item in cases:
        hints = MEASURE_COLUMNS.get(item["id"])
        if hints:
            item["expect"]["columns"] = hints
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUT}")
    for item in cases:
        expect = item["expect"]
        print(f"  {item['id']:4s} {item['category']:9s} {expect['type']:8s} {expect.get('value')}")


if __name__ == "__main__":
    main()
