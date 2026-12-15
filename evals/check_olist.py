"""用工作区副本验证四项电商指标及其图表，参照值来自独立 Olist 快照。"""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from bi_agent.agents.supervisor import run_assistant
from bi_agent.config import load_config
from bi_agent.paths import workspace_db
from bi_agent.workspaces import list_workspaces


def check_workspace(workspace, snapshot):
    """固定答辩区间，禁止把不同月份、缺行或不同币种的金额当作对账通过。"""
    with closing(sqlite3.connect(Path(snapshot).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        expected = db.execute("""
            SELECT substr(purchased_at,1,7), SUM(sales_cents)/100.0, COUNT(*),
                   ROUND(SUM(sales_cents)/100.0/COUNT(*),2), SUM(payment_cents)/100.0
            FROM bi_orders WHERE purchased_at >= '2017-08-01' AND purchased_at < '2018-02-01'
            GROUP BY 1 ORDER BY 1
        """).fetchall()
    if len(expected) != 6:
        raise ValueError("快照未覆盖连续六个月")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        dest = workspace_db(root, workspace.workspace_id)
        dest.parent.mkdir()
        uri = workspace.db_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as src, closing(sqlite3.connect(dest)) as copy:
            src.backup(copy)
        isolated = list_workspaces(root)[0]
        for index, metric in enumerate(("销售额", "订单量", "客单价", "支付金额"), 1):
            answer = run_assistant(f"2017年8月至2018年1月的{metric}趋势", workspace=isolated,
                                   workspace_dir=root, model=None)
            if (answer.status != "ok" or not answer.analysis or answer.analysis.kind != "trend"
                    or "BRL" not in answer.answer or not answer.rows or not answer.analysis.chart_spec):
                raise ValueError(f"{metric}未返回可核对的 BRL 月度趋势，请检查工作区与指标口径")
            target = [(r[0], r[index]) for r in expected]
            if [row[:2] for row in answer.rows.rows] != target:
                raise ValueError(f"{metric}的明细与快照不一致")
            series = answer.analysis.chart_spec["data"][0]
            if list(zip(series["x"], series["y"], strict=True)) != target:
                raise ValueError(f"{metric}的图表与快照不一致")
    return len(expected) * 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, help="工作区编号，可用 bi-agent --list 查询")
    args = parser.parse_args()
    config = load_config()
    spaces = {w.workspace_id: w for w in list_workspaces(config.workspace_dir)}
    if args.workspace not in spaces:
        parser.error("未找到该工作区编号")
    print(f"{check_workspace(spaces[args.workspace], config.db_path)} 个逐月指标及图表一致")


if __name__ == "__main__":
    main()
