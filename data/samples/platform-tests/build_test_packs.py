"""生成专门为难平台的测试包。

公开演示数据集通常干净、单表、英文；这些测试包刻意反着来：中文表头里带空格和括号、
千分位分隔符、斜杠日期、前导零编码、空白单元格、缺一个月、只能按单列关联的维表，
以及必须被明确拒绝并给出可读提示的边界文件。
"""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIG = ROOT.parents[2] / "artifacts" / "big-orders.csv"


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def pack_dirty_join() -> None:
    """事实表 + 维表，脏取值，中文表头（带空格与括号），千分位分隔符，
    以及只能按单列关联的维表。
    """
    target = ROOT / "p1-dirty-join"
    write_csv(
        target / "商品_维表.csv",
        ["商品编码", "商品名称", "品类", "标准成本（元）"],
        [
            ["SKU001", "机械键盘", "数码", "180.00"],
            ["SKU002", "人体工学椅", "家居", "420.50"],
            ["SKU003", "纯棉T恤", "服饰", "35.00"],
            ["SKU004", "面霜", "美妆", "60.00"],
        ],
    )
    write_csv(
        target / "订单_明细.csv",
        ["订单号", "下单时间", "商品编码", "销量", "成交 金额（元）", "渠道"],
        [
            ["00123", "2024-01-05", "SKU001", "2", "1,200.00", "APP"],
            ["00124", "2024/01/18", "SKU002", "1", "300.00", "小程序"],
            ["00125", "2024-02-02", "SKU001", "3", "1,800.00", "PC"],
            ["00126", "2024-02-20", "SKU003", "5", "175.00", "APP"],
            ["00127", "2024-03-01", "SKU004", "4", "240.00", "APP"],
            ["00128", "2024-03-15", "SKU999", "1", "999.00", "小程序"],
            ["00129", "2024-04-09", "SKU002", "1", "", "PC"],
            ["00130", "2024-04-28", "SKU004", "2", "120.00", "APP"],
        ],
    )
    (target / "口径说明.md").write_text(
        "销售口径\n"
        "成交金额为含税成交价，单位元，保留两位小数。\n"
        "毛利按成交金额减去销量乘以标准成本计算。\n"
        "COD订单在签收后确认收入。\n"
        "统计周期以自然月为准，跨月订单计入下单月份。\n",
        encoding="utf-8",
    )


def pack_date_gap() -> None:
    """月度序列里缺一个月，另有一个刚好卡在边界上的月份。
    用来验证趋势分析不会把缺口静默补零。
    """
    target = ROOT / "p2-date-gap"
    rows = [
        ["2023-12", "880000.00", "3120"],
        ["2024-01", "1020000.00", "3480"],
        ["2024-02", "760000.00", "2510"],
        ["2024-04", "1180000.00", "3990"],
        ["2024-05", "940000.00", "3180"],
        ["2024-06", "1250000.00", "4210"],
    ]
    write_csv(target / "月度销售.csv", ["月份", "销售额", "订单数"], rows)
    write_csv(
        target / "门店销售.csv",
        ["日期", "门店", "销售额"],
        [
            ["2024-01-01", "南京路店", "52000.00"],
            ["2024-01-02", "南京路店", "48000.00"],
            ["2024-02-01", "南京路店", "61000.00"],
            ["2024-04-01", "南京路店", "58000.00"],
        ],
    )


def pack_edge_cases() -> None:
    """必须被拒绝或降级、并给出可读提示的文件。
    用来验证错误处理不会变成崩溃。
    """
    target = ROOT / "p3-edge"
    target.mkdir(parents=True, exist_ok=True)
    (target / "只有表头.csv").write_text("部门,成本\n", encoding="utf-8")
    write_csv(
        target / "空列与混合类型.csv",
        ["编号", "空列", "描述", "混合值"],
        [
            ["A1", "", "首单", "12"],
            ["A2", "", "复购", "N/A"],
            ["A3", "", "退货", "8"],
        ],
    )
    # 故意用 GBK 编码：加载器必须能从 UTF-8 回退过去。
    (target / "GBK编码.csv").write_bytes("门店,销售额\n南京路店,52000\n淮海路店,48000\n".encode("gb18030"))
    # 多出一个分隔符的行必须被拒绝并给出提示，而不是悄悄补齐。
    (target / "列数不一致.csv").write_text("部门,成本\n研发,100\n销售,60,多余\n", encoding="utf-8")
    write_csv(
        target / "重复行.csv",
        ["客户", "金额"],
        [["张三", "100"], ["张三", "100"], ["李四", "80"]],
    )


def pack_big(rows: int = 300_000) -> Path:
    BIG.parent.mkdir(parents=True, exist_ok=True)
    with BIG.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["order_id", "order_date", "category", "quantity", "amount"])
        for index in range(rows):
            writer.writerow(
                [
                    f"O{index:07d}",
                    f"2024-{index % 12 + 1:02d}-{index % 28 + 1:02d}",
                    ("数码", "家居", "服饰", "美妆")[index % 4],
                    index % 5 + 1,
                    f"{(index % 5000) + 10.5:.2f}",
                ]
            )
    return BIG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--big", action="store_true", help="also generate a 300k-row CSV in artifacts/")
    args = parser.parse_args()
    pack_dirty_join()
    pack_date_gap()
    pack_edge_cases()
    print(f"wrote packs under {ROOT}")
    if args.big:
        path = pack_big()
        print(f"wrote {path} ({path.stat().st_size / 1024 / 1024:.1f} MiB)")


if __name__ == "__main__":
    main()
