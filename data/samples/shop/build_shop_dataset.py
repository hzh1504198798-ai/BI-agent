#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构造一套小而规整、可精确对账的电商（Shop）合成数据集。

设计原则
--------
1. 完全确定性：不使用任何随机数，也不依赖 Python 的 hash/时间；同一脚本重复
   执行产生字节级一致的输出。
2. 关系一致：orders.category 是 products.category 的子集，每个品类在订单表里
   至少 10 单；unit_cost 与 amount 均为两位小数。
3. 业务自洽：amount = quantity × 单品价，而单品价由品类基准价、档位、半分位与
   分位偏移确定；80 单金额互不相同，每单毛利（amount - quantity × unit_cost）
   恒为正。
4. 分布可排名：4 个品类的订单数、4 个地区的订单数、3 个渠道的订单数均刻意
   不均等，保证分组排名与占比题有区分度；日期在半年内等距落位。
5. 字节级可复现：CSV 固定 utf-8（无 BOM）与 "\\n" 换行，金额固定保留两位小数。

口径说明
--------
- orders.amount 为整单实付金额（含该单全部件数），不是单价。
- 毛利 = amount − quantity × products.unit_cost，按品类 JOIN 计算。
- 订单日期按序号在 2024-01-01 至 2024-06-30 之间等距取整，80 个日期互不相同
  且 6 个自然月都有订单。

用法
----
    python build_shop_dataset.py           # 生成全部数据文件
    python build_shop_dataset.py --check   # 只读回数据并打印核对结果
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
ORDERS_CSV = BASE_DIR / "orders.csv"
PRODUCTS_CSV = BASE_DIR / "products.csv"
POLICY_MD = BASE_DIR / "shop_policy.md"

ORDER_COUNT = 80
START_DATE = date(2024, 1, 1)
END_DATE = date(2024, 6, 30)

CATEGORIES = ["数码", "家居", "服饰", "美妆"]
REGIONS = ["华东", "华南", "华北", "西南"]
CHANNELS = ["APP", "小程序", "PC"]

# 刻意不均等的分布：品类 26/22/18/14，地区 28/24/16/12。
CATEGORY_COUNTS = [26, 22, 18, 14]
REGION_COUNTS = [28, 24, 16, 12]
# 渠道按 8 单循环：APP 4 单、小程序 3 单、PC 1 单。
CHANNEL_CYCLE = ["APP", "APP", "小程序", "APP", "PC", "小程序", "APP", "小程序"]
# 地区序列整体错位，避免与品类序列同相位而伪造出“品类 ≈ 地区”的假相关。
REGION_STRIDE = 17

# 单品价（单位：分）= 基准价 + 档位 × 档差 + 半分位 + 每单分位偏移。
# 档位 0~3（每两单升一档）、半分位每五单切换一次、分位偏移按 7 单循环取
# 0~0.60 元，三者周期 8/10/7 与件数周期 5 互不整除，因此 80 单金额互不相同。
CATEGORY_PRICE_CENTS = {
    "数码": (90000, 6000),
    "家居": (32000, 2500),
    "服饰": (13000, 1800),
    "美妆": (8800, 1000),
}
PRICE_TIERS = 4

# 采购成本（元），须落在 20~500 之间，且低于对应品类的单品价。
UNIT_COST = {
    "数码": 480.00,
    "家居": 220.00,
    "服饰": 95.00,
    "美妆": 60.00,
}

ORDER_COLUMNS = [
    "order_id",
    "order_date",
    "category",
    "region",
    "channel",
    "quantity",
    "amount",
]
PRODUCT_COLUMNS = ["category", "unit_cost"]

POLICY_TEXT = """# 电商平台售后与会员制度

## 一、总则
本制度适用于平台自营店铺的全部订单。
顾客提交订单即视为接受本制度。
本制度由平台客服中心负责解释与修订。

## 二、退货与换新
普通商品支持 7 天无理由退货，商品需保持完好且吊牌齐全。
数码类商品出现质量问题时，可在签收后 15 天内申请换新。
换新申请需提交订单编号与故障照片。
定制类商品不支持 7 天无理由退货。
退回商品请勿拆除原厂包装。

## 三、运费规则
订单实付满 199 元包邮，未满 199 元收取 10 元运费。
偏远地区订单另收 15 元配送费。
退货运费由责任方承担。

## 四、退款处理
退款审核通过后，款项将在 3 个工作日内退回原支付渠道。
退款金额以实际支付金额为准。
部分退款不影响订单内其他商品的售后。
支付渠道手续费不予退还。

## 五、会员积分
会员每消费 1 元累计 1 积分，积分不可提现。
积分有效期为 12 个月，逾期自动清零。
积分可在下单时抵扣运费。
会员生日当月消费可获得双倍积分。

## 六、发票与其他
电子发票在订单完成后 24 小时内开出。
发票抬头需与订单信息一致。
客服工作时间：每日 9:00 至 21:00。
本制度自 2024 年 1 月 1 日起施行。
"""

POLICY_CLAUSES = [
    "普通商品支持 7 天无理由退货，商品需保持完好且吊牌齐全。",
    "数码类商品出现质量问题时，可在签收后 15 天内申请换新。",
    "订单实付满 199 元包邮，未满 199 元收取 10 元运费。",
    "退款审核通过后，款项将在 3 个工作日内退回原支付渠道。",
    "会员每消费 1 元累计 1 积分，积分不可提现。",
]


def _spread(labels: list[str], counts: list[int], stride: int = 1) -> list[str]:
    """按权重把标签均匀铺开，返回长度 sum(counts) 的列表。

    采用整数版 Bresenham：每次给“当前欠账最多”的标签补一单，因此各标签的
    出现次数严格等于 counts，且不会出现长串同值。stride 与长度互质时对结果
    做一次整体错位，用来打散两列之间的相位关系。
    """
    total = sum(counts)
    debt = [0] * len(labels)
    sequence: list[str] = []
    for _ in range(total):
        for index, count in enumerate(counts):
            debt[index] += count
        best = 0
        for index in range(1, len(labels)):
            if debt[index] > debt[best]:
                best = index
        debt[best] -= total
        sequence.append(labels[best])
    if stride != 1:
        sequence = [sequence[(index * stride) % total] for index in range(total)]
    return sequence


def build_orders() -> pd.DataFrame:
    """按固定规则生成 80 单；订单号、日期、单价口径都可复算。"""
    category_sequence = _spread(CATEGORIES, CATEGORY_COUNTS)
    region_sequence = _spread(REGIONS, REGION_COUNTS, stride=REGION_STRIDE)
    span_days = (END_DATE - START_DATE).days

    rows: list[dict[str, object]] = []
    for index in range(ORDER_COUNT):
        # 等距落位：offset 取 round(index * span / (n - 1))，用整数运算避免平台差异。
        offset = (index * span_days + (ORDER_COUNT - 1) // 2) // (ORDER_COUNT - 1)
        order_date = START_DATE + timedelta(days=offset)

        category = category_sequence[index]
        region = region_sequence[index]
        channel = CHANNEL_CYCLE[index % len(CHANNEL_CYCLE)]
        quantity = 1 + (index * 3) % 5

        base_cents, step_cents = CATEGORY_PRICE_CENTS[category]
        tier = (index // 2) % PRICE_TIERS
        price_cents = (
            base_cents
            + tier * step_cents
            + ((index // 5) % 2) * 50
            + (index % 7) * 10
        )
        amount = quantity * price_cents / 100

        rows.append(
            {
                "order_id": f"O{index + 1:04d}",
                "order_date": order_date.isoformat(),
                "category": category,
                "region": region,
                "channel": channel,
                "quantity": quantity,
                "amount": amount,
            }
        )

    df = pd.DataFrame(rows, columns=ORDER_COLUMNS)
    df["quantity"] = df["quantity"].astype("int64")
    df["amount"] = df["amount"].astype(float)
    return df


def build_products() -> pd.DataFrame:
    df = pd.DataFrame(
        [(category, UNIT_COST[category]) for category in CATEGORIES],
        columns=PRODUCT_COLUMNS,
    )
    df["unit_cost"] = df["unit_cost"].astype(float)
    return df


def validate(orders: pd.DataFrame, products: pd.DataFrame) -> None:
    """在写盘前校验结构、取值范围和全部关系约束。"""
    assert list(orders.columns) == ORDER_COLUMNS
    assert list(products.columns) == PRODUCT_COLUMNS
    assert len(orders) == ORDER_COUNT
    assert len(products) == len(CATEGORIES)

    # 主键与格式
    assert orders["order_id"].is_unique
    assert list(orders["order_id"]) == [f"O{i:04d}" for i in range(1, ORDER_COUNT + 1)]
    assert orders["order_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    parsed_dates = pd.to_datetime(orders["order_date"], format="%Y-%m-%d")
    assert (parsed_dates.dt.strftime("%Y-%m-%d") == orders["order_date"]).all()
    assert (orders["order_date"] >= START_DATE.isoformat()).all()
    assert (orders["order_date"] <= END_DATE.isoformat()).all()
    assert orders["order_date"].is_unique, "日期应互不相同，便于单日核对"

    # 维度取值
    assert set(orders["category"]) == set(CATEGORIES)
    assert set(orders["region"]) == set(REGIONS)
    assert set(orders["channel"]) == set(CHANNELS)

    # 关系一致性：orders.category ⊆ products.category
    assert set(orders["category"]) <= set(products["category"])
    assert set(products["category"]) == set(CATEGORIES)
    assert products["category"].is_unique

    for category in CATEGORIES:
        assert (orders["category"] == category).sum() >= 10, category

    # 分布不均（便于排名题有区分度）
    category_counts = orders["category"].value_counts()
    assert category_counts.max() > category_counts.min()
    region_counts = orders["region"].value_counts()
    assert region_counts.max() > region_counts.min()
    channel_counts = orders["channel"].value_counts()
    assert channel_counts.max() > channel_counts.min()

    # 数值范围
    assert orders["quantity"].between(1, 5).all()
    assert orders["quantity"].dtype == "int64"
    assert orders["amount"].between(80, 6000).all()
    assert (orders["amount"].round(2) == orders["amount"]).all()
    # 金额互不相同：max/min 与对应订单号唯一，题目可精确对账
    assert orders["amount"].is_unique

    merged = orders.merge(products, on="category", how="left", validate="many_to_one")
    assert merged["unit_cost"].notna().all()
    assert merged["unit_cost"].between(20, 500).all()
    assert (merged["unit_cost"].round(2) == merged["unit_cost"]).all()
    # 毛利恒为正，避免出现“卖一单亏一单”的坏数据
    gross_profit = merged["amount"] - merged["quantity"] * merged["unit_cost"]
    assert (gross_profit > 0).all()

    # 月度覆盖：6 个自然月都有订单，月汇总才有意义
    months = orders["order_date"].str.slice(0, 7)
    assert set(months) == {f"2024-{month:02d}" for month in range(1, 7)}


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format="%.2f",
    )


def write_policy(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(POLICY_TEXT)


def generate() -> None:
    orders = build_orders()
    products = build_products()
    validate(orders, products)

    write_csv(orders, ORDERS_CSV)
    write_csv(products, PRODUCTS_CSV)
    write_policy(POLICY_MD)

    print("已生成：")
    for path in (ORDERS_CSV, PRODUCTS_CSV, POLICY_MD):
        print(f"  {path.relative_to(BASE_DIR.parent.parent.parent)}")
    print(f"  orders.csv 行数={len(orders)}，products.csv 行数={len(products)}")
    print(f"  shop_policy.md 行数={len(POLICY_TEXT.splitlines())}")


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
    orders = pd.read_csv(ORDERS_CSV, encoding="utf-8")
    products = pd.read_csv(PRODUCTS_CSV, encoding="utf-8")
    policy = POLICY_MD.read_text(encoding="utf-8")
    policy_lines = policy.splitlines()

    print("=" * 68)
    print("SHOP 合成数据集核对报告")
    print("=" * 68)

    _print_frame("orders.csv", orders)
    _print_frame("products.csv", products)
    print("\n[shop_policy.md]")
    print(f"lines={len(policy_lines)}, chars={len(policy)}")

    print("\n--- 关系一致性 ---")
    print(
        "orders.category ⊆ products.category:",
        set(orders["category"]) <= set(products["category"]),
    )
    print("各品类订单数:", orders["category"].value_counts().to_dict())
    print("各品类最少订单数:", int(orders["category"].value_counts().min()))
    print("各品类订单数均 ≥ 10:", bool(orders["category"].value_counts().min() >= 10))

    print("\n--- 1. 总量 ---")
    total_amount = orders["amount"].sum()
    print(f"订单总数: {len(orders)}")
    print(f"amount 总额: {total_amount:.2f}")

    print("\n--- 2. 各品类 amount 合计与订单数 ---")
    by_category = (
        orders.groupby("category", sort=False)
        .agg(order_cnt=("order_id", "size"), amount_sum=("amount", "sum"))
        .sort_values("amount_sum", ascending=False)
    )
    for category, row in by_category.iterrows():
        print(
            f"  {category}: amount={row['amount_sum']:.2f}, "
            f"订单数={int(row['order_cnt'])}"
        )

    print("\n--- 3. 各地区 amount 合计 ---")
    by_region = (
        orders.groupby("region", sort=False)["amount"].sum().sort_values(ascending=False)
    )
    for region, amount in by_region.items():
        print(f"  {region}: {amount:.2f}")

    print("\n--- 4. 各月 amount 合计 ---")
    orders["month"] = orders["order_date"].str.slice(0, 7)
    by_month = orders.groupby("month")["amount"].sum()
    month_counts = orders.groupby("month")["order_id"].size()
    for month in [f"2024-{index:02d}" for index in range(1, 7)]:
        print(
            f"  {month}: {by_month.get(month, 0.0):.2f} "
            f"({int(month_counts.get(month, 0))} 单)"
        )

    print("\n--- 5. 平均单笔 amount ---")
    print(f"{total_amount / len(orders):.2f}")

    print("\n--- 6. amount 最大值 ---")
    top = orders.loc[orders["amount"].idxmax()]
    ties = int((orders["amount"] == top["amount"]).sum())
    print(f"最大值: {top['amount']:.2f}, order_id: {top['order_id']}")
    print(f"最大值出现次数（并列时需注意）: {ties}")

    print("\n--- 7. quantity 合计 ---")
    print(f"{int(orders['quantity'].sum())}")

    print("\n--- 8. 数码品类订单数 ---")
    print(f"{int((orders['category'] == '数码').sum())}")

    print("\n--- 9. 跨表 JOIN：成本与毛利 ---")
    merged = orders.merge(products, on="category", how="left", validate="many_to_one")
    merged["gross_profit"] = merged["amount"] - merged["quantity"] * merged["unit_cost"]
    unit_costs = products.set_index("category")["unit_cost"]
    for category in CATEGORIES:
        print(f"  {category} unit_cost: {unit_costs[category]:.2f}")
    by_category_profit = (
        merged.groupby("category", sort=False)["gross_profit"]
        .sum()
        .sort_values(ascending=False)
    )
    for category, gross_profit in by_category_profit.items():
        print(f"  {category} 毛利合计: {gross_profit:.2f}")
    total_profit = merged["gross_profit"].sum()
    total_cost = (merged["quantity"] * merged["unit_cost"]).sum()
    print(f"全部毛利合计: {total_profit:.2f}")
    print(
        "对账：amount 总额 − 成本总额 = 毛利合计: "
        f"{total_amount:.2f} − {total_cost:.2f} = {total_amount - total_cost:.2f}"
    )

    print("\n--- 10. channel = APP ---")
    app = orders[orders["channel"] == "APP"]
    print(f"APP 订单数: {len(app)}")
    print(f"APP amount 合计: {app['amount'].sum():.2f}")

    print("\n--- 文件格式 ---")
    ordered_files = (ORDERS_CSV, PRODUCTS_CSV, POLICY_MD)
    print(
        "CSV/Markdown 均无 BOM:",
        all(not path.read_bytes().startswith(b"\xef\xbb\xbf") for path in ordered_files),
    )
    print(
        "CSV/Markdown 均使用 LF 换行:",
        all(b"\r\n" not in path.read_bytes() for path in ordered_files),
    )

    print("\n--- 电商制度条款 ---")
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
    print("shop_policy.md 行数在 30~45 之间:", 30 <= len(policy_lines) <= 45)

    print("\n--- 文件 SHA-256 ---")
    for path in ordered_files:
        print(f"  {path.name}: {_sha256(path)}")

    assert not missing, f"缺失条款: {missing}"
    assert len(orders) == ORDER_COUNT and len(products) == len(CATEGORIES)
    assert 30 <= len(policy_lines) <= 45
    assert set(orders["category"]) <= set(products["category"])
    assert orders["category"].value_counts().min() >= 10
    assert set(orders["channel"]) == set(CHANNELS)
    assert 80 <= orders["amount"].min() and orders["amount"].max() <= 6000
    assert (merged["gross_profit"] > 0).all()

    print("\n全部核对通过。")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成并核对 SHOP 合成数据集")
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
