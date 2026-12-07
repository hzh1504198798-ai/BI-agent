from decimal import Decimal


def compare_periods(previous: int | Decimal, current: int | Decimal) -> dict:
    delta = Decimal(current) - Decimal(previous)
    return {"delta": delta, "percent": delta * 100 / Decimal(previous) if previous else None}


def decompose_order_value(previous_sales: int, previous_count: int, current_sales: int, current_count: int) -> dict | None:
    if not previous_count or not current_count:
        return None
    previous_aov = Decimal(previous_sales) / previous_count
    order_count = (current_count - previous_count) * previous_aov
    return {
        "order_count": order_count,
        "order_value": Decimal(current_sales - previous_sales) - order_count,
    }


def rank_dimension_contributions(previous: dict[str, int], current: dict[str, int]) -> list[dict]:
    rows = [
        {"label": name, "delta_cents": current.get(name, 0) - previous.get(name, 0)}
        for name in previous.keys() | current.keys()
    ]
    return sorted(rows, key=lambda row: (row["delta_cents"], row["label"]))
