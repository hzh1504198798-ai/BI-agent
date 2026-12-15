"""工作台电商技能和运营手册使用的本地知识目录。"""

import json
from functools import lru_cache
from pathlib import Path


KNOWLEDGE = Path(__file__).with_name("knowledge")


@lru_cache
def metric_catalog() -> dict:
    return json.loads((KNOWLEDGE / "metrics.json").read_text(encoding="utf-8"))


def resolve_metric(metric: str) -> dict:
    return metric_catalog()["metrics"][metric]
