"""技能：可被意图直接触发的确定性能力。

技能不是提示词，而是固定流程加固定输出，
因此可以被测试，也可以在现场稳定演示。
"""

from dataclasses import dataclass

from bi_agent.ingestion.health import HealthReport, audit, format_report
from bi_agent.ingestion.profiler import read_profiles
from bi_agent.memory import MetricMemory, load as load_metrics


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    def describe(self) -> str:
        return f"{self.name}：{self.description}"


HEALTH_SKILL = Skill("数据体检", "检查空值、类型混杂、时间覆盖与可关联关系，并建议指标口径")
METRIC_SKILL = Skill("口径核对", "说明当前工作区已经记住了哪些指标口径")

ECOMMERCE_SKILL = Skill("电商分析", "按工作区订单口径计算销售额、订单量、客单价和支付金额，分析销售变化")

SKILLS: tuple[Skill, ...] = (HEALTH_SKILL, METRIC_SKILL, ECOMMERCE_SKILL)


def audit_workspace(db_path) -> HealthReport:
    return audit(read_profiles(db_path))


def run_health_skill(db_path) -> str:
    return format_report(audit_workspace(db_path))


def run_metric_skill(db_path, defaults: dict[str, MetricMemory] | None = None) -> str:
    remembered = {**(defaults or {}), **load_metrics(db_path)}
    if not remembered:
        return "这个工作区还没有记住任何口径。问一次带指标的问题（例如「销售额是多少」）之后就会固定下来。"
    lines = ["已记住的口径："]
    for term, metric in remembered.items():
        origin = {"user": "人工", "skill": "电商技能"}.get(metric.source, "自动")
        lines.append(f"- {metric.describe()}（{origin}，v{metric.version}）")
    lines.append("这些定义会自动带进后续问题的提示词，人工定义的优先级最高。")
    return "\n".join(lines)
