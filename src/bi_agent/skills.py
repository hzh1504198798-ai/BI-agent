"""Skills: deterministic capabilities the assistant can invoke by intent.

A skill is not a prompt. It is a fixed procedure with a fixed output, so it can be
tested and demonstrated. The supervisor picks the matching skill before it asks a
model anything, which keeps the behaviour reproducible.
"""

from dataclasses import dataclass

from bi_agent.ingestion.health import HealthReport, audit, format_report
from bi_agent.ingestion.profiler import read_profiles
from bi_agent.memory import load as load_metrics


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    def describe(self) -> str:
        return f"{self.name}：{self.description}"


HEALTH_SKILL = Skill("数据体检", "检查空值、类型混杂、时间覆盖与可关联关系，并建议指标口径")
METRIC_SKILL = Skill("口径核对", "说明当前工作区已经记住了哪些指标口径")

SKILLS: tuple[Skill, ...] = (HEALTH_SKILL, METRIC_SKILL)


def audit_workspace(db_path) -> HealthReport:
    return audit(read_profiles(db_path))


def run_health_skill(db_path) -> str:
    return format_report(audit_workspace(db_path))


def run_metric_skill(db_path) -> str:
    remembered = load_metrics(db_path)
    if not remembered:
        return "这个工作区还没有记住任何口径。问一次带指标的问题（例如「销售额是多少」）之后就会固定下来。"
    lines = ["已记住的口径："]
    for term, metric in remembered.items():
        origin = "人工" if metric.source == "user" else "自动"
        lines.append(f"- {term} = {metric.expression}（{origin}，v{metric.version}）")
    lines.append("这些定义会自动带进后续问题的提示词，人工定义的优先级最高。")
    return "\n".join(lines)
