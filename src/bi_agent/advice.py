import json
from functools import lru_cache

from bi_agent.metrics import KNOWLEDGE
from bi_agent.state import AdviceCard


@lru_cache(maxsize=1)
def _playbook() -> dict:
    path = KNOWLEDGE / "sales_playbook.json"
    return json.loads(path.read_text(encoding="utf-8"))


def retrieve_sales_advice(question: str) -> list[AdviceCard]:
    playbook = _playbook()
    entries = playbook["entries"]
    scores = [sum(len(word) for word in entry["keywords"] if word in question) for entry in entries]
    matched = [entry for score, entry in sorted(zip(scores, entries), key=lambda pair: -pair[0]) if score > 0]
    sales_topics = ("销售额", "销量", "销售增长", "提升销售", "提高销售", "营收", "营业额", "成交额")
    if not matched and any(topic in question for topic in sales_topics):
        matched = entries[:3]
    source = f"{playbook['title']} {playbook['version']}"
    return [
        AdviceCard(entry["id"], entry["title"], source, entry["use_when"], tuple(entry["steps"]), entry["measure"])
        for entry in matched[:3]
    ]
