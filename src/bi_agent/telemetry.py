import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

_lock = Lock()
logger = logging.getLogger(__name__)

STEP_LABELS = {
    "supervisor_classify": "意图识别",
    "skill_ecommerce": "电商分析技能",
    "skill_health": "数据体检",
    "skill_metrics": "口径核对",
    "supervisor_memory": "指标记忆",
    "supervisor_attribute": "分组归因",
    "supervisor_grounding": "字段可用性检查",
    "skill_mcp": "外部工具调用",
    "supervisor_documents": "文档检索与归纳",
    "sql_retrieve": "表结构与资料召回",
    "sql_generate": "生成只读 SQL",
    "sql_check": "只读校验",
    "sql_execute": "执行查询",
    "analyst_compute": "确定性统计",
    "analyst_sandbox": "受限沙箱计算",
    "analyst_fallback": "回退确定性统计",
    "analyst_verify": "数值核对",
    "supervisor_request": "汇总回答",
    "supervisor_failed": "链路失败",
    "request": "请求完成",
    "query": "执行查询",
}


def record_event(path: Path | None, trace_id: str, step: str, **fields) -> None:
    if path is None:
        return
    event = {"time": datetime.now(timezone.utc).isoformat(), "trace_id": trace_id, "step": step, **fields}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False) + "\n"
        with _lock, path.open("a", encoding="utf-8") as stream:
            stream.write(line)
    except OSError:
        logger.warning("Could not write BI trace event.")


def read_trace(path: Path | None, trace_id: str) -> list[dict]:
    """按顺序取出某一次请求记录的全部事件。

    参数：
        path: 追踪文件路径。
        trace_id: 请求编号。
    返回：
        事件列表。
    """
    if path is None or not trace_id:
        return []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events = []
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("trace_id") == trace_id:
            events.append(event)
    return events


def export_trace_summary(path: Path | None, trace_id: str) -> dict:
    """把一次请求的轨迹聚合成可直接展示的摘要。

    参数：
        path: 追踪文件路径。
        trace_id: 请求编号。
    返回：
        含步骤、耗时与 Token 的摘要字典。
    """
    events = read_trace(path, trace_id)
    steps = []
    input_tokens = 0
    output_tokens = 0
    elapsed_ms = 0
    for event in events:
        step = str(event.get("step") or "")
        if event.get("input_tokens"):
            input_tokens += int(event["input_tokens"])
        if event.get("output_tokens"):
            output_tokens += int(event["output_tokens"])
        if event.get("elapsed_ms"):
            elapsed_ms += int(event["elapsed_ms"])
        steps.append(
            {
                "step": step,
                "label": STEP_LABELS.get(step, step),
                "status": event.get("status") or "",
                "elapsed_ms": event.get("elapsed_ms"),
                "detail": {
                    key: value
                    for key, value in event.items()
                    if key not in {"time", "trace_id", "step", "status", "elapsed_ms", "input_tokens", "output_tokens"}
                },
            }
        )
    return {
        "trace_id": trace_id,
        "events": len(events),
        "steps": steps,
        "elapsed_ms": elapsed_ms,
        "input_tokens": input_tokens or None,
        "output_tokens": output_tokens or None,
    }
