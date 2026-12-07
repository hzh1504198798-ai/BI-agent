import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

_lock = Lock()
logger = logging.getLogger(__name__)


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
