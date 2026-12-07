import json
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values


@dataclass(frozen=True)
class Config:
    db_path: Path
    trace_path: Path
    base_url: str
    model: str
    api_key: str = field(repr=False)


def load_config(env_file: Path | None = Path(".env")) -> Config:
    local = dotenv_values(env_file, interpolate=False) if env_file and env_file.is_file() else {}

    def value(key: str, default: str = "") -> str:
        return os.getenv(key, local.get(key) or default)

    return Config(
        db_path=Path(value("BI_DB_PATH", "data/olist.db")),
        trace_path=Path(value("BI_TRACE_PATH", "artifacts/traces.jsonl")),
        base_url=value("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=value("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=value("DEEPSEEK_API_KEY"),
    )


@dataclass(frozen=True)
class ModelResponse:
    payload: dict[str, Any]
    input_tokens: int | None = None
    output_tokens: int | None = None


class FakeModel:
    def __init__(self, responses):
        self.responses = deque(responses)

    def complete(self, prompt: str) -> ModelResponse:
        return ModelResponse(payload=self.responses.popleft())


class ModelError(RuntimeError):
    pass


class DeepSeekModel:
    def __init__(self, config: Config):
        from openai import OpenAI

        if not config.api_key:
            raise ModelError("Configure DEEPSEEK_API_KEY to use the live model.")
        self.model = config.model
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=20, max_retries=0)

    def complete(self, prompt: str) -> ModelResponse:
        from openai import OpenAIError

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=900,
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
            )
        except OpenAIError as exc:
            raise ModelError(f"Model request failed ({type(exc).__name__}).") from exc

        choice = completion.choices[0] if completion.choices else None
        if choice is None or choice.finish_reason != "stop" or not choice.message.content:
            raise ModelError("Model response was missing or incomplete.")
        try:
            payload = json.loads(choice.message.content)
        except (ValueError, TypeError) as exc:
            raise ModelError("Model response was not valid JSON.") from exc
        if not isinstance(payload, dict):
            raise ModelError("Model response must be a JSON object.")
        usage = completion.usage
        return ModelResponse(
            payload=payload,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )
