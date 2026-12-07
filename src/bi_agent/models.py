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
    def __init__(self, message: str, *, code: str = "model_response"):
        super().__init__(message)
        self.code = code


class DeepSeekModel:
    def __init__(self, config: Config):
        from openai import OpenAI

        if not config.api_key:
            raise ModelError("请在本地配置 DeepSeek 密钥。", code="model_authentication")
        self.model = config.model
        self.max_output_tokens = 512
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=20, max_retries=0)

    def complete(self, prompt: str) -> ModelResponse:
        from openai import APIConnectionError, APITimeoutError, OpenAIError

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_output_tokens,
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
            )
        except APITimeoutError as exc:
            raise ModelError("DeepSeek 请求超时，请稍后重试。", code="model_timeout") from exc
        except APIConnectionError as exc:
            raise ModelError("DeepSeek 连接失败，请检查网络后重试。", code="model_connection") from exc
        except OpenAIError as exc:
            failures = {
                401: ("model_authentication", "DeepSeek 无法验证密钥，请检查本地配置。"),
                402: ("model_balance", "DeepSeek 账户余额不足，请检查账户。"),
                403: ("model_access", "DeepSeek 拒绝访问，请检查当前账户和接口权限。"),
                429: ("model_rate_limit", "DeepSeek 请求过于频繁，请稍后重试。"),
            }
            code, message = failures.get(
                getattr(exc, "status_code", None), ("model_service", "DeepSeek 暂时无法完成请求，请稍后重试。"),
            )
            raise ModelError(message, code=code) from exc

        choice = completion.choices[0] if completion.choices else None
        if choice is None or choice.finish_reason != "stop" or not choice.message.content:
            raise ModelError("DeepSeek 返回了空白或不完整的结果，请重试。")
        try:
            payload = json.loads(choice.message.content)
        except (ValueError, TypeError) as exc:
            raise ModelError("DeepSeek 未返回可解析的分析计划，请重试。") from exc
        if not isinstance(payload, dict):
            raise ModelError("DeepSeek 未返回可解析的分析计划，请重试。")
        usage = completion.usage
        return ModelResponse(
            payload=payload,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )
