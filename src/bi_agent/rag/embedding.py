"""Embedding providers with an offline fallback.

Why two backends: DeepSeek has no embedding endpoint, so vector search depends on
a third party (Aliyun DashScope). A missing key or an exhausted quota must not
block ingestion, indexing, tests or a demo. The local provider is deterministic,
needs no network and keeps the pipeline honest about what is degraded.
"""

import hashlib
import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

DEFAULT_DIMENSIONS = 1024
DASHSCOPE_BATCH = 10
MAX_RETRIES = 3

ASCII_RUN = re.compile(r"[a-z0-9_]+")
CJK_RUN = re.compile(r"[\u3400-\u9fff]+")


class EmbeddingError(RuntimeError):
    """An embedding provider could not produce vectors."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class EmbedderStatus:
    """What the pipeline actually used, and why."""

    backend: str
    configured: str
    ok: bool
    degraded: bool
    dimensions: int
    code: str | None = None
    message: str | None = None

    def describe(self) -> str:
        if self.ok and not self.degraded:
            return f"向量后端 {self.backend}（{self.dimensions} 维）"
        if self.message:
            return f"向量后端 {self.backend}（{self.dimensions} 维）· {self.message}"
        return f"向量后端 {self.backend}（{self.dimensions} 维）"


class EmbeddingProvider(Protocol):
    name: str
    dimensions: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _tokens(text: str) -> Counter:
    lowered = text.casefold()
    counts: Counter = Counter()
    for run in ASCII_RUN.findall(lowered):
        counts[run] += 1
    for run in CJK_RUN.findall(lowered):
        for size in (2, 3):
            if len(run) < size:
                continue
            for offset in range(len(run) - size + 1):
                counts[run[offset:offset + size]] += 1
    if not counts:
        counts[lowered.strip() or "empty"] += 1
    return counts


class LocalHashingEmbedder:
    """Signed feature hashing over character n-grams.

    Deterministic across processes (blake2b, never Python's salted ``hash``), so
    indexes and tests reproduce exactly. Good for keyword-level recall in Chinese
    and English; it does not model synonyms.
    """

    name = "local"

    def __init__(self, dimensions: int = DEFAULT_DIMENSIONS):
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token, count in _tokens(text).items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(value * value for value in vector))
        if not norm:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]


def _classify(exc: Exception) -> EmbeddingError:
    status = getattr(exc, "status_code", None)
    body = str(exc)
    lowered = body.casefold()
    if "allocationquota" in lowered or "freetieronly" in lowered or "quota" in lowered:
        return EmbeddingError(
            "quota_exhausted",
            "阿里云 embedding 额度不可用（免费额度已用尽或仅限免费额度），已降级为本地向量。",
        )
    if status == 401:
        return EmbeddingError("authentication", "DASHSCOPE_API_KEY 无效，已降级为本地向量。")
    if status == 403:
        return EmbeddingError("access", "阿里云拒绝了 embedding 请求，已降级为本地向量。")
    if status == 429:
        return EmbeddingError("rate_limit", "embedding 请求过于频繁，已降级为本地向量。")
    if status is not None and 400 <= status < 500:
        return EmbeddingError("request", f"embedding 请求被拒绝：{body[:160]}")
    if "connection" in type(exc).__name__.casefold() or "timeout" in type(exc).__name__.casefold():
        return EmbeddingError("connection", "无法连接阿里云 embedding 服务，已降级为本地向量。")
    return EmbeddingError("service", f"embedding 服务异常：{body[:160]}")


class DashScopeEmbedder:
    """Aliyun DashScope embeddings over its OpenAI-compatible endpoint."""

    name = "dashscope"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        dimensions: int = DEFAULT_DIMENSIONS,
        *,
        timeout: float = 20.0,
        client=None,
    ):
        if not api_key:
            raise EmbeddingError("missing_key", "未配置 DASHSCOPE_API_KEY。")
        self.dimensions = dimensions
        self.model = model
        if client is not None:
            self.client = client
        else:
            from openai import OpenAI

            self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), DASHSCOPE_BATCH):
            batch = list(texts[start:start + DASHSCOPE_BATCH])
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        last: EmbeddingError | None = None
        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                    dimensions=self.dimensions,
                )
                ordered = sorted(response.data, key=lambda item: item.index)
                return [list(item.embedding) for item in ordered]
            except Exception as exc:  # provider SDK raises many types
                error = _classify(exc)
                last = error
                retryable = error.code in {"rate_limit", "service", "connection"}
                if not retryable or attempt == MAX_RETRIES - 1:
                    raise error from exc
                time.sleep(1.2 * (attempt + 1))
        raise last or EmbeddingError("service", "embedding 请求失败。")


def normalise(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return list(vector)
    return [value / norm for value in vector]


def build_embedder(
    *,
    backend: str,
    api_key: str,
    base_url: str,
    model: str,
    dimensions: int = DEFAULT_DIMENSIONS,
    client=None,
) -> EmbeddingProvider:
    """Construct a provider without probing it."""
    backend = (backend or "auto").casefold()
    if backend == "local":
        return LocalHashingEmbedder(dimensions)
    if backend == "dashscope" or (backend == "auto" and api_key):
        try:
            return DashScopeEmbedder(api_key, base_url, model, dimensions, client=client)
        except EmbeddingError:
            return LocalHashingEmbedder(dimensions)
    return LocalHashingEmbedder(dimensions)


def probe(embedder: EmbeddingProvider) -> EmbedderStatus:
    """Prove the provider works with one tiny call, then fall back if it does not."""
    if embedder.name == "local":
        return EmbedderStatus(
            backend="local",
            configured="auto",
            ok=True,
            degraded=False,
            dimensions=embedder.dimensions,
        )
    try:
        embedder.embed(["embedding probe 探针"])
    except EmbeddingError as exc:
        return EmbedderStatus(
            backend="local",
            configured="dashscope",
            ok=False,
            degraded=True,
            dimensions=embedder.dimensions,
            code=exc.code,
            message=exc.message,
        )
    return EmbedderStatus(
        backend="dashscope",
        configured="dashscope",
        ok=True,
        degraded=False,
        dimensions=embedder.dimensions,
    )


@lru_cache(maxsize=8)
def _cached_prepare(backend: str, api_key: str, base_url: str, model: str, dimensions: int):
    configured = (backend or "auto").casefold()
    requested = build_embedder(
        backend=configured,
        api_key=api_key,
        base_url=base_url,
        model=model,
        dimensions=dimensions,
    )
    status = probe(requested)
    if status.degraded:
        provider: EmbeddingProvider = LocalHashingEmbedder(dimensions)
    else:
        provider = requested
    return provider, EmbedderStatus(
        backend=provider.name,
        configured=configured,
        ok=status.ok,
        degraded=status.degraded,
        dimensions=int(dimensions),
        code=status.code,
        message=status.message,
    )


def prepare_embedder(config, *, use_cache: bool = True) -> tuple[EmbeddingProvider, EmbedderStatus]:
    """Pick and verify the embedding backend for this configuration."""
    dimensions = int(getattr(config, "embedding_dimensions", DEFAULT_DIMENSIONS) or DEFAULT_DIMENSIONS)
    args = (
        getattr(config, "embedding_backend", "auto"),
        getattr(config, "dashscope_api_key", "") or "",
        getattr(config, "dashscope_base_url", "") or "",
        getattr(config, "embedding_model", "text-embedding-v3") or "text-embedding-v3",
        dimensions,
    )
    if use_cache:
        return _cached_prepare(*args)
    return _cached_prepare.__wrapped__(*args)
