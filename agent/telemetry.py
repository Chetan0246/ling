"""Shared wire-level llama-server timing and KV cache telemetry helpers."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, cast

import httpx


@dataclass
class CallTiming:
    """Wire-level llama-server timing and token metrics for a single /chat/completions call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_n: int = 0
    prompt_n: int = 0
    prompt_ms: float = 0.0
    prompt_per_second: float = 0.0
    predicted_n: int = 0
    predicted_ms: float = 0.0
    predicted_per_second: float = 0.0
    wall_ms: float = 0.0
    cache_hit_pct: float = 0.0


class TimingCollector:
    """Collects wire-level CallTiming entries across turns or benchmark steps."""

    def __init__(self) -> None:
        self.calls: list[CallTiming] = []

    def mark(self) -> int:
        return len(self.calls)

    def since(self, index: int) -> list[CallTiming]:
        return list(self.calls[index:])


class _InspectingByteStream(httpx.AsyncByteStream):
    """Transparent AsyncByteStream wrapper that buffers response bytes for timing extraction."""

    def __init__(
        self,
        inner: httpx.AsyncByteStream,
        on_complete: Callable[[bytes], None],
    ) -> None:
        self._inner = inner
        self._on_complete = on_complete
        self._chunks: list[bytes] = []
        self._emitted = False

    def _emit_once(self) -> None:
        if not self._emitted:
            self._emitted = True
            self._on_complete(b"".join(self._chunks))

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._inner:
                self._chunks.append(chunk)
                yield chunk
        finally:
            self._emit_once()

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._emit_once()


class LlamaTimingTransport(httpx.AsyncBaseTransport):
    """httpx transport wrapper that records llama-server timings on /chat/completions calls."""

    def __init__(self, collector: TimingCollector) -> None:
        self._inner = httpx.AsyncHTTPTransport()
        self._collector = collector

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.rstrip("/").endswith("/chat/completions"):
            return await self._inner.handle_async_request(request)

        t_start = time.perf_counter()
        response = await self._inner.handle_async_request(request)
        content_type = response.headers.get("content-type", "").lower()

        def _on_complete(raw_bytes: bytes) -> None:
            wall_ms = (time.perf_counter() - t_start) * 1000.0
            record = parse_llama_response(raw_bytes, content_type, wall_ms)
            if record is not None:
                self._collector.calls.append(record)

        wrapped_stream = _InspectingByteStream(
            cast(httpx.AsyncByteStream, response.stream),
            _on_complete,
        )
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=wrapped_stream,
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()


def parse_llama_response(
    raw_bytes: bytes,
    content_type: str,
    wall_ms: float,
) -> CallTiming | None:
    """Extract llama-server timings and usage from SSE streams or plain JSON responses."""
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return None

    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}

    is_sse = "text/event-stream" in content_type or text.startswith("data:")
    if is_sse:
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                if isinstance(obj.get("timings"), dict):
                    timings = obj["timings"]
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
    else:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(obj, dict):
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]

    if not timings and not usage:
        return None

    cache_n = int(timings.get("cache_n", 0) or 0)
    prompt_n = int(timings.get("prompt_n", 0) or 0)
    prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
    prompt_tps = float(timings.get("prompt_per_second", 0.0) or 0.0)
    predicted_n = int(timings.get("predicted_n", 0) or 0)
    predicted_ms = float(timings.get("predicted_ms", 0.0) or 0.0)
    predicted_tps = float(timings.get("predicted_per_second", 0.0) or 0.0)

    if prompt_tps == 0.0 and prompt_n > 0 and prompt_ms > 0:
        prompt_tps = prompt_n / (prompt_ms / 1000.0)
    if predicted_tps == 0.0 and predicted_n > 0 and predicted_ms > 0:
        predicted_tps = predicted_n / (predicted_ms / 1000.0)

    total_prompt_eval = cache_n + prompt_n
    cache_hit_pct = (cache_n / total_prompt_eval * 100.0) if total_prompt_eval > 0 else 0.0

    return CallTiming(
        prompt_tokens=int(usage.get("prompt_tokens", total_prompt_eval) or 0),
        completion_tokens=int(usage.get("completion_tokens", predicted_n) or 0),
        cache_n=cache_n,
        prompt_n=prompt_n,
        prompt_ms=round(prompt_ms, 2),
        prompt_per_second=round(prompt_tps, 2),
        predicted_n=predicted_n,
        predicted_ms=round(predicted_ms, 2),
        predicted_per_second=round(predicted_tps, 2),
        wall_ms=round(wall_ms, 2),
        cache_hit_pct=round(cache_hit_pct, 1),
    )


def aggregate_calls(calls: list[CallTiming]) -> tuple[float, float, float, int]:
    """Return (avg_prefill_tps, avg_decode_tps, avg_cache_hit_pct, max_prompt_tokens)."""
    pp_vals = [c.prompt_per_second for c in calls if c.prompt_per_second > 0]
    tg_vals = [c.predicted_per_second for c in calls if c.predicted_per_second > 0]
    cache_vals = [c.cache_hit_pct for c in calls if (c.cache_n + c.prompt_n) > 0]
    max_prompt = max((c.prompt_tokens for c in calls), default=0)

    avg_pp = round(statistics.mean(pp_vals), 2) if pp_vals else 0.0
    avg_tg = round(statistics.mean(tg_vals), 2) if tg_vals else 0.0
    avg_cache = round(statistics.mean(cache_vals), 1) if cache_vals else 0.0
    return avg_pp, avg_tg, avg_cache, max_prompt


_LlamaTimingTransport = LlamaTimingTransport
_parse_llama_response = parse_llama_response
_aggregate_calls = aggregate_calls
