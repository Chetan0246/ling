"""Offline unit tests for agent.telemetry."""

from __future__ import annotations

import json
import unittest

from agent.telemetry import (
    TimingCollector,
    aggregate_calls,
    parse_llama_response,
)


class TestTelemetry(unittest.TestCase):
    def test_parse_sse_stream_timings(self) -> None:
        sse = (
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":20},'
            b'"timings":{"cache_n":150,"prompt_n":50,"prompt_per_second":350.0,'
            b'"predicted_n":20,"predicted_per_second":22.8}}\n\n'
            b"data: [DONE]\n"
        )

        parsed = parse_llama_response(sse, "text/event-stream", 1000.0)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.prompt_tokens, 200)
        self.assertEqual(parsed.completion_tokens, 20)
        self.assertEqual(parsed.cache_hit_pct, 75.0)
        self.assertEqual(parsed.prompt_per_second, 350.0)
        self.assertEqual(parsed.predicted_per_second, 22.8)

    def test_parse_json_fallback_rates_and_aggregation(self) -> None:
        payload = json.dumps(
            {
                "usage": {"prompt_tokens": 80, "completion_tokens": 10},
                "timings": {
                    "cache_n": 40,
                    "prompt_n": 40,
                    "prompt_ms": 100.0,
                    "predicted_n": 10,
                    "predicted_ms": 400.0,
                },
            }
        ).encode("utf-8")

        parsed = parse_llama_response(payload, "application/json", 500.0)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.prompt_per_second, 400.0)
        self.assertEqual(parsed.predicted_per_second, 25.0)
        self.assertEqual(parsed.cache_hit_pct, 50.0)

        collector = TimingCollector()
        mark = collector.mark()
        collector.calls.append(parsed)
        since = collector.since(mark)
        avg_pp, avg_tg, avg_cache, max_prompt = aggregate_calls(since)
        self.assertEqual(avg_pp, 400.0)
        self.assertEqual(avg_tg, 25.0)
        self.assertEqual(avg_cache, 50.0)
        self.assertEqual(max_prompt, 80)

    def test_parse_empty_or_invalid_returns_none(self) -> None:
        self.assertIsNone(parse_llama_response(b"", "application/json", 10.0))
        self.assertIsNone(parse_llama_response(b"{not-json", "application/json", 10.0))


if __name__ == "__main__":
    unittest.main()
