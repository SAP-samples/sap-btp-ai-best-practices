"""Tests for the Responses API wrapper and the LLM token-usage events.

Run:
    .venv/bin/python -m pytest tests/test_document_request_llm.py -v
"""

from __future__ import annotations

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from api.app.document_requests.extraction_service import ExtractionService
from api.app.document_requests.llm import create_response_text
from api.app.document_requests.models import GmailEmail
from api.app.document_requests.settings import DocumentRequestSettings
from api.app.observability.llm_usage_logging import extract_token_usage, llm_call_context


def responses_usage() -> SimpleNamespace:
    """Return a Responses-API-shaped usage object with 10 cached input tokens."""
    return SimpleNamespace(
        input_tokens=120,
        input_tokens_details=SimpleNamespace(cached_tokens=10, cache_write_tokens=0),
        output_tokens=30,
        output_tokens_details=SimpleNamespace(reasoning_tokens=5),
        total_tokens=150,
    )


class FakeResponses:
    """Fake Gen AI Hub Responses client recording calls."""

    def __init__(self, output_text: str = "hello", error: Exception | None = None) -> None:
        self.output_text = output_text
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(output_text=self.output_text, usage=responses_usage())


def stdout_events(buffer: io.StringIO) -> list[dict]:
    """Parse JSON usage events from captured stdout."""
    return [json.loads(line) for line in buffer.getvalue().splitlines() if line.startswith("{")]


class CreateResponseTextTests(unittest.TestCase):
    def test_sends_low_reasoning_without_temperature_or_output_cap(self) -> None:
        client = FakeResponses()
        with redirect_stdout(io.StringIO()):
            text = create_response_text(client, model="gpt-6-luna", instructions="sys", user_input="hi")
        self.assertEqual(text, "hello")
        call = client.calls[0]
        self.assertEqual(call["model"], "gpt-6-luna")
        self.assertEqual(call["reasoning"], {"effort": "low"})
        self.assertEqual(call["instructions"], "sys")
        self.assertEqual(call["input"], "hi")
        self.assertNotIn("temperature", call)
        self.assertNotIn("max_output_tokens", call)

    def test_success_event_carries_context_and_cache_split(self) -> None:
        buffer = io.StringIO()
        vcap = json.dumps({"application_name": "api", "space_name": "dev", "organization_name": "org"})
        with patch.dict(os.environ, {"VCAP_APPLICATION": vcap}), redirect_stdout(buffer):
            with llm_call_context(route="/api/x", actor_type="batch", correlation_id="msg-1", user_id="alice"):
                create_response_text(FakeResponses(), model="gpt-6-luna", instructions="s", user_input="u")
        [event] = stdout_events(buffer)
        self.assertEqual(event["schema_version"], "btp.llm_usage.v1")
        self.assertEqual(event["event_type"], "llm_usage")
        self.assertEqual((event["app_name"], event["space_name"], event["org_name"]), ("api", "dev", "org"))
        self.assertEqual((event["route"], event["actor_type"], event["correlation_id"]), ("/api/x", "batch", "msg-1"))
        self.assertEqual(event["llm_endpoint"], "responses")
        self.assertEqual(event["outcome"], "success")
        self.assertEqual(event["input_tokens"], 110)
        self.assertEqual(event["cache_read_input_tokens"], 10)
        self.assertEqual(event["cached_input_tokens"], 10)
        self.assertEqual(event["cache_write_input_tokens"], 0)
        self.assertEqual(event["input_total_tokens"], 120)
        self.assertEqual(event["output_tokens"], 30)
        self.assertEqual(event["total_tokens"], 150)
        self.assertNotIn("alice", buffer.getvalue())
        self.assertIsNotNone(event["user_hash"])

    def test_error_emits_error_event_and_reraises(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer), self.assertRaises(RuntimeError):
            create_response_text(FakeResponses(error=RuntimeError("boom")), model="m", instructions="s", user_input="u")
        [event] = stdout_events(buffer)
        self.assertEqual(event["outcome"], "error")
        self.assertEqual(event["total_tokens"], 0)


class TokenUsageNormalizationTests(unittest.TestCase):
    def test_chat_completions_usage(self) -> None:
        usage = extract_token_usage(
            {"usage": {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57, "prompt_tokens_details": {"cached_tokens": 20}}}
        )
        self.assertEqual((usage.input_tokens, usage.cache_read_input_tokens, usage.input_total_tokens), (30, 20, 50))
        self.assertEqual((usage.output_tokens, usage.total_tokens), (7, 57))

    def test_bedrock_usage_adds_cache_to_input_total(self) -> None:
        usage = extract_token_usage(
            {"usage": {"inputTokens": 40, "outputTokens": 5, "cacheReadInputTokens": 8, "cacheWriteInputTokens": 2}}
        )
        self.assertEqual((usage.input_tokens, usage.input_total_tokens, usage.total_tokens), (40, 50, 55))


class ExtractionServiceTests(unittest.TestCase):
    def test_extraction_uses_extractor_model_and_parses_output_text(self) -> None:
        settings = DocumentRequestSettings.from_env()
        client = FakeResponses(output_text='```json\n{"is_document_request": false, "reason": "spam", "confidence": 0.9}\n```')
        email = GmailEmail(gmail_message_id="m1", thread_id="t1", sender_email="a@example.com", subject="s", body="b")
        with redirect_stdout(io.StringIO()):
            result = ExtractionService(settings, responses_client=client).extract(email)
        self.assertEqual(client.calls[0]["model"], settings.extractor_model)
        self.assertFalse(result.extraction.is_document_request)
        self.assertEqual(result.validation_errors, [])


if __name__ == "__main__":
    unittest.main()
