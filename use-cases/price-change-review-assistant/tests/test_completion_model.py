from __future__ import annotations

import json
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from api.app.price_changes.completion_model import (
    CompletionDecision,
    CompletionModelClient,
    CompletionResponse,
    coerce_completion_response,
)
from api.app.price_changes.llm_usage_logging import LlmUsageContext
from api.app.price_changes.token_usage import TokenUsageTracker


class FakeUsage:
    """Fake provider usage metadata for completion token tracking tests."""

    def __init__(self, input_tokens: int, output_tokens: int, total_tokens: int) -> None:
        """Create fake usage metadata.

        Args:
            input_tokens: Number of prompt/input tokens.
            output_tokens: Number of completion/output tokens.
            total_tokens: Total token count reported by the provider.

        Returns:
            None.
        """
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.total_tokens = total_tokens


class FakeCompletionResponse:
    """Fake model response that carries parsed completion data and token usage."""

    def __init__(self, parsed: CompletionResponse) -> None:
        """Create a fake response object.

        Args:
            parsed: Parsed completion payload returned through the ``parsed`` attribute.

        Returns:
            None.
        """
        self.parsed = parsed
        self.usage = FakeUsage(input_tokens=101, output_tokens=29, total_tokens=130)


class FakeCompletionClient:
    """Fake client that captures completion payloads passed to ``invoke``."""

    def __init__(self, response: FakeCompletionResponse) -> None:
        """Create a fake completion client.

        Args:
            response: Fake response returned by ``invoke``.

        Returns:
            None.
        """
        self.response = response
        self.payloads: list[dict[str, object]] = []

    def invoke(self, payload: dict[str, object]) -> FakeCompletionResponse:
        """Return the configured response while recording the payload.

        Args:
            payload: Completion payload supplied by the client under test.

        Returns:
            Configured fake response.
        """
        self.payloads.append(payload)
        return self.response


class FailingCompletionClient:
    """Fake completion client that raises a provider error."""

    def invoke(self, _payload: dict[str, object]) -> object:
        """Raise a provider-like failure."""
        raise RuntimeError("completion provider unavailable")


class FakeMessage:
    """Fake LangChain-style message with string content."""

    def __init__(self, content: str) -> None:
        """Create a fake message.

        Args:
            content: JSON content returned by a model-like object.

        Returns:
            None.
        """
        self.content = content


class FakeRawMessage:
    """Fake raw LangChain message that carries token usage metadata."""

    def __init__(self) -> None:
        """Create a fake raw message with usage metadata.

        Returns:
            None.
        """
        self.usage_metadata = {"input_tokens": 55, "output_tokens": 21, "total_tokens": 76}


class FakeStructuredChatModel:
    """Fake structured-output runnable returned by a chat model."""

    def __init__(self, parsed: CompletionResponse, include_raw: bool) -> None:
        """Create a fake structured runnable.

        Args:
            parsed: Parsed response returned by the runnable.
            include_raw: Whether the runnable should include raw usage metadata.

        Returns:
            None.
        """
        self.parsed = parsed
        self.include_raw = include_raw
        self.messages: list[list[object]] = []

    def invoke(self, messages: list[object]) -> CompletionResponse | dict[str, object]:
        """Return parsed output, optionally wrapped with raw token metadata.

        Args:
            messages: System and human messages passed to the structured runnable.

        Returns:
            Parsed completion response or LangChain include_raw-style wrapper.
        """
        self.messages.append(messages)
        if self.include_raw:
            return {"raw": FakeRawMessage(), "parsed": self.parsed, "parsing_error": None}
        return self.parsed


class FakeChatModel:
    """Fake chat model that records structured-output construction options."""

    def __init__(self, parsed: CompletionResponse) -> None:
        """Create a fake chat model.

        Args:
            parsed: Parsed response returned by its structured runnable.

        Returns:
            None.
        """
        self.parsed = parsed
        self.with_structured_output_calls: list[dict[str, object]] = []
        self.structured_runnables: list[FakeStructuredChatModel] = []

    def with_structured_output(self, **kwargs: object) -> FakeStructuredChatModel:
        """Return a fake structured runnable while recording keyword arguments.

        Args:
            kwargs: Structured output options supplied by the client under test.

        Returns:
            Fake structured chat runnable.
        """
        self.with_structured_output_calls.append(kwargs)
        structured = FakeStructuredChatModel(
            parsed=self.parsed,
            include_raw=bool(kwargs.get("include_raw")),
        )
        self.structured_runnables.append(structured)
        return structured


class CompletionModelTests(unittest.TestCase):
    """Tests for Stage 2 completion schema coercion and client behavior."""

    def test_coerce_completion_response_validates_item_indexed_rows_from_dict(self) -> None:
        payload = {
            "items": [
                {
                    "item_index": 0,
                    "supplier_id": "SUP-100",
                    "material_number": "MAT-1",
                    "requested_new_price": "12.50",
                    "confidence": 0.92,
                    "notes": "Matched S/4 context.",
                    "unresolved_fields": [],
                },
                {
                    "item_index": 1,
                    "material_description": "Blue backpack",
                    "confidence": 0.25,
                    "unresolved_fields": ["supplier_id", "original_price"],
                },
            ]
        }

        response = coerce_completion_response(payload)

        self.assertIsInstance(response, CompletionResponse)
        self.assertEqual([item.item_index for item in response.items], [0, 1])
        self.assertEqual(response.items[0].supplier_id, "SUP-100")
        self.assertEqual(response.items[1].unresolved_fields, ["supplier_id", "original_price"])

    def test_completion_decision_allows_explicit_null_values_for_unresolved_fields(self) -> None:
        decision = CompletionDecision(
            item_index=2,
            supplier_id=None,
            supplier_name=None,
            supplier_email=None,
            material_number=None,
            material_description=None,
            original_price=None,
            requested_new_price=None,
            currency=None,
            uom=None,
            effective_from=None,
            effective_to=None,
            unresolved_fields=["supplier_id", "material_number"],
        )

        self.assertIsNone(decision.supplier_id)
        self.assertIsNone(decision.effective_to)
        self.assertEqual(decision.confidence, 0.0)

    def test_complete_records_token_usage_under_completion_stage(self) -> None:
        parsed = CompletionResponse(
            items=[
                CompletionDecision(
                    item_index=0,
                    supplier_id="SUP-200",
                    material_number="MAT-2",
                    requested_new_price="42.00",
                )
            ]
        )
        fake_response = FakeCompletionResponse(parsed=parsed)
        fake_client = FakeCompletionClient(response=fake_response)
        tracker = TokenUsageTracker()
        client = CompletionModelClient(model_name="gpt-5.4", client=fake_client)

        result = client.complete(
            {"items": [{"item_index": 0}]},
            token_usage_tracker=tracker,
            gmail_message_id="gmail-1",
            extraction_id="ext-1",
        )
        report = tracker.report()

        self.assertIs(result, parsed)
        self.assertEqual(fake_client.payloads, [{"items": [{"item_index": 0}]}])
        self.assertEqual(report.records[0].stage, "completion")
        self.assertEqual(report.records[0].model_name, "gpt-5.4")
        self.assertEqual(report.records[0].gmail_message_id, "gmail-1")
        self.assertEqual(report.records[0].extraction_id, "ext-1")
        self.assertEqual(report.records[0].input_tokens, 101)
        self.assertEqual(report.records[0].output_tokens, 29)
        self.assertEqual(report.records[0].total_tokens, 130)

    def test_coerce_completion_response_accepts_json_string_and_parsed_wrapper(self) -> None:
        payload = {"items": [{"item_index": 4, "currency": "EUR", "unresolved_fields": []}]}
        from_json = coerce_completion_response(json.dumps(payload))
        from_message = coerce_completion_response(FakeMessage(json.dumps(payload)))
        from_wrapper = coerce_completion_response({"parsed": payload})

        self.assertEqual(from_json.items[0].currency, "EUR")
        self.assertEqual(from_message.items[0].item_index, 4)
        self.assertEqual(from_wrapper.items[0].currency, "EUR")

    def test_non_responses_branch_records_usage_from_include_raw_wrapper(self) -> None:
        parsed = CompletionResponse(
            items=[CompletionDecision(item_index=3, supplier_id="SUP-300", confidence=0.8)]
        )
        fake_chat_model = FakeChatModel(parsed=parsed)
        tracker = TokenUsageTracker()
        client = CompletionModelClient(model_name="gpt-4.1")

        with patch(
            "api.app.price_changes.completion_model.make_genai_hub_chat_model",
            return_value=fake_chat_model,
        ):
            result = client.complete(
                {"items": [{"item_index": 3}]},
                token_usage_tracker=tracker,
                gmail_message_id="gmail-raw",
                extraction_id="ext-raw",
            )
        report = tracker.report()

        self.assertIs(result, parsed)
        self.assertTrue(fake_chat_model.with_structured_output_calls[0]["include_raw"])
        self.assertEqual(report.records[0].stage, "completion")
        self.assertTrue(report.records[0].usage_available)
        self.assertEqual(report.records[0].input_tokens, 55)
        self.assertEqual(report.records[0].output_tokens, 21)
        self.assertEqual(report.records[0].total_tokens, 76)

    def test_complete_emits_responses_cloud_logging_success_event(self) -> None:
        parsed = CompletionResponse(items=[CompletionDecision(item_index=0, supplier_id="SUP-200")])
        fake_response = FakeCompletionResponse(parsed=parsed)
        fake_client = FakeCompletionClient(response=fake_response)
        context = LlmUsageContext(
            route="/api/emails/manual",
            method="POST",
            user_id="buyer@example.com",
            client_host="browser",
            correlation_id="corr-completion",
        )
        client = CompletionModelClient(model_name="gpt-5.4", client=fake_client)
        output = io.StringIO()

        with redirect_stdout(output):
            client.complete({"items": [{"item_index": 0}]}, llm_usage_context=context)

        event = json.loads(output.getvalue().strip())
        self.assertEqual(event["model"], "gpt-5.4")
        self.assertEqual(event["llm_endpoint"], "responses")
        self.assertEqual(event["outcome"], "success")
        self.assertEqual(event["input_tokens"], 101)
        self.assertEqual(event["output_tokens"], 29)
        self.assertEqual(event["correlation_id"], "corr-completion")

    def test_complete_emits_cloud_logging_error_event(self) -> None:
        context = LlmUsageContext(
            route="/api/emails/manual",
            method="POST",
            user_id=None,
            client_host="browser",
            correlation_id="corr-completion-error",
        )
        client = CompletionModelClient(model_name="gpt-5.4", client=FailingCompletionClient())
        output = io.StringIO()

        with self.assertRaises(RuntimeError):
            with redirect_stdout(output):
                client.complete({"items": [{"item_index": 0}]}, llm_usage_context=context)

        event = json.loads(output.getvalue().strip())
        self.assertEqual(event["model"], "gpt-5.4")
        self.assertEqual(event["llm_endpoint"], "responses")
        self.assertEqual(event["outcome"], "error")
        self.assertEqual(event["input_tokens"], 0)
        self.assertEqual(event["output_tokens"], 0)

    def test_complete_emits_langchain_cloud_logging_success_event(self) -> None:
        parsed = CompletionResponse(items=[CompletionDecision(item_index=3, supplier_id="SUP-300")])
        fake_chat_model = FakeChatModel(parsed=parsed)
        context = LlmUsageContext(
            route="/api/emails/fetch-new",
            method="POST",
            user_id="buyer@example.com",
            client_host="browser",
            correlation_id="corr-langchain",
        )
        client = CompletionModelClient(model_name="gpt-4.1")
        output = io.StringIO()

        with patch(
            "api.app.price_changes.completion_model.make_genai_hub_chat_model",
            return_value=fake_chat_model,
        ):
            with redirect_stdout(output):
                client.complete({"items": [{"item_index": 3}]}, llm_usage_context=context)

        event = json.loads(output.getvalue().strip())
        self.assertEqual(event["model"], "gpt-4.1")
        self.assertEqual(event["llm_endpoint"], "chat.completions")
        self.assertEqual(event["outcome"], "success")
        self.assertEqual(event["input_tokens"], 55)
        self.assertEqual(event["output_tokens"], 21)


if __name__ == "__main__":
    unittest.main()
