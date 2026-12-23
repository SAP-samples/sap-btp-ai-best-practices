from __future__ import annotations

import unittest
import io
import json
from contextlib import redirect_stdout
from datetime import datetime, timezone
from unittest.mock import patch

from api.app.price_changes.attachments import build_email_attachment
from api.app.price_changes.extraction_service import (
    ExtractionService,
    normalize_raw_extraction_payload,
    strip_code_fences,
    supplement_extraction_material_numbers,
)
from api.app.price_changes.llm_usage_logging import LlmUsageContext
from api.app.price_changes.models import GmailEmail
from api.app.price_changes.settings import PriceChangeSettings
from api.app.price_changes.token_usage import TokenUsageTracker


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = FakeMessage(content)


class FakeUsage:
    def __init__(self, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> None:
        """Create fake native token usage metadata.

        Args:
            prompt_tokens: Prompt token count.
            completion_tokens: Completion token count.
            total_tokens: Total token count.
        """
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class FakeResponse:
    def __init__(self, content: str, usage: FakeUsage | None = None) -> None:
        """Create fake chat completion response.

        Args:
            content: Model message content.
            usage: Optional native token usage metadata.
        """
        self.choices = [FakeChoice(content)]
        self.usage = usage


class FakeCompletions:
    def __init__(self, content: str, usage: FakeUsage | None = None) -> None:
        """Create fake completions client.

        Args:
            content: Model message content returned by create.
            usage: Optional native token usage metadata.
        """
        self.content = content
        self.usage = usage

    def create(self, **_kwargs: object) -> FakeResponse:
        """Return a fake chat completion response.

        Args:
            _kwargs: Ignored provider call keyword arguments.

        Returns:
            FakeResponse with content and optional usage metadata.
        """
        return FakeResponse(self.content, usage=self.usage)


class FailingCompletions:
    """Fake completions endpoint that raises a provider error."""

    def create(self, **_kwargs: object) -> FakeResponse:
        """Raise a provider-like failure."""
        raise RuntimeError("provider unavailable")


class FailingChatClient:
    """Fake chat client with a failing completions endpoint."""

    def __init__(self) -> None:
        """Create the failing client."""
        self.completions = FailingCompletions()


class FakeChatClient:
    def __init__(self, content: str, usage: FakeUsage | None = None) -> None:
        """Create fake chat client with completions endpoint.

        Args:
            content: Model message content returned by completions.
            usage: Optional native token usage metadata.
        """
        self.completions = FakeCompletions(content, usage=usage)


class FakeLangChainResponse:
    def __init__(self, content: str) -> None:
        """Create a fake LangChain response.

        Args:
            content: Message content returned by the provider wrapper.
        """
        self.content = content


class FakeLangChainLlm:
    def __init__(self, content: str) -> None:
        """Create a fake LangChain LLM for provider-aware extraction tests.

        Args:
            content: Message content returned when invoke is called.
        """
        self.content = content
        self.messages: list[list[object]] = []

    def invoke(self, messages: list[object]) -> FakeLangChainResponse:
        """Return a fake LangChain message while capturing input messages.

        Args:
            messages: System and user messages passed to the LLM.

        Returns:
            Fake response with configured content.
        """
        self.messages.append(messages)
        return FakeLangChainResponse(self.content)


class FakeResponsesResponse:
    """Fake OpenAI Responses API response for attachment extraction tests."""

    def __init__(self, output_text: str) -> None:
        """Create a fake Responses result.

        Args:
            output_text: Model text returned by the fake response.
        """
        self.output_text = output_text
        self.usage = FakeUsage(222, 44, 266)


class FakeResponsesClient:
    """Fake Responses client that records attachment-aware extraction calls."""

    def __init__(self, output_text: str) -> None:
        """Create a fake client.

        Args:
            output_text: Text returned by create calls.
        """
        self.output_text = output_text
        self.create_calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> FakeResponsesResponse:
        """Record a Responses create call and return configured text.

        Args:
            kwargs: Native Responses API keyword arguments.

        Returns:
            Fake Responses result.
        """
        self.create_calls.append(kwargs)
        return FakeResponsesResponse(self.output_text)


class FailingResponsesClient:
    """Fake Responses client that raises provider errors."""

    def create(self, **_kwargs: object) -> FakeResponsesResponse:
        """Raise a provider-like failure."""
        raise RuntimeError("responses unavailable")


class FakeUnusedExtractionClient:
    """Fake regular extractor that should not be called by attachment tests."""

    def extract(self, *_args: object, **_kwargs: object) -> object:
        """Fail if the regular extractor path is used for attachment input."""
        raise AssertionError("regular extraction client should not be used for attachment extraction")


class ExtractionServiceTests(unittest.TestCase):
    def test_strip_code_fences_removes_json_fence(self) -> None:
        self.assertEqual(strip_code_fences("```json\n{\"a\": 1}\n```"), "{\"a\": 1}")

    def test_normalize_accepts_required_fields_only(self) -> None:
        extraction = normalize_raw_extraction_payload(
            {
                "is_price_request": True,
                "reason": "Supplier asks for a price update.",
                "confidence": 0.8,
            }
        )

        self.assertTrue(extraction.is_price_request)
        self.assertEqual(extraction.items, [])

    def test_normalize_preserves_relative_percent_item(self) -> None:
        extraction = normalize_raw_extraction_payload(
            {
                "is_price_request": True,
                "reason": "Supplier asks for a price update.",
                "confidence": 0.9,
                "items": [
                    {
                        "material_number": None,
                        "material_description": "cycling gloves",
                        "requested_price": {"mode": "relative_percent", "value": "20"},
                        "currency": None,
                        "confidence": 0.7,
                    }
                ],
            }
        )

        self.assertEqual(extraction.items[0].requested_price.mode, "relative_percent")
        self.assertEqual(extraction.items[0].requested_price.value, "20")

    def test_normalize_preserves_all_material_numbers(self) -> None:
        extraction = normalize_raw_extraction_payload(
            {
                "is_price_request": True,
                "reason": "Supplier asks for a price update.",
                "confidence": 0.9,
                "items": [
                    {
                        "material_number": "855544X",
                        "material_numbers": ["855544X", "8555440"],
                        "requested_price": {"mode": "absolute", "value": "25.00"},
                    }
                ],
            }
        )

        self.assertEqual(extraction.items[0].material_number, "855544X")
        self.assertEqual(extraction.items[0].material_numbers, ["855544X", "8555440"])

    def test_supplement_extraction_adds_material_numbers_from_email_body(self) -> None:
        extraction = normalize_raw_extraction_payload(
            {
                "is_price_request": True,
                "reason": "Supplier asks for a price update.",
                "confidence": 0.9,
                "items": [
                    {
                        "material_number": "855544X",
                        "requested_price": {"mode": "absolute", "value": "25.00"},
                    }
                ],
            }
        )
        email = GmailEmail(
            gmail_message_id="m1",
            sender_email="supplier.contact@example.com",
            email_date=datetime(2026, 5, 6, 9, 40, tzinfo=timezone.utc),
            subject="basketball price update",
            body="Please change the price for 855544X (should be 8555440) to EUR 25.00. Carlos - SUP019",
        )

        supplemented = supplement_extraction_material_numbers(extraction, email)

        self.assertEqual(supplemented.items[0].material_numbers, ["855544X", "8555440"])

    def test_supplement_extraction_keeps_multi_item_material_numbers_scoped(self) -> None:
        extraction = normalize_raw_extraction_payload(
            {
                "is_price_request": True,
                "reason": "Supplier asks for several price updates.",
                "confidence": 0.9,
                "items": [
                    {
                        "material_number": "8733053",
                        "material_description": "Soccer Cleats",
                        "requested_price": {"mode": "relative_percent", "value": "4.5%"},
                    },
                    {
                        "material_number": "8222441",
                        "material_description": "Running Socks",
                        "requested_price": {"mode": "absolute", "value": "12.50"},
                    },
                    {
                        "material_number": "8000112",
                        "material_description": "Training Bibs",
                        "requested_price": {"mode": "relative_amount", "value": "EUR 1.20"},
                    },
                ],
            }
        )
        email = GmailEmail(
            gmail_message_id="m-multi",
            sender_email="supplier.contact@example.com",
            email_date=datetime(2026, 5, 19, 10, 20, tzinfo=timezone.utc),
            subject="Multiple price changes - SUP003",
            body=(
                "1. Soccer Cleats model 8733053 should increase by 4.5%.\n"
                "2. Running Socks model 8222441 should be updated to EUR 12.50.\n"
                "3. Training Bibs model 8000112 should increase by EUR 1.20."
            ),
        )

        supplemented = supplement_extraction_material_numbers(extraction, email)

        self.assertEqual(supplemented.items[0].material_numbers, ["8733053"])
        self.assertEqual(supplemented.items[1].material_numbers, ["8222441"])
        self.assertEqual(supplemented.items[2].material_numbers, ["8000112"])

    def test_extract_returns_supplemented_material_numbers(self) -> None:
        settings = PriceChangeSettings(
            google_credentials_json_b64=None,
            google_token_json_b64=None,
            fetch_max_days=7,
            extractor_model="gpt-4o-mini",
            agent_model="gpt-4.1",
            gmail_mailbox_id="me",
        )
        raw_output = (
            '{"is_price_request": true, "reason": "Supplier asks for a price update.", '
            '"confidence": 0.9, "items": [{"material_number": "855544X", '
            '"requested_price": {"mode": "absolute", "value": "25.00"}}]}'
        )
        service = ExtractionService(settings=settings, chat_client=FakeChatClient(raw_output))
        email = GmailEmail(
            gmail_message_id="m2",
            sender_email="supplier.contact@example.com",
            email_date=datetime(2026, 5, 6, 9, 40, tzinfo=timezone.utc),
            subject="basketball price update",
            body="Please change the price for 855544X (should be 8555440) to EUR 25.00. Carlos - SUP019",
        )

        result = service.extract(email)

        self.assertEqual(result.validation_errors, [])
        self.assertEqual(result.extraction.items[0].material_numbers, ["855544X", "8555440"])

    def test_extract_uses_provider_aware_langchain_model_from_extractor_model_setting(self) -> None:
        settings = PriceChangeSettings(
            google_credentials_json_b64=None,
            google_token_json_b64=None,
            fetch_max_days=7,
            extractor_model="gemini-2.5-flash",
            agent_model="gpt-4.1",
            gmail_mailbox_id="me",
        )
        raw_output = '{"is_price_request": false, "reason": "Not a price request.", "confidence": 0.8, "items": []}'
        llm = FakeLangChainLlm(raw_output)
        email = GmailEmail(
            gmail_message_id="m-gemini",
            sender_email="supplier@example.com",
            email_date=datetime(2026, 5, 6, 9, 40, tzinfo=timezone.utc),
            subject="hello",
            body="Just checking in.",
        )

        with patch("api.app.price_changes.extraction_service.make_genai_hub_chat_model", return_value=llm) as factory:
            result = ExtractionService(settings=settings).extract(email)

        factory.assert_called_once_with("gemini-2.5-flash")
        self.assertEqual(result.validation_errors, [])
        self.assertFalse(result.extraction.is_price_request)
        self.assertEqual(len(llm.messages), 1)

    def test_extract_records_token_usage_when_tracker_is_provided(self) -> None:
        settings = PriceChangeSettings(
            google_credentials_json_b64=None,
            google_token_json_b64=None,
            fetch_max_days=7,
            extractor_model="gpt-4o-mini",
            agent_model="gpt-4.1",
            gmail_mailbox_id="me",
        )
        raw_output = '{"is_price_request": false, "reason": "Not a price request.", "confidence": 0.8, "items": []}'
        tracker = TokenUsageTracker()
        service = ExtractionService(
            settings=settings,
            chat_client=FakeChatClient(raw_output, usage=FakeUsage(101, 23, 124)),
        )
        email = GmailEmail(
            gmail_message_id="m-token",
            sender_email="supplier@example.com",
            email_date=datetime(2026, 5, 6, 9, 40, tzinfo=timezone.utc),
            subject="hello",
            body="Just checking in.",
        )

        service.extract(email, token_usage_tracker=tracker)
        report = tracker.report()

        self.assertEqual(report.records[0].stage, "extractor")
        self.assertEqual(report.records[0].model_name, "gpt-4o-mini")
        self.assertEqual(report.records[0].gmail_message_id, "m-token")
        self.assertEqual(report.records[0].input_tokens, 101)
        self.assertEqual(report.records[0].output_tokens, 23)
        self.assertEqual(report.records[0].total_tokens, 124)

    def test_extract_emits_cloud_logging_success_event(self) -> None:
        settings = PriceChangeSettings(
            google_credentials_json_b64=None,
            google_token_json_b64=None,
            fetch_max_days=7,
            extractor_model="gpt-4o-mini",
            agent_model="gpt-4.1",
            gmail_mailbox_id="me",
        )
        raw_output = '{"is_price_request": false, "reason": "Not a price request.", "confidence": 0.8, "items": []}'
        service = ExtractionService(
            settings=settings,
            chat_client=FakeChatClient(raw_output, usage=FakeUsage(101, 23, 124)),
        )
        email = GmailEmail(
            gmail_message_id="m-log",
            sender_email="supplier@example.com",
            email_date=datetime(2026, 5, 6, 9, 40, tzinfo=timezone.utc),
            subject="hello",
            body="Just checking in.",
        )
        context = LlmUsageContext(
            route="/api/emails/manual",
            method="POST",
            user_id="buyer@example.com",
            client_host="browser",
            correlation_id="corr-extract",
        )
        output = io.StringIO()

        with redirect_stdout(output):
            service.extract(email, llm_usage_context=context)

        event = json.loads(output.getvalue().strip())
        self.assertEqual(event["route"], "/api/emails/manual")
        self.assertEqual(event["model"], "gpt-4o-mini")
        self.assertEqual(event["llm_endpoint"], "chat.completions")
        self.assertEqual(event["outcome"], "success")
        self.assertEqual(event["input_tokens"], 101)
        self.assertEqual(event["output_tokens"], 23)
        self.assertEqual(event["correlation_id"], "corr-extract")

    def test_extract_emits_cloud_logging_error_event(self) -> None:
        settings = PriceChangeSettings(
            google_credentials_json_b64=None,
            google_token_json_b64=None,
            fetch_max_days=7,
            extractor_model="gpt-4o-mini",
            agent_model="gpt-4.1",
            gmail_mailbox_id="me",
        )
        service = ExtractionService(settings=settings, chat_client=FailingChatClient())
        email = GmailEmail(
            gmail_message_id="m-log-error",
            sender_email="supplier@example.com",
            email_date=datetime(2026, 5, 6, 9, 40, tzinfo=timezone.utc),
            subject="hello",
            body="Just checking in.",
        )
        context = LlmUsageContext(
            route="/api/emails/manual",
            method="POST",
            user_id=None,
            client_host="browser",
            correlation_id="corr-error",
        )
        output = io.StringIO()

        with self.assertRaises(RuntimeError):
            with redirect_stdout(output):
                service.extract(email, llm_usage_context=context)

        event = json.loads(output.getvalue().strip())
        self.assertEqual(event["outcome"], "error")
        self.assertEqual(event["input_tokens"], 0)
        self.assertEqual(event["output_tokens"], 0)
        self.assertEqual(event["actor_type"], "unknown")

    def test_extract_with_attachments_uses_responses_pdf_and_tabular_blocks(self) -> None:
        settings = PriceChangeSettings(
            google_credentials_json_b64=None,
            google_token_json_b64=None,
            fetch_max_days=7,
            extractor_model="gpt-4o-mini",
            agent_model="gpt-5.4",
            attachment_extractor_model="gpt-5.4",
            agent_reasoning_effort="low",
            gmail_mailbox_id="me",
        )
        raw_output = (
            '{"is_price_request": true, "reason": "Attachment asks for a price update.", '
            '"confidence": 0.91, "items": [{"material_number": "A1", '
            '"requested_price": {"mode": "absolute", "value": "12.50"}}]}'
        )
        responses_client = FakeResponsesClient(raw_output)
        tracker = TokenUsageTracker()
        service = ExtractionService(
            settings=settings,
            model_client=FakeUnusedExtractionClient(),
            attachment_responses_client=responses_client,
        )
        email = GmailEmail(
            gmail_message_id="m-attachments",
            sender_email="supplier@example.com",
            email_date=datetime(2026, 5, 6, 9, 40, tzinfo=timezone.utc),
            subject="Price file attached",
            body="Please review the attached files.",
        )
        attachments = [
            build_email_attachment("request.pdf", "application/pdf", b"%PDF-1.7 fake", source="manual"),
            build_email_attachment("prices.csv", "text/csv", b"sku,new_price\nA1,12.50\n", source="manual"),
        ]

        result = service.extract(email, attachments=attachments, token_usage_tracker=tracker)

        self.assertTrue(result.extraction.is_price_request)
        self.assertEqual(result.model_name, "gpt-5.4")
        call = responses_client.create_calls[0]
        self.assertEqual(call["model"], "gpt-5.4")
        self.assertEqual(call["reasoning"], {"effort": "low"})
        content = call["input"][0]["content"]
        self.assertEqual(content[0]["type"], "input_text")
        self.assertTrue(any(block["type"] == "input_file" and block["filename"] == "request.pdf" for block in content))
        self.assertTrue(any(block["type"] == "input_text" and "A1,12.50" in block["text"] for block in content))
        report = tracker.report()
        self.assertEqual(report.records[0].stage, "extractor")
        self.assertEqual(report.records[0].model_name, "gpt-5.4")
        self.assertEqual(report.records[0].input_tokens, 222)

    def test_extract_with_attachments_emits_responses_cloud_logging_event(self) -> None:
        settings = PriceChangeSettings(
            google_credentials_json_b64=None,
            google_token_json_b64=None,
            fetch_max_days=7,
            extractor_model="gpt-4o-mini",
            agent_model="gpt-5.4",
            attachment_extractor_model="gpt-5.4",
            agent_reasoning_effort="low",
            gmail_mailbox_id="me",
        )
        raw_output = '{"is_price_request": false, "reason": "No change.", "confidence": 0.8, "items": []}'
        service = ExtractionService(
            settings=settings,
            model_client=FakeUnusedExtractionClient(),
            attachment_responses_client=FakeResponsesClient(raw_output),
        )
        email = GmailEmail(
            gmail_message_id="m-attachment-log",
            sender_email="supplier@example.com",
            email_date=datetime(2026, 5, 6, 9, 40, tzinfo=timezone.utc),
            subject="Price file attached",
            body="Please review the attached files.",
        )
        attachment = build_email_attachment("request.pdf", "application/pdf", b"%PDF-1.7 fake", source="manual")
        context = LlmUsageContext(
            route="/api/emails/manual-with-attachments",
            method="POST",
            user_id="buyer@example.com",
            client_host="browser",
            correlation_id="corr-attachment",
        )
        output = io.StringIO()

        with redirect_stdout(output):
            service.extract(email, attachments=[attachment], llm_usage_context=context)

        event = json.loads(output.getvalue().strip())
        self.assertEqual(event["model"], "gpt-5.4")
        self.assertEqual(event["llm_endpoint"], "responses")
        self.assertEqual(event["outcome"], "success")
        self.assertEqual(event["input_tokens"], 222)

    def test_extract_with_attachments_emits_responses_error_event(self) -> None:
        settings = PriceChangeSettings(
            google_credentials_json_b64=None,
            google_token_json_b64=None,
            fetch_max_days=7,
            extractor_model="gpt-4o-mini",
            agent_model="gpt-5.4",
            attachment_extractor_model="gpt-5.4",
            gmail_mailbox_id="me",
        )
        service = ExtractionService(
            settings=settings,
            model_client=FakeUnusedExtractionClient(),
            attachment_responses_client=FailingResponsesClient(),
        )
        email = GmailEmail(
            gmail_message_id="m-attachment-error",
            sender_email="supplier@example.com",
            email_date=datetime(2026, 5, 6, 9, 40, tzinfo=timezone.utc),
            subject="Price file attached",
            body="Please review the attached files.",
        )
        attachment = build_email_attachment("request.pdf", "application/pdf", b"%PDF-1.7 fake", source="manual")
        context = LlmUsageContext(
            route="/api/emails/manual-with-attachments",
            method="POST",
            user_id=None,
            client_host="browser",
            correlation_id="corr-attachment-error",
        )
        output = io.StringIO()

        with self.assertRaises(RuntimeError):
            with redirect_stdout(output):
                service.extract(email, attachments=[attachment], llm_usage_context=context)

        event = json.loads(output.getvalue().strip())
        self.assertEqual(event["llm_endpoint"], "responses")
        self.assertEqual(event["outcome"], "error")

    def test_normalize_preserves_supplier_id(self) -> None:
        extraction = normalize_raw_extraction_payload(
            {
                "is_price_request": True,
                "reason": "Supplier asks for a price update.",
                "confidence": 0.9,
                "supplier_id": "SUP001",
                "items": [],
            }
        )

        self.assertEqual(extraction.supplier_id, "SUP001")

    def test_invalid_price_mode_fails_validation(self) -> None:
        with self.assertRaises(ValueError):
            normalize_raw_extraction_payload(
                {
                    "is_price_request": True,
                    "reason": "Supplier asks for a price update.",
                    "confidence": 0.9,
                    "items": [{"requested_price": {"mode": "computed", "value": "1"}}],
                }
            )


if __name__ == "__main__":
    unittest.main()
