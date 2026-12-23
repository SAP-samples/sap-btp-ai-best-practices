from __future__ import annotations

import unittest

from api.app.price_changes.token_usage import TokenUsageTracker, normalize_token_usage


class FakeNativeUsage:
    def __init__(self, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> None:
        """Create fake native OpenAI-compatible token metadata.

        Args:
            prompt_tokens: Prompt token count.
            completion_tokens: Completion token count.
            total_tokens: Total token count.
        """
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class FakeNativeResponse:
    def __init__(self, usage: FakeNativeUsage) -> None:
        """Create fake native response with a usage object.

        Args:
            usage: Fake native token metadata.
        """
        self.usage = usage


class FakeLangChainMessage:
    def __init__(self, usage_metadata: dict[str, int] | None = None) -> None:
        """Create fake LangChain AIMessage-style usage metadata.

        Args:
            usage_metadata: Fake LangChain usage metadata dictionary.
        """
        self.usage_metadata = usage_metadata


class FakeResponsesUsage:
    def __init__(self, input_tokens: int, output_tokens: int, total_tokens: int) -> None:
        """Create fake OpenAI Responses token metadata."""
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.total_tokens = total_tokens


class FakeResponsesResponse:
    def __init__(self, usage: FakeResponsesUsage) -> None:
        """Create fake OpenAI Responses result with usage metadata."""
        self.usage = usage


class FakeGeminiResponse:
    def __init__(self) -> None:
        """Create fake Gemini response metadata."""
        self.usage_metadata = {
            "prompt_token_count": 19,
            "candidates_token_count": 5,
            "total_token_count": 24,
        }


class TokenUsageTests(unittest.TestCase):
    def test_normalize_native_openai_usage(self) -> None:
        response = FakeNativeResponse(FakeNativeUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18))

        self.assertEqual(normalize_token_usage(response), (11, 7, 18, True))

    def test_tracker_records_langchain_usage_metadata(self) -> None:
        tracker = TokenUsageTracker()

        tracker.record_response(
            stage="completion",
            model_name="gpt-4.1",
            response=FakeLangChainMessage({"input_tokens": 21, "output_tokens": 9, "total_tokens": 30}),
            gmail_message_id="m1",
            extraction_id="ext1",
            item_index=0,
        )
        report = tracker.report()

        self.assertEqual(report.records[0].input_tokens, 21)
        self.assertEqual(report.records[0].output_tokens, 9)
        self.assertEqual(report.records[0].total_tokens, 30)
        self.assertTrue(report.records[0].usage_available)
        self.assertEqual(report.by_stage["completion"].calls, 1)
        self.assertEqual(report.by_model["gpt-4.1"].total_tokens, 30)

    def test_tracker_records_structured_output_include_raw_response(self) -> None:
        tracker = TokenUsageTracker()
        structured_response = {
            "raw": FakeLangChainMessage({"input_tokens": 31, "output_tokens": 13, "total_tokens": 44}),
            "parsed": {"status": "ready_for_review"},
            "parsing_error": None,
        }

        tracker.record_response(
            stage="completion",
            model_name="gpt-4.1",
            response=structured_response,
            gmail_message_id="m2",
            extraction_id="ext2",
            item_index=1,
        )
        report = tracker.report()

        self.assertEqual(report.records[0].stage, "completion")
        self.assertEqual(report.records[0].input_tokens, 31)
        self.assertEqual(report.records[0].output_tokens, 13)
        self.assertEqual(report.records[0].total_tokens, 44)
        self.assertTrue(report.records[0].usage_available)

    def test_tracker_records_missing_usage_without_failing(self) -> None:
        tracker = TokenUsageTracker()

        tracker.record_response(stage="extractor", model_name="gpt-4o-mini", response=object())
        report = tracker.report()

        self.assertEqual(report.records[0].input_tokens, 0)
        self.assertEqual(report.records[0].output_tokens, 0)
        self.assertEqual(report.records[0].total_tokens, 0)
        self.assertFalse(report.records[0].usage_available)
        self.assertEqual(report.totals.calls, 1)

    def test_normalize_openai_responses_usage(self) -> None:
        response = FakeResponsesResponse(FakeResponsesUsage(input_tokens=15, output_tokens=6, total_tokens=21))

        self.assertEqual(normalize_token_usage(response), (15, 6, 21, True))

    def test_normalize_gemini_usage_metadata(self) -> None:
        self.assertEqual(normalize_token_usage(FakeGeminiResponse()), (19, 5, 24, True))

    def test_normalize_bedrock_mapping_usage(self) -> None:
        response = {"usage": {"inputTokens": 31, "outputTokens": 12, "totalTokens": 43}}

        self.assertEqual(normalize_token_usage(response), (31, 12, 43, True))

    def test_normalize_infers_output_tokens_from_total_when_missing(self) -> None:
        response = {"usage": {"input_tokens": 22, "total_tokens": 30}}

        self.assertEqual(normalize_token_usage(response), (22, 8, 30, True))


if __name__ == "__main__":
    unittest.main()
