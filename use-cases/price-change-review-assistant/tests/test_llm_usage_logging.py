from __future__ import annotations

import base64
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from api.app.price_changes.llm_usage_logging import (
    LlmUsageContext,
    actor_type_for_user,
    build_llm_usage_context_from_request,
    emit_llm_usage_event,
)


class LlmUsageLoggingTests(unittest.TestCase):
    """Tests for SAP Cloud Logging-compatible LLM usage events."""

    def test_emit_llm_usage_event_writes_compact_cloud_logging_json(self) -> None:
        """Verify stdout contains one compact event with CF metadata and no raw user id."""
        context = LlmUsageContext(
            route="/api/emails/manual",
            method="POST",
            user_id="supplier.user@example.com",
            client_host="unit-test-browser",
            correlation_id="corr-123",
        )
        vcap = {
            "application_name": "email-price-classifier-api",
            "space_name": "dev",
            "organization_name": "demo-org",
        }

        output = io.StringIO()
        with patch.dict(
            "os.environ",
            {"VCAP_APPLICATION": json.dumps(vcap), "LOG_USER_HASH_SALT": "salt"},
            clear=True,
        ):
            with redirect_stdout(output):
                emit_llm_usage_event(
                    context=context,
                    model="gpt-5.4",
                    llm_endpoint="responses",
                    input_tokens=11,
                    output_tokens=7,
                    outcome="success",
                    latency_ms=42,
                )

        line = output.getvalue().strip()
        self.assertNotIn(": ", line)
        event = json.loads(line)
        self.assertEqual(event["schema_version"], "btp.llm_usage.v1")
        self.assertEqual(event["event_type"], "llm_usage")
        self.assertEqual(event["app_name"], "email-price-classifier-api")
        self.assertEqual(event["space_name"], "dev")
        self.assertEqual(event["org_name"], "demo-org")
        self.assertEqual(event["route"], "/api/emails/manual")
        self.assertEqual(event["method"], "POST")
        self.assertEqual(event["provider"], "sap-ai-core")
        self.assertEqual(event["model"], "gpt-5.4")
        self.assertEqual(event["llm_endpoint"], "responses")
        self.assertEqual(event["input_tokens"], 11)
        self.assertEqual(event["output_tokens"], 7)
        self.assertEqual(event["total_tokens"], 18)
        self.assertEqual(event["outcome"], "success")
        self.assertEqual(event["latency_ms"], 42)
        self.assertEqual(event["correlation_id"], "corr-123")
        self.assertEqual(event["actor_type"], "human")
        self.assertEqual(len(event["user_hash"]), 24)
        self.assertNotIn("supplier.user@example.com", line)

    def test_build_context_uses_validated_user_and_request_metadata(self) -> None:
        """Verify the validated request.state.user is the only identity source."""
        request = SimpleNamespace(
            method="POST",
            url=SimpleNamespace(path="/api/emails/fetch-new"),
            headers={
                "x-correlation-id": "corr-from-browser",
                "user-agent": "Mozilla Test",
            },
            client=SimpleNamespace(host="127.0.0.1"),
            state=SimpleNamespace(user=SimpleNamespace(user_id="buyer@example.com")),
        )

        context = build_llm_usage_context_from_request(request)

        self.assertEqual(context.route, "/api/emails/fetch-new")
        self.assertEqual(context.method, "POST")
        self.assertEqual(context.user_id, "buyer@example.com")
        self.assertEqual(context.client_host, "Mozilla Test")
        self.assertEqual(context.correlation_id, "corr-from-browser")

    def test_build_context_ignores_forgeable_identity_headers_and_unverified_jwt(self) -> None:
        """Verify client headers and unverified JWT claims cannot set the identity."""
        payload = base64.urlsafe_b64encode(json.dumps({"email": "jwt-user@example.com"}).encode("utf-8"))
        token = f"header.{payload.decode('ascii').rstrip('=')}.signature"
        request = SimpleNamespace(
            method="POST",
            url=SimpleNamespace(path="/api/emails/manual"),
            headers={
                "authorization": f"Bearer {token}",
                "x-user-id": "someone-else@example.com",
                "x-client-user-id": "someone-else@example.com",
            },
            client=SimpleNamespace(host="10.0.0.5"),
            state=SimpleNamespace(),
        )

        context = build_llm_usage_context_from_request(request)

        self.assertIsNone(context.user_id)
        self.assertEqual(context.client_host, "10.0.0.5")
        self.assertTrue(context.correlation_id)

    def test_actor_type_defaults_to_unknown_without_user(self) -> None:
        """Verify events remain dashboard-friendly for unauthenticated calls."""
        self.assertEqual(actor_type_for_user(None), "unknown")
        self.assertEqual(actor_type_for_user("u1"), "human")
        self.assertEqual(actor_type_for_user(None, explicit="batch"), "batch")


if __name__ == "__main__":
    unittest.main()
