from __future__ import annotations

import base64
import json
import os
import unittest
from unittest.mock import patch

from api.app.price_changes.models import RawExtraction, RawExtractionItem, RequestedPrice
from api.app.price_changes.settings import PriceChangeSettings, decode_json_b64


class PriceChangeSettingsTests(unittest.TestCase):
    def test_decode_json_b64_returns_json_object(self) -> None:
        payload = {"installed": {"client_id": "abc"}}
        encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")

        self.assertEqual(decode_json_b64(encoded), payload)

    def test_settings_defaults_fetch_max_days_to_seven(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.fetch_max_days, 7)
        self.assertEqual(settings.extractor_model, "gpt-4o-mini")
        self.assertEqual(settings.agent_model, "gpt-5.4")
        self.assertEqual(settings.attachment_extractor_model, "gpt-5.4")
        self.assertEqual(settings.agent_reasoning_effort, "low")

    def test_settings_reads_fetch_max_days_from_env(self) -> None:
        with patch.dict(os.environ, {"FETCH_MAX_DAYS": "3"}, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.fetch_max_days, 3)

    def test_completion_batch_size_defaults_to_positive_value(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.completion_batch_size, 25)

    def test_completion_batch_size_reads_positive_env_value(self) -> None:
        with patch.dict(os.environ, {"PRICE_CHANGE_COMPLETION_BATCH_SIZE": "7"}, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.completion_batch_size, 7)

    def test_completion_batch_size_rejects_non_positive_env_value(self) -> None:
        with patch.dict(os.environ, {"PRICE_CHANGE_COMPLETION_BATCH_SIZE": "0"}, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.completion_batch_size, 25)

    def test_settings_reads_agent_reasoning_effort_from_env(self) -> None:
        with patch.dict(os.environ, {"PRICE_CHANGE_AGENT_REASONING_EFFORT": "medium"}, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.agent_reasoning_effort, "medium")

    def test_settings_reads_attachment_extractor_model_from_env(self) -> None:
        with patch.dict(os.environ, {"PRICE_CHANGE_ATTACHMENT_EXTRACTOR_MODEL": "gpt-5.4-custom"}, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.attachment_extractor_model, "gpt-5.4-custom")

    def test_agent_model_does_not_override_attachment_extractor_default(self) -> None:
        with patch.dict(os.environ, {"PRICE_CHANGE_AGENT_MODEL": "gemini-2.5-pro"}, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.agent_model, "gemini-2.5-pro")
        self.assertEqual(settings.attachment_extractor_model, "gpt-5.4")

    def test_settings_default_to_gmail_destination_auth(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.gmail_destination_name, "GMAIL_API_READONLY")
        self.assertEqual(settings.gmail_destination_level, "subaccount")
        self.assertEqual(settings.gmail_refresh_token_property, "GMAIL_REFRESH_TOKEN")
        self.assertEqual(settings.destination_service_name, "email-price-classifier-destination")

    def test_settings_read_gmail_destination_auth_from_env(self) -> None:
        env = {
            "GMAIL_DESTINATION_NAME": "CUSTOM_GMAIL",
            "GMAIL_DESTINATION_LEVEL": "instance",
            "GMAIL_REFRESH_TOKEN_PROPERTY": "CUSTOM_REFRESH_TOKEN",
            "DESTINATION_SERVICE_NAME": "custom-destination-service",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.gmail_destination_name, "CUSTOM_GMAIL")
        self.assertEqual(settings.gmail_destination_level, "instance")
        self.assertEqual(settings.gmail_refresh_token_property, "CUSTOM_REFRESH_TOKEN")
        self.assertEqual(settings.destination_service_name, "custom-destination-service")

    def test_settings_read_only_non_secret_s4_settings_from_env(self) -> None:
        """Verify S/4 settings come from env while credentials do not."""
        env = {
            "S4_DESTINATION_NAME": "S4_SIA_550_HTTP",
            "DESTINATION_CLIENT_SECRET": "must-not-be-read",
            "CONNECTIVITY_CLIENT_SECRET": "must-not-be-read",
            "HANA_PASSWORD": "must-not-be-read",
            "S4_CONNECTIVITY_MODE": "direct",
            "BTP_DEST_DEBUG": "true",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = PriceChangeSettings.from_env()

        self.assertEqual(settings.s4_destination_name, "S4_SIA_550_HTTP")
        self.assertEqual(settings.s4_connectivity_mode, "direct")
        self.assertTrue(settings.btp_dest_debug)
        self.assertNotIn("must-not-be-read", repr(settings))

    def test_raw_extraction_allows_nullable_optional_fields(self) -> None:
        extraction = RawExtraction(
            is_price_request=True,
            reason="Supplier asks for a price change.",
            confidence=0.8,
            supplier_email=None,
            supplier_name=None,
            items=[
                RawExtractionItem(
                    material_number=None,
                    material_description="cycling gloves",
                    requested_price=RequestedPrice(mode="relative_percent", value="20"),
                    currency=None,
                    valid_from_raw=None,
                    valid_to_raw=None,
                    uom=None,
                    supplier_material_number=None,
                    quotation_number=None,
                    notes=None,
                    confidence=0.7,
                )
            ],
        )

        self.assertTrue(extraction.is_price_request)
        self.assertEqual(extraction.items[0].requested_price.mode, "relative_percent")


if __name__ == "__main__":
    unittest.main()
