from __future__ import annotations

import base64
import json
import unittest
from unittest.mock import patch

from api.app.document_requests.models import (
    DocumentAttachment,
    DocumentRequestExtraction,
    DraftEmailProposal,
    RequestedDocument,
)
from api.app.document_requests.settings import DocumentRequestSettings, decode_json_b64


class DocumentRequestSettingsTests(unittest.TestCase):
    """Validate configuration parsing and core domain model defaults."""

    def test_decode_json_b64_returns_dictionary(self) -> None:
        """Base64 JSON settings decode into dictionaries."""
        payload = {"installed": {"client_id": "abc"}}
        encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")

        self.assertEqual(decode_json_b64(encoded), payload)

    def test_from_env_reads_document_request_defaults(self) -> None:
        """Environment variables are mapped to document-request settings."""
        env = {
            "DOCUMENT_REQUEST_EXTRACTOR_MODEL": "gpt-4o-mini",
            "DOCUMENT_REQUEST_AGENT_MODEL": "gpt-4.1",
            "GMAIL_MAILBOX_ID": "me",
            "GMAIL_DESTINATION_NAME": "GMAIL_API_COMPOSE",
            "DOCUMENT_REQUEST_FROM_EMAIL": "documents@example.com",
            "FETCH_MAX_DAYS": "14",
        }

        with patch.dict("os.environ", env, clear=True):
            settings = DocumentRequestSettings.from_env()

        self.assertFalse(hasattr(settings, "hana_password"))
        self.assertEqual(settings.fetch_max_days, 14)
        self.assertEqual(settings.gmail_destination_name, "GMAIL_API_COMPOSE")
        self.assertEqual(settings.destination_service_name, "shipment-document-request-destination")
        self.assertEqual(settings.from_email, "documents@example.com")

    def test_extraction_defaults_to_send_all_when_no_documents_requested(self) -> None:
        """The extraction model can represent unclear requests that should send all documents."""
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Sender asks for shipment paperwork without details.",
            confidence=0.91,
            client_country="GB",
            requested_documents=[],
            send_all=True,
        )

        self.assertTrue(extraction.send_all)
        self.assertEqual(extraction.requested_documents, [])

    def test_models_accept_any_country_code(self) -> None:
        """Country fields preserve arbitrary country codes without a whitelist."""
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Sender asks for German shipment paperwork.",
            confidence=0.91,
            client_country="DE",
            requested_documents=[],
            send_all=True,
        )
        proposal = DraftEmailProposal(
            status="ready_for_review",
            gmail_message_id="m1",
            extraction_id="ext-1",
            sales_order_id="6090004185",
            client_country="PL",
            to_email="customer@example.com",
            subject="Re: Order status",
            body="Draft body.",
            selected_documents=[],
            confidence=0.91,
            explanation="Matched HANA order context.",
            validation_errors=[],
        )

        self.assertEqual(extraction.client_country, "DE")
        self.assertEqual(proposal.client_country, "PL")

    def test_requested_document_accepts_identifier_codes(self) -> None:
        """Requested document entries preserve identifier strings for raw-text search."""
        requested = RequestedDocument(
            document_type="invoice",
            identifiers=["8800147"],
            notes="Sender asks for a specific invoice number.",
            confidence=0.86,
        )

        self.assertEqual(requested.document_type, "invoice")
        self.assertEqual(requested.identifiers, ["8800147"])

    def test_extraction_accepts_product_batch_and_requested_information(self) -> None:
        """Extraction preserves line-level business identifiers for HANA lookups."""
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Sender asks for product status.",
            confidence=0.91,
            sales_order_id="6090005272",
            line_item_number="20",
            product_id="P510258",
            batch_number="L674161",
            requested_information="GI status and back-order status",
        )

        self.assertEqual(extraction.product_id, "P510258")
        self.assertEqual(extraction.batch_number, "L674161")
        self.assertEqual(extraction.requested_information, "GI status and back-order status")

    def test_document_attachment_hides_binary_from_json(self) -> None:
        """Attachment metadata can be serialized for the UI without raw file bytes."""
        attachment = DocumentAttachment(
            document_id="doc-gb-invoice-8800147",
            file_name="Invoice_8800147_RI_77001234_2026_04_03_12_07_44.PDF",
            document_type="invoice",
            mime_type="application/pdf",
            size_bytes=42,
            content=b"%PDF",
        )

        payload = attachment.model_dump_for_ui()

        self.assertEqual(payload["document_id"], "doc-gb-invoice-8800147")
        self.assertNotIn("content", payload)


if __name__ == "__main__":
    unittest.main()
