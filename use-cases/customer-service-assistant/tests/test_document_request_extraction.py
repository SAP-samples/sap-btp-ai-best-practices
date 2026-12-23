from __future__ import annotations

import unittest

from api.app.document_requests.extraction_service import (
    build_extraction_prompt,
    EXTRACTION_SYSTEM_PROMPT,
    normalize_raw_extraction_payload,
    strip_code_fences,
)
from api.app.document_requests.models import GmailEmail


class DocumentRequestExtractionTests(unittest.TestCase):
    """Validate extraction parsing and prompt construction."""

    def test_strip_code_fences_removes_json_fence(self) -> None:
        """JSON fenced model output is accepted."""
        self.assertEqual(strip_code_fences("```json\n{\"a\": 1}\n```"), "{\"a\": 1}")

    def test_normalize_specific_invoice_request(self) -> None:
        """Specific invoice requests preserve identifiers."""
        extraction = normalize_raw_extraction_payload(
            {
                "is_document_request": True,
                "reason": "Customer asks for invoice 8800147.",
                "confidence": 0.94,
                "client_country": "GB",
                "send_all": False,
                "requested_documents": [
                    {
                        "document_type": "invoice",
                        "identifiers": ["8800147"],
                        "confidence": 0.9,
                    }
                ],
            }
        )

        self.assertTrue(extraction.is_document_request)
        self.assertEqual(extraction.client_country, "GB")
        self.assertEqual(extraction.requested_documents[0].identifiers, ["8800147"])

    def test_normalize_unclear_request_sets_send_all(self) -> None:
        """Broad document requests can be represented as send_all."""
        extraction = normalize_raw_extraction_payload(
            {
                "is_document_request": True,
                "reason": "Customer asks for the shipment documents.",
                "confidence": 0.8,
                "client_country": "RU",
                "requested_documents": None,
                "send_all": True,
            }
        )

        self.assertTrue(extraction.send_all)
        self.assertEqual(extraction.requested_documents, [])

    def test_build_prompt_contains_sender_subject_and_body(self) -> None:
        """Prompt includes the fields needed by the extractor."""
        email = GmailEmail(
            gmail_message_id="m1",
            sender_email="customer@example.com",
            subject="GB invoice request",
            body="Please send invoice 8800147.",
        )

        prompt = build_extraction_prompt(email)

        self.assertIn("customer@example.com", prompt)
        self.assertIn("GB invoice request", prompt)
        self.assertIn("Please send invoice 8800147.", prompt)

    def test_system_prompt_distinguishes_typed_broad_requests(self) -> None:
        """The extractor prompt explains that a specific doc type is not a send-all request."""
        self.assertIn("specific document type", EXTRACTION_SYSTEM_PROMPT)
        self.assertIn("send_all false", EXTRACTION_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
