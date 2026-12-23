from __future__ import annotations

import unittest

from api.app.document_requests.tools import (
    build_reply_body,
    choose_documents_for_request,
    normalize_identifier,
    row_matches_identifier,
)


class FakeDocumentRepository:
    """In-memory repository used to test document matching without HANA."""

    def __init__(self) -> None:
        """Initialize fake shipment documents for three matching scenarios."""
        self.documents = [
            {
                "document_id": "doc-gb-invoice-8800147",
                "client_country": "GB",
                "document_type": "invoice",
                "file_name": "Invoice_8800147_RI_77001234_2026_04_03_12_07_44.PDF",
                "mime_type": "application/pdf",
                "file_size_bytes": 100,
                "raw_text": "Invoice number 8800147 for GB shipment",
                "file_content": b"invoice",
            },
            {
                "document_id": "doc-gb-invoice-8800150",
                "client_country": "GB",
                "document_type": "invoice",
                "file_name": "Invoice_redacted_reference.PDF",
                "mime_type": "application/pdf",
                "file_size_bytes": 120,
                "raw_text": "Commercial invoice number 8800150 for GB shipment",
                "file_content": b"invoice-8800150",
            },
            {
                "document_id": "doc-gb-billing-9087400298",
                "client_country": "GB",
                "document_type": "billing_document",
                "file_name": "Billing Document - 9087400298.pdf",
                "mime_type": "application/pdf",
                "file_size_bytes": 200,
                "raw_text": "Billing document 9087400298",
                "file_content": b"billing",
            },
            {
                "document_id": "doc-es-pl-4400123",
                "client_country": "ES",
                "document_type": "packing_list",
                "file_name": "PL_TU4400123_WHSITE01.pdf",
                "mime_type": "application/pdf",
                "file_size_bytes": 300,
                "raw_text": "Packing list for TU 4400123",
                "file_content": b"packing",
            },
        ]

    def list_documents_for_country(self, client_country: str) -> list[dict[str, object]]:
        """Return all fake documents for one country."""
        return [row for row in self.documents if row["client_country"] == client_country]


class DocumentRequestToolsTests(unittest.TestCase):
    """Validate deterministic document matching rules."""

    def test_normalize_identifier_strips_spaces_and_punctuation(self) -> None:
        """Identifier matching ignores common punctuation noise."""
        self.assertEqual(normalize_identifier("Invoice # 8800147"), "invoice8800147")

    def test_specific_invoice_identifier_selects_matching_document(self) -> None:
        """A specific invoice request returns the one document containing that number."""
        selected, errors = choose_documents_for_request(
            repository=FakeDocumentRepository(),
            client_country="GB",
            requested_documents=[
                {"document_type": "invoice", "identifiers": ["8800147"]},
            ],
            send_all=False,
            allow_country_fallback=True,
        )

        self.assertEqual(errors, [])
        self.assertEqual([item.document_id for item in selected], ["doc-gb-invoice-8800147"])

    def test_specific_invoice_identifier_can_match_raw_text(self) -> None:
        """A specific invoice number can match raw extracted document text."""
        selected, errors = choose_documents_for_request(
            repository=FakeDocumentRepository(),
            client_country="GB",
            requested_documents=[
                {"document_type": "invoice", "identifiers": ["8800150"]},
            ],
            send_all=False,
            allow_country_fallback=True,
        )

        self.assertEqual(errors, [])
        self.assertEqual([item.document_id for item in selected], ["doc-gb-invoice-8800150"])

    def test_broad_invoice_request_with_send_all_selects_only_invoices(self) -> None:
        """A broad typed request returns all documents of that type, not all country documents."""
        selected, errors = choose_documents_for_request(
            repository=FakeDocumentRepository(),
            client_country="GB",
            requested_documents=[
                {"document_type": "invoice", "identifiers": []},
            ],
            send_all=True,
            allow_country_fallback=True,
        )

        self.assertEqual(errors, [])
        self.assertEqual(
            [item.document_id for item in selected],
            ["doc-gb-invoice-8800147", "doc-gb-invoice-8800150"],
        )

    def test_unclear_request_returns_all_country_documents(self) -> None:
        """No specific document details means attach all available country documents."""
        selected, errors = choose_documents_for_request(
            repository=FakeDocumentRepository(),
            client_country="GB",
            requested_documents=[],
            send_all=True,
            allow_country_fallback=True,
        )

        self.assertEqual(errors, [])
        self.assertEqual(
            {item.document_id for item in selected},
            {"doc-gb-invoice-8800147", "doc-gb-invoice-8800150", "doc-gb-billing-9087400298"},
        )

    def test_unknown_identifier_returns_validation_error(self) -> None:
        """A specific identifier that cannot be found blocks automatic approval."""
        selected, errors = choose_documents_for_request(
            repository=FakeDocumentRepository(),
            client_country="GB",
            requested_documents=[
                {"document_type": "invoice", "identifiers": ["9999999"]},
            ],
            send_all=False,
            allow_country_fallback=True,
        )

        self.assertEqual(selected, [])
        self.assertIn("No invoice document matched identifier 9999999 for GB", errors)

    def test_reply_body_lists_selected_attachments(self) -> None:
        """Draft body summarizes selected attachment names."""
        selected, _ = choose_documents_for_request(
            repository=FakeDocumentRepository(),
            client_country="ES",
            requested_documents=[],
            send_all=True,
            allow_country_fallback=True,
        )

        body = build_reply_body(sales_order_id=None, attachments=selected, client_country="ES")

        self.assertIn("Please find attached the requested documents", body)
        self.assertIn("PL_TU4400123_WHSITE01.pdf", body)
        self.assertIn("Customer Service Assistant", body)
        self.assertNotIn("Document Automation", body)

    def test_country_fallback_is_off_by_default(self) -> None:
        """F22-04895: no sales order and no opt-in means no documents."""
        selected, errors = choose_documents_for_request(
            repository=FakeDocumentRepository(),
            client_country="GB",
            requested_documents=[],
            send_all=True,
        )

        self.assertEqual(selected, [])
        self.assertEqual(errors, ["A sales order number is required to select documents"])

    def test_identifier_without_letters_or_digits_matches_nothing(self) -> None:
        """F22-04892: an identifier that normalizes to "" never matches every document."""
        self.assertFalse(row_matches_identifier({"file_name": "invoice-1.pdf", "raw_text": "abc"}, " - / "))
        selected, errors = choose_documents_for_request(
            repository=FakeDocumentRepository(),
            client_country="GB",
            requested_documents=[{"document_type": "invoice", "identifiers": ["--"]}],
            send_all=False,
            allow_country_fallback=True,
        )
        # "--" is dropped, so the request behaves like "all invoices", not "every document".
        self.assertTrue(all(item.document_type == "invoice" for item in selected))
        self.assertEqual(errors, [])

    def test_missing_order_status_releases_no_documents(self) -> None:
        """F22-04881: without a status row the PGI check fails closed."""
        selected, errors = choose_documents_for_request(
            repository=FakeDocumentRepository(),
            client_country=None,
            requested_documents=[],
            send_all=True,
            sales_order_id="SO-1",
            order_status=None,
        )

        self.assertEqual(selected, [])
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
