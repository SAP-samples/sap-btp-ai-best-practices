from __future__ import annotations

import unittest

from api.app.document_requests.agent import build_failed_proposal, resolve_document_request
from api.app.document_requests.models import DocumentRequestExtraction, GmailEmail, OrderStatus, RequestedDocument


class FakeRepository:
    """Repository with GB sample documents for agent tests."""

    def __init__(self) -> None:
        """Initialize fake persistence tracking."""
        self.persisted = []

    def list_documents_for_country(self, client_country: str) -> list[dict[str, object]]:
        """Return fake HANA document rows."""
        return [
            {
                "document_id": "doc-gb-invoice-8800147",
                "client_country": "GB",
                "document_type": "invoice",
                "file_name": "Invoice_8800147_RI_77001234_2026_04_03_12_07_44.PDF",
                "mime_type": "application/pdf",
                "file_size_bytes": 10,
                "raw_text": "Invoice number 8800147",
                "file_content": b"invoice",
            },
            {
                "document_id": "doc-gb-broker",
                "client_country": "GB",
                "document_type": "broker_file",
                "file_name": "BROKER FILE GBP.xlsx",
                "mime_type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "file_size_bytes": 10,
                "raw_text": "Broker file for GB",
                "file_content": b"broker",
            },
        ]

    def get_order_status(self, sales_order_id: str) -> OrderStatus | None:
        """Return fake HANA-derived order status rows."""
        if sales_order_id == "6090004185":
            return OrderStatus(
                sales_order_id="6090004185",
                client_country="AT",
                picking_status="completed",
                packing_status="completed",
                pgi_status="completed",
                shipped=True,
                shipped_date="2026-01-12",
                back_order=False,
            )
        if sales_order_id == "6090005272":
            return OrderStatus(
                sales_order_id="6090005272",
                client_country="UA",
                picking_status="completed",
                packing_status="not_started",
                pgi_status="not_started",
                shipped=False,
                back_order=True,
            )
        return None

    def get_order_context(
        self,
        sales_order_id: str,
        line_item_number: str | None = None,
        product_id: str | None = None,
        batch_number: str | None = None,
    ) -> dict[str, object]:
        """Return fake HANA order rows filtered by line or product."""
        rows = {
            "6090004185": [
                {"line_number": "0010", "product_id": "A100247-DE", "batch_number": "B72814", "status_gi": "9"},
                {"line_number": "0020", "product_id": "A100248-DE", "batch_number": "B72815", "status_gi": "9"},
            ],
            "6090005272": [
                {"line_number": "0020", "product_id": "P510208", "batch_number": "L674109", "status_gi": "1"},
                {"line_number": "0030", "product_id": "P510258", "batch_number": "L674161", "status_gi": "1"},
            ],
        }.get(sales_order_id, [])
        if line_item_number:
            rows = [row for row in rows if row["line_number"] == line_item_number]
        if product_id:
            rows = [row for row in rows if row["product_id"] == product_id]
        if batch_number:
            rows = [row for row in rows if row["batch_number"] == batch_number]
        return {"status_lines": rows, "item_details": []}

    def list_documents_for_sales_order(
        self, sales_order_id: str, document_types: list[str] | None = None
    ) -> list[dict[str, object]]:
        """Return fake AT documents by sales order."""
        rows = [
            {
                "document_id": "doc-at-billing",
                "client_country": "AT",
                "sales_order_id": "6090004185",
                "document_type": "billing_document",
                "file_name": "Billing Document - 9087400156.pdf",
                "mime_type": "application/pdf",
                "file_size_bytes": 10,
                "raw_text": "Billing document",
                "file_content": b"billing",
            },
            {
                "document_id": "doc-at-packing",
                "client_country": "AT",
                "sales_order_id": "6090004185",
                "document_type": "packing_list",
                "file_name": "PackingList_ODO0090000785_HU00987500364128609231.pdf",
                "mime_type": "application/pdf",
                "file_size_bytes": 10,
                "raw_text": "Packing list",
                "file_content": b"packing",
            },
        ]
        if sales_order_id != "6090004185":
            return []
        if document_types:
            return [row for row in rows if row["document_type"] in document_types]
        return rows


class FakeComposer:
    """Composer that exposes retrieved HANA context in the draft body."""

    def compose(self, email: GmailEmail, extraction: DocumentRequestExtraction, context: dict[str, object]) -> str:
        """Return a deterministic body for agent tests."""
        lines = context.get("status_lines") or []
        if lines:
            first = lines[0]
            return (
                f"Line {first.get('line_number')} product {first.get('product_id')} "
                f"batch {first.get('batch_number')} GI {first.get('status_gi')}"
            )
        return "No line context"


class DocumentRequestAgentTests(unittest.TestCase):
    """Validate draft proposal construction from extracted fields."""

    def test_specific_identifier_builds_ready_proposal(self) -> None:
        """A matched invoice request becomes ready for review."""
        email = GmailEmail(
            gmail_message_id="m1",
            sender_email="customer@example.com",
            subject="Invoice request",
            body="Please send invoice 8800147.",
        )
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Customer asks for invoice.",
            confidence=0.93,
            client_country="GB",
            send_all=False,
            requested_documents=[RequestedDocument(document_type="invoice", identifiers=["8800147"])],
        )

        proposal = resolve_document_request(email, extraction, "ext-1", FakeRepository(), allow_country_fallback=True)

        self.assertEqual(proposal.status, "ready_for_review")
        self.assertEqual(proposal.to_email, "customer@example.com")
        self.assertEqual([item.document_id for item in proposal.selected_documents], ["doc-gb-invoice-8800147"])

    def test_unclear_request_attaches_all_country_documents(self) -> None:
        """A broad request attaches all available documents for that country."""
        email = GmailEmail(
            gmail_message_id="m2",
            sender_email="customer@example.com",
            subject="Documents",
            body="Please send all docs for the GB shipment.",
        )
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Customer asks for all shipment documents.",
            confidence=0.88,
            client_country="GB",
            send_all=True,
            requested_documents=[],
        )

        proposal = resolve_document_request(email, extraction, "ext-2", FakeRepository(), allow_country_fallback=True)

        self.assertEqual(proposal.status, "ready_for_review")
        self.assertEqual(len(proposal.selected_documents), 2)

    def test_unmatched_identifier_needs_human_review(self) -> None:
        """Specific identifiers that cannot be found block ready status."""
        email = GmailEmail(
            gmail_message_id="m3",
            sender_email="customer@example.com",
            subject="Invoice request",
            body="Please send invoice 9999999.",
        )
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Customer asks for invoice.",
            confidence=0.93,
            client_country="GB",
            send_all=False,
            requested_documents=[RequestedDocument(document_type="invoice", identifiers=["9999999"])],
        )

        proposal = resolve_document_request(email, extraction, "ext-3", FakeRepository(), allow_country_fallback=True)

        self.assertEqual(proposal.status, "needs_human_review")
        self.assertIn("No invoice document matched identifier 9999999 for GB", proposal.validation_errors)

    def test_build_failed_proposal_preserves_email_context(self) -> None:
        """Agent exceptions are represented as failed review rows."""
        email = GmailEmail(
            gmail_message_id="m4",
            sender_email="customer@example.com",
            subject="Documents",
            body="Please send shipment documents.",
        )
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Customer asks for shipment documents.",
            confidence=0.7,
            client_country="ES",
            send_all=True,
        )

        proposal = build_failed_proposal(email, extraction, "ext-4", ValueError("database unavailable"))

        self.assertEqual(proposal.status, "failed")
        self.assertEqual(proposal.gmail_message_id, "m4")
        self.assertIn("Agent failed: database unavailable", proposal.validation_errors)

    def test_sales_order_full_request_uses_hana_status_and_documents(self) -> None:
        """A completed HANA sales order returns status and available documents."""
        email = GmailEmail(
            gmail_message_id="m5",
            sender_email="customer@example.com",
            subject="Order 6090004185",
            body="Please send status and documents.",
        )
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Customer asks for order status and documents.",
            confidence=0.93,
            sales_order_id="6090004185",
            requested_documents=[],
            send_all=True,
        )

        proposal = resolve_document_request(email, extraction, "ext-5", FakeRepository(), composer=FakeComposer())

        self.assertEqual(proposal.status, "ready_for_review")
        self.assertEqual(proposal.client_country, "AT")
        self.assertEqual([item.document_id for item in proposal.selected_documents], ["doc-at-billing", "doc-at-packing"])

    def test_sales_order_line_request_filters_hana_context_and_packing_list(self) -> None:
        """A line-level completed order request uses normalized HANA line context."""
        email = GmailEmail(
            gmail_message_id="m6",
            sender_email="customer@example.com",
            subject="Order 6090004185 line 20",
            body="What is line 20?",
        )
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Customer asks for line status.",
            confidence=0.93,
            sales_order_id="6090004185",
            line_item_number="20",
            requested_documents=[],
            send_all=False,
        )

        proposal = resolve_document_request(email, extraction, "ext-6", FakeRepository(), composer=FakeComposer())

        self.assertEqual([item.document_id for item in proposal.selected_documents], ["doc-at-packing"])
        self.assertIn("Line 0020 product A100248-DE", proposal.body)

    def test_sales_order_product_request_uses_hana_context_without_mock_status(self) -> None:
        """A product-level pending GI request returns HANA context and no documents."""
        email = GmailEmail(
            gmail_message_id="m7",
            sender_email="customer@example.com",
            subject="Order 6090005272 product P510258",
            body="What is the status of product P510258?",
        )
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Customer asks for product status.",
            confidence=0.93,
            sales_order_id="6090005272",
            product_id="P510258",
            requested_documents=[],
            send_all=True,
        )

        proposal = resolve_document_request(email, extraction, "ext-7", FakeRepository(), composer=FakeComposer())

        self.assertEqual(proposal.status, "ready_for_review")
        self.assertEqual(proposal.client_country, "UA")
        self.assertEqual(proposal.selected_documents, [])
        self.assertIn("Line 0030 product P510258 batch L674161", proposal.body)

class CountryFallbackDefaultTests(unittest.TestCase):
    """Without a sales order, documents are not selected by country unless enabled."""

    def test_country_only_request_needs_human_review_by_default(self) -> None:
        """F22-04895: a country alone never attaches documents by default."""
        email = GmailEmail(
            gmail_message_id="m9",
            sender_email="customer@example.com",
            subject="Documents",
            body="Please send all documents.",
        )
        extraction = DocumentRequestExtraction(
            is_document_request=True,
            reason="Customer asks for documents.",
            confidence=0.9,
            client_country="GB",
            send_all=True,
            requested_documents=[],
        )

        proposal = resolve_document_request(email, extraction, "ext-9", FakeRepository())

        self.assertEqual(proposal.selected_documents, [])
        self.assertEqual(proposal.status, "needs_human_review")
        self.assertIn("A sales order number is required to select documents", proposal.validation_errors)


if __name__ == "__main__":
    unittest.main()
