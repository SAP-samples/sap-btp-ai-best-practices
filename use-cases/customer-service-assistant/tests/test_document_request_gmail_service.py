from __future__ import annotations

import base64
import json
import unittest
from email import message_from_bytes
from email.policy import default
from typing import Any

import requests

from api.app.document_requests.btp_destination import RuntimeDestination
from api.app.document_requests.gmail_service import (
    build_gmail_query,
    build_mime_reply_with_attachments,
    decode_base64url,
    extract_body,
    GmailApiError,
    GmailDestinationApiClient,
    GmailFetchService,
    parse_email_date,
)
from api.app.document_requests.models import DocumentAttachment, GmailEmail


class FakeDestinationClient:
    """Destination client fake that returns one Gmail runtime destination."""

    def resolve_runtime_destination(self) -> RuntimeDestination:
        """Return a fake Gmail runtime destination for unit tests.

        Returns:
            RuntimeDestination pointing at the Gmail API with a placeholder bearer token.
        """
        return RuntimeDestination(
            url="https://gmail.googleapis.com/gmail/v1",
            headers={"Authorization": "Bearer fake-token"},
            expires_at=None,
        )

    def clear_cache(self) -> None:
        """Accept cache clearing for retry code paths."""


class FakeGmailSession:
    """Requests-compatible fake session that returns a configured response."""

    def __init__(self, response: requests.Response) -> None:
        """Initialize the fake session.

        Args:
            response: Response returned for every request.
        """
        self.response = response
        self.requests: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        """Record the request and return the configured response.

        Args:
            method: HTTP method used by the Gmail client.
            url: Fully resolved Gmail API URL.
            **kwargs: Request options such as headers, params, and JSON body.

        Returns:
            The configured fake response.
        """
        self.requests.append({"method": method, "url": url, **kwargs})
        return self.response


def build_json_response(status_code: int, payload: dict[str, Any]) -> requests.Response:
    """Build a minimal JSON response object for Gmail client tests.

    Args:
        status_code: HTTP status code to set on the response.
        payload: JSON body to encode.

    Returns:
        Prepared requests.Response with a JSON body.
    """
    response = requests.Response()
    response.status_code = status_code
    response.headers["Content-Type"] = "application/json"
    response._content = json.dumps(payload).encode("utf-8")
    return response


class GmailServiceTests(unittest.TestCase):
    """Validate Gmail parsing and MIME draft creation."""

    def test_decode_base64url_restores_padding(self) -> None:
        """Gmail base64url bodies decode even when padding is omitted."""
        raw = base64.urlsafe_b64encode("hello".encode("utf-8")).decode("ascii").rstrip("=")

        self.assertEqual(decode_base64url(raw), "hello")

    def test_extract_body_prefers_plain_text(self) -> None:
        """Plain text MIME parts are preferred over HTML."""
        payload = {
            "mimeType": "multipart/alternative",
            "parts": [
                {
                    "mimeType": "text/html",
                    "body": {"data": base64.urlsafe_b64encode(b"<p>HTML</p>").decode("ascii")},
                },
                {
                    "mimeType": "text/plain",
                    "body": {"data": base64.urlsafe_b64encode(b"Plain body").decode("ascii")},
                },
            ],
        }

        self.assertEqual(extract_body(payload), "Plain body")

    def test_build_gmail_query_filters_inbox_after_date(self) -> None:
        """The fetch query includes the after date filter and excludes sent mail."""
        query = build_gmail_query("2026/04/01")

        self.assertIn("after:2026/04/01", query)
        self.assertIn("-in:sent", query)

    def test_build_mime_reply_with_attachments_contains_file_name(self) -> None:
        """Created MIME replies include the selected HANA attachment."""
        source = GmailEmail(
            gmail_message_id="m1",
            thread_id="t1",
            rfc_message_id="<original@example.com>",
            sender_email="customer@example.com",
            subject="Please send invoice 8800147",
            body="Please send the invoice.",
        )
        attachment = DocumentAttachment(
            document_id="doc-1",
            file_name="Invoice_8800147.PDF",
            document_type="invoice",
            mime_type="application/pdf",
            size_bytes=4,
            content=b"%PDF",
        )

        encoded = build_mime_reply_with_attachments(
            source_email=source,
            to_email="customer@example.com",
            from_email="documents@example.com",
            subject="Re: Please send invoice 8800147",
            body="Attached.",
            attachments=[attachment],
        )
        decoded = base64.urlsafe_b64decode(encoded.encode("ascii"))
        message = message_from_bytes(decoded, policy=default)

        self.assertEqual(message["To"], "customer@example.com")
        self.assertEqual(message["In-Reply-To"], "<original@example.com>")
        self.assertIn("Invoice_8800147.PDF", str(message))

    def test_create_draft_reports_insufficient_scope_403(self) -> None:
        """Gmail draft 403 responses explain that OAuth draft scopes are missing."""
        response = build_json_response(
            403,
            {
                "error": {
                    "code": 403,
                    "message": "Request had insufficient authentication scopes.",
                    "status": "PERMISSION_DENIED",
                    "errors": [
                        {
                            "message": "Insufficient Permission",
                            "domain": "global",
                            "reason": "insufficientPermissions",
                        }
                    ],
                }
            },
        )
        client = GmailDestinationApiClient(FakeDestinationClient(), session=FakeGmailSession(response))

        with self.assertRaises(GmailApiError) as context:
            client.create_draft(user_id="me", raw_message="raw-message")

        error_message = str(context.exception)
        self.assertIn("Gmail API request to users/me/drafts failed with HTTP 403", error_message)
        self.assertIn("Google OAuth refresh token does not include Gmail draft permissions", error_message)
        self.assertIn("https://www.googleapis.com/auth/gmail.compose", error_message)

    def test_update_draft_replaces_existing_gmail_draft_message(self) -> None:
        """Gmail draft updates use PUT with the refreshed raw MIME body."""
        response = build_json_response(200, {"id": "draft-1"})
        session = FakeGmailSession(response)
        client = GmailDestinationApiClient(FakeDestinationClient(), session=session)

        result = client.update_draft(user_id="me", draft_id="draft-1", raw_message="raw-message", thread_id="thread-1")

        self.assertEqual(result["id"], "draft-1")
        self.assertEqual(session.requests[0]["method"], "PUT")
        self.assertTrue(session.requests[0]["url"].endswith("/users/me/drafts/draft-1"))
        self.assertEqual(
            session.requests[0]["json"],
            {"id": "draft-1", "message": {"raw": "raw-message", "threadId": "thread-1"}},
        )


class FakeListingClient:
    """Gmail client fake that returns pages of message references."""

    def __init__(self, pages: list[list[str]]) -> None:
        """Store the pages (each a list of message ids) and record calls."""
        self.pages = pages
        self.calls: list[int] = []

    def list_messages(self, user_id: str, label_ids: list[str], query: str, max_results: int, page_token: str | None):
        """Return the next page and a token while pages remain."""
        index = int(page_token or 0)
        self.calls.append(max_results)
        result = {"messages": [{"id": item} for item in self.pages[index]]}
        if index + 1 < len(self.pages):
            result["nextPageToken"] = str(index + 1)
        return result


class GmailFetchBoundsTests(unittest.TestCase):
    """F22-04870 and F22-04877: robust dates and a bounded fetch."""

    def test_malformed_date_header_returns_none(self) -> None:
        """A bad Date header no longer raises and aborts the batch."""
        for raw in ("not a date", "Mon, 99 Foo 2026 25:61:00", "\x00"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_email_date(raw))
        self.assertIsNotNone(parse_email_date("Tue, 22 Dec 2026 10:00:00 +0000"))

    def test_listing_stops_at_max_messages(self) -> None:
        """Paging stops once FETCH_MAX_MESSAGES references were collected."""
        client = FakeListingClient([[f"m{i}" for i in range(3)], [f"n{i}" for i in range(3)], ["x"]])
        service = GmailFetchService(client, mailbox_id="me", max_messages=4)

        refs = service.list_inbox_message_refs("after:2026/12/01")

        self.assertEqual([ref["id"] for ref in refs], ["m0", "m1", "m2", "n0"])
        self.assertEqual(client.calls, [4, 1])

    def test_listing_without_cap_reached_returns_everything(self) -> None:
        """Below the cap every page is read."""
        client = FakeListingClient([["a"], ["b"]])
        refs = GmailFetchService(client, max_messages=10).list_inbox_message_refs("q")
        self.assertEqual([ref["id"] for ref in refs], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
