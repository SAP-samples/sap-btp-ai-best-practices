from __future__ import annotations

import base64
import unittest
from datetime import datetime, timedelta, timezone

from api.app.price_changes.gmail_service import (
    GmailDestinationApiClient,
    build_gmail_query_start,
    decode_base64url,
    email_from_message,
    extract_body,
    GmailFetchService,
)
from api.app.price_changes.btp_destination import RuntimeDestination


def b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


class FakeResponse:
    """Minimal fake HTTP response used by Gmail destination client tests."""

    def __init__(self, status_code: int, payload: dict[str, object]) -> None:
        """Store response status and JSON payload."""
        self.status_code = status_code
        self.payload = payload
        self.text = str(payload)

    def json(self) -> dict[str, object]:
        """Return the configured JSON payload."""
        return self.payload


class FakeSession:
    """Records Gmail HTTP requests and returns queued responses."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        """Initialize the fake session with ordered responses."""
        self.responses = responses
        self.requests: list[dict[str, object]] = []

    def request(self, method: str, url: str, **kwargs: object) -> FakeResponse:
        """Record an outbound Gmail request and return the next response."""
        self.requests.append({"method": method, "url": url, **kwargs})
        return self.responses.pop(0)


class FakeDestinationClient:
    """Provides runtime destination data to the Gmail client tests."""

    def __init__(self) -> None:
        """Initialize counters used by assertions."""
        self.resolve_count = 0
        self.clear_count = 0

    def resolve_runtime_destination(self) -> RuntimeDestination:
        """Return a Gmail runtime destination with a bearer token header."""
        self.resolve_count += 1
        return RuntimeDestination(
            url="https://gmail.googleapis.com/gmail/v1",
            headers={"Authorization": f"Bearer token-{self.resolve_count}"},
            expires_at=None,
        )

    def clear_cache(self) -> None:
        """Track cache clear calls triggered after authorization failures."""
        self.clear_count += 1


class GmailLiveServiceTests(unittest.TestCase):
    def test_query_start_uses_max_of_last_successful_and_fetch_max_days(self) -> None:
        now = datetime(2026, 4, 27, 12, 0, tzinfo=timezone.utc)
        last_successful = datetime(2026, 4, 26, 12, 0, tzinfo=timezone.utc)

        result = build_gmail_query_start(now=now, last_successful_fetch_at=last_successful, fetch_max_days=7)

        self.assertEqual(result, last_successful)

    def test_query_start_limits_old_state_to_fetch_max_days(self) -> None:
        now = datetime(2026, 4, 27, 12, 0, tzinfo=timezone.utc)
        old_successful = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

        result = build_gmail_query_start(now=now, last_successful_fetch_at=old_successful, fetch_max_days=7)

        self.assertEqual(result, now - timedelta(days=7))

    def test_decode_base64url_handles_missing_padding(self) -> None:
        self.assertEqual(decode_base64url(b64("hello")), "hello")

    def test_extract_body_prefers_plain_text(self) -> None:
        payload = {
            "parts": [
                {"mimeType": "text/html", "body": {"data": b64("<p>html</p>")}},
                {"mimeType": "text/plain", "body": {"data": b64("plain")}},
            ]
        }

        self.assertEqual(extract_body(payload), "plain")

    def test_email_from_message_extracts_sender_subject_date_and_body(self) -> None:
        message = {
            "id": "m1",
            "threadId": "t1",
            "payload": {
                "headers": [
                    {"name": "From", "value": "Lucas Dupont <dupont.lucas@tech-solutions.fr>"},
                    {"name": "Subject", "value": "Price update"},
                    {"name": "Date", "value": "Mon, 27 Apr 2026 10:00:00 +0200"},
                ],
                "parts": [{"mimeType": "text/plain", "body": {"data": b64("Body text")}}],
            },
        }

        email = email_from_message(message)

        self.assertEqual(email.gmail_message_id, "m1")
        self.assertEqual(email.thread_id, "t1")
        self.assertEqual(email.sender_name, "Lucas Dupont")
        self.assertEqual(email.sender_email, "dupont.lucas@tech-solutions.fr")
        self.assertEqual(email.subject, "Price update")
        self.assertEqual(email.body, "Body text")
        self.assertEqual(email.email_date.isoformat(), "2026-04-27T10:00:00+02:00")

    def test_destination_gmail_client_passes_authorization_header(self) -> None:
        session = FakeSession([FakeResponse(200, {"messages": []})])
        client = GmailDestinationApiClient(FakeDestinationClient(), session=session)

        client.list_messages(
            user_id="me",
            label_ids=["INBOX"],
            query="after:2026/05/05",
            max_results=500,
            page_token=None,
        )

        self.assertEqual(session.requests[0]["headers"]["Authorization"], "Bearer token-1")
        self.assertEqual(session.requests[0]["url"], "https://gmail.googleapis.com/gmail/v1/users/me/messages")

    def test_fetch_service_keeps_inbox_pagination_shape(self) -> None:
        session = FakeSession(
            [
                FakeResponse(200, {"messages": [{"id": "m1"}], "nextPageToken": "next-page"}),
                FakeResponse(200, {"messages": [{"id": "m2"}]}),
            ]
        )
        client = GmailDestinationApiClient(FakeDestinationClient(), session=session)
        service = GmailFetchService(client, mailbox_id="me")

        refs = service.list_inbox_message_refs("after:2026/05/05")

        self.assertEqual(refs, [{"id": "m1"}, {"id": "m2"}])
        self.assertEqual(session.requests[1]["params"]["pageToken"], "next-page")

    def test_fetch_service_gets_full_messages_with_existing_shape(self) -> None:
        session = FakeSession([FakeResponse(200, {"id": "m1", "payload": {}})])
        client = GmailDestinationApiClient(FakeDestinationClient(), session=session)
        service = GmailFetchService(client, mailbox_id="me")

        messages = service.get_full_messages([{"id": "m1"}])

        self.assertEqual(messages, [{"id": "m1", "payload": {}}])
        self.assertEqual(session.requests[0]["params"]["format"], "full")

    def test_fetch_service_downloads_supported_attachments_and_skips_unsupported(self) -> None:
        session = FakeSession([FakeResponse(200, {"data": b64("sku,new_price\nA1,12.50\n")})])
        client = GmailDestinationApiClient(FakeDestinationClient(), session=session)
        service = GmailFetchService(client, mailbox_id="me")
        message = {
            "id": "m1",
            "payload": {
                "parts": [
                    {
                        "filename": "../price update.csv",
                        "mimeType": "text/csv",
                        "body": {"attachmentId": "attachment-1", "size": 23},
                    },
                    {
                        "filename": "notes.txt",
                        "mimeType": "text/plain",
                        "body": {"data": b64("ignore me"), "size": 9},
                    },
                ]
            },
        }

        result = service.download_supported_attachments(message)

        self.assertEqual(result.skipped, 1)
        self.assertEqual(result.failed, 0)
        self.assertEqual(len(result.attachments), 1)
        attachment = result.attachments[0]
        self.assertEqual(attachment.filename, "price update.csv")
        self.assertEqual(attachment.source, "gmail")
        self.assertEqual(attachment.provider_attachment_id, "attachment-1")
        self.assertEqual(attachment.gmail_message_id, "m1")
        self.assertIn("A1,12.50", attachment.text_preview or "")
        self.assertIn("/users/me/messages/m1/attachments/attachment-1", session.requests[0]["url"])

    def test_destination_gmail_client_retries_once_after_unauthorized(self) -> None:
        session = FakeSession(
            [
                FakeResponse(401, {"error": {"message": "Unauthorized"}}),
                FakeResponse(200, {"messages": []}),
            ]
        )
        destination_client = FakeDestinationClient()
        client = GmailDestinationApiClient(destination_client, session=session)

        result = client.list_messages(
            user_id="me",
            label_ids=["INBOX"],
            query="after:2026/05/05",
            max_results=500,
            page_token=None,
        )

        self.assertEqual(result, {"messages": []})
        self.assertEqual(destination_client.clear_count, 1)
        self.assertEqual(session.requests[1]["headers"]["Authorization"], "Bearer token-2")


if __name__ == "__main__":
    unittest.main()
