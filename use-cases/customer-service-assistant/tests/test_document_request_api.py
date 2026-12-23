from __future__ import annotations

import base64
import json
import unittest
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.app.document_requests.models import DocumentRequestExtraction, GmailEmail
from api.app.routers import document_requests


class FakeConnection:
    """Connection placeholder used because repository is dependency-overridden."""


class FakeRepository:
    """Repository fake for API endpoint tests."""

    def __init__(self) -> None:
        """Initialize a fake ready draft row."""
        self.draft = {
            "draft_id": "draft-1",
            "gmail_draft_id": "gmail-draft-1",
            "gmail_message_id": "m1",
            "client_country": "GB",
            "to_email": "customer@example.com",
            "subject": "Re: Documents",
            "body": "Attached.",
            "status": "ready_for_review",
            "selected_documents_json": "[]",
            "validation_errors_json": "[]",
            "sender_email": "customer@example.com",
            "original_subject": "Documents",
            "original_body": "Please send docs.",
            "email_date": "2026-04-03 11:10:57",
            "confidence": "0.90",
            "explanation": "Selected docs.",
        }
        self.email_inserted = False
        self.deleted_ids = []
        self.saved_bodies: list[tuple[str, str]] = []
        self.list_active_calls: list[tuple[int, int]] = []
        self.list_history_calls: list[tuple[int, int]] = []
        self.clear_history_called = False
        self.run_active = False
        self.run_state: dict[str, dict[str, object]] = {}
        self.progress_updates: list[dict[str, object]] = []

    def list_active_drafts(self, page: int = 1, page_size: int = 50) -> list[dict[str, object]]:
        """Return one active draft row and record pagination input."""
        self.list_active_calls.append((page, page_size))
        return [self.draft]

    def list_history(self, page: int = 1, page_size: int = 50) -> list[dict[str, object]]:
        """Return one history row and record pagination input."""
        self.list_history_calls.append((page, page_size))
        return [{**self.draft, "status": "rejected"}]

    def count_active_drafts(self) -> int:
        """Return the fake total active draft count."""
        return 75

    def count_history(self) -> int:
        """Return the fake total history count."""
        return 125

    def summarize_active_drafts(self) -> dict[str, int]:
        """Return active draft status counts."""
        return {"total": 75, "ready_for_review": 70, "needs_human_review": 4, "failed": 1}

    def summarize_history(self) -> dict[str, int]:
        """Return history status counts."""
        return {"total": 125, "approved": 80, "rejected": 45}

    def clear_history(self) -> dict[str, int]:
        """Record history clearing and return deletion counts."""
        self.clear_history_called = True
        return {"drafts": 3, "extractions": 2, "emails": 2}

    def get_draft(self, draft_id: str) -> dict[str, object]:
        """Return the fake draft."""
        return self.draft

    def mark_draft_sent(self, draft_id: str, sent_message_id: str | None, actor_id: str) -> dict[str, object]:
        """Mark the fake draft approved."""
        self.draft["status"] = "approved"
        self.draft["decided_by"] = actor_id
        self.draft["sent_message_id"] = sent_message_id
        return self.draft

    def update_draft_body(self, draft_id: str, body: str) -> dict[str, object]:
        """Save an edited draft body in the fake row."""
        self.saved_bodies.append((draft_id, body))
        self.draft["body"] = body
        return self.draft

    def get_selected_draft_attachments(self, draft: dict[str, object]) -> list[object]:
        """Return no selected binary attachments for endpoint tests."""
        return []

    def mark_draft_rejected(self, draft_id: str, actor_id: str) -> dict[str, object]:
        """Mark the fake draft rejected."""
        self.draft["status"] = "rejected"
        self.draft["decided_by"] = actor_id
        return self.draft

    def try_start_fetch_run(self, run_key: str, started_at: datetime, stale_before: datetime) -> bool:
        """Start a run unless the fake says one is already active."""
        if self.run_active:
            return False
        self.run_state[run_key] = {"last_status": "running", "last_started_at": started_at}
        return True

    def update_fetch_progress(self, run_key: str, summary_json: dict[str, object]) -> None:
        """Record intermediate progress snapshots."""
        self.progress_updates.append(dict(summary_json))

    def get_fetch_state(self, run_key: str) -> dict[str, object] | None:
        """Return the stored fake run state."""
        return self.run_state.get(run_key)

    def lock_active_draft(self, draft_id: str) -> bool:
        """Return True while the fake draft is still undecided."""
        return self.draft["status"] in {"ready_for_review", "needs_human_review", "failed"}

    def get_last_successful_fetch_at(self, mailbox_id: str) -> datetime | None:
        """Return no previous fetch timestamp."""
        return None

    def record_fetch_finished(
        self,
        mailbox_id: str,
        started_at: datetime,
        finished_at: datetime,
        status: str,
        summary_json: dict[str, object],
        error_message: str | None = None,
    ) -> None:
        """Store the final fake run state."""
        self.run_state[mailbox_id] = {
            "last_status": status,
            "last_started_at": started_at,
            "last_finished_at": finished_at,
            "summary_json": json.dumps(summary_json),
            "error_message": error_message,
        }

    def email_exists(self, gmail_message_id: str) -> bool:
        """Return False so the fetch endpoint processes the fake email."""
        return False

    def insert_gmail_email(self, email: object) -> None:
        """Record that the email was stored."""
        self.email_inserted = True

    def insert_extraction(self, **kwargs: object) -> str:
        """Return a fake extraction id."""
        return "ext-1"

    def update_email_status(self, gmail_message_id: str, status: str, error_message: str | None = None) -> None:
        """Accept status updates."""

    def delete_emails_by_ids(self, gmail_message_ids: list[str]) -> None:
        """Record deleted email IDs for scenario reseeding."""
        self.deleted_ids.extend(gmail_message_ids)


class FakeGmailClient:
    """Fake Gmail client for send/reject endpoint tests."""

    def __init__(self) -> None:
        """Initialize sent and deleted draft trackers."""
        self.sent = []
        self.deleted = []
        self.updated = []

    def update_draft(self, user_id: str, draft_id: str, raw_message: str, thread_id: str | None = None) -> dict[str, object]:
        """Record updated Gmail drafts and return a Gmail draft response."""
        self.updated.append((user_id, draft_id, raw_message, thread_id))
        return {"id": draft_id, "message": {"id": "gmail-draft-message-1"}}

    def send_draft(self, user_id: str, draft_id: str) -> dict[str, object]:
        """Record the sent draft and return a Gmail message id."""
        self.sent.append((user_id, draft_id))
        return {"id": "sent-message-1"}

    def delete_draft(self, user_id: str, draft_id: str) -> None:
        """Record deleted Gmail drafts."""
        self.deleted.append((user_id, draft_id))


class FakeGmailFetchService:
    """Fake fetch service with one document-request email."""

    def list_inbox_message_refs(self, query: str) -> list[dict[str, str]]:
        """Return one Gmail message reference."""
        return [{"id": "m1"}]

    def get_full_messages(self, message_refs: list[dict[str, str]]) -> list[dict[str, object]]:
        """Return one minimal full Gmail message."""
        return [
            {
                "id": "m1",
                "threadId": "t1",
                "payload": {
                    "headers": [
                        {"name": "From", "value": "Customer <customer@example.com>"},
                        {"name": "Subject", "value": "GB documents"},
                        {"name": "Date", "value": "Fri, 3 Apr 2026 11:10:57 +0000"},
                        {"name": "Message-ID", "value": "<m1@example.com>"},
                    ],
                    "mimeType": "text/plain",
                    "body": {"data": "UGxlYXNlIHNlbmQgR0IgZG9jcw=="},
                },
            }
        ]


class FakeExtractor:
    """Fake extractor returning an unclear GB request."""

    def extract(self, email: object) -> object:
        """Return a successful extraction result object."""

        class Result:
            """Small extraction result with the attributes used by the router."""

            extraction = DocumentRequestExtraction(
                is_document_request=True,
                reason="Customer asks for GB shipment documents.",
                confidence=0.9,
                client_country="GB",
                requested_documents=[],
                send_all=True,
            )
            raw_model_output = "{}"
            validation_errors = []

        return Result()


class FakeAgent:
    """Fake agent that creates one draft id."""

    def resolve_email(self, email: object, extraction: object, extraction_id: str) -> tuple[object, str]:
        """Return a ready proposal-like object and draft id."""

        class Proposal:
            """Small proposal object with the status attribute used by the router."""

            status = "ready_for_review"

        return Proposal(), "draft-1"


class FakeNoGmailAgent:
    """Fake agent that persists a review row without a Gmail draft."""

    def resolve_email(self, email: object, extraction: object, extraction_id: str) -> tuple[object, str]:
        """Return a ready proposal-like object and draft id."""

        class Proposal:
            """Small proposal object with the status attribute used by the router."""

            status = "ready_for_review"

        return Proposal(), "draft-1"


def fake_connection() -> Iterator[FakeConnection]:
    """Yield a fake connection object."""
    yield FakeConnection()


class DocumentRequestApiTests(unittest.TestCase):
    """Validate document-request API endpoints with dependency overrides."""

    def setUp(self) -> None:
        """Build a small FastAPI app for each test."""
        self.repo = FakeRepository()
        self.gmail_client = FakeGmailClient()
        app = FastAPI()
        app.include_router(document_requests.router, prefix="/api/document-requests")
        app.dependency_overrides[document_requests.get_connection] = fake_connection
        app.dependency_overrides[document_requests.get_repository] = lambda: self.repo
        app.dependency_overrides[document_requests.get_repository_scope] = lambda: (lambda: nullcontext(self.repo))
        app.dependency_overrides[document_requests.get_gmail_client] = lambda: self.gmail_client
        app.dependency_overrides[document_requests.get_gmail_fetch_service] = lambda: FakeGmailFetchService()
        app.dependency_overrides[document_requests.get_extraction_service] = lambda: FakeExtractor()
        app.dependency_overrides[document_requests.get_agent_factory] = lambda: (lambda repo: FakeAgent())
        app.dependency_overrides[document_requests.get_mailbox_id] = lambda: "me"
        self.client = TestClient(app)

    def test_list_drafts_returns_items(self) -> None:
        """Active drafts endpoint returns the repository rows."""
        response = self.client.get("/api/document-requests/drafts")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["items"][0]["draft_id"], "draft-1")

    def test_list_drafts_returns_paginated_metadata(self) -> None:
        """Active drafts endpoint forwards pagination and returns total metadata."""
        response = self.client.get("/api/document-requests/drafts?page=2&page_size=50")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(self.repo.list_active_calls[-1], (2, 50))
        self.assertEqual(payload["page"], 2)
        self.assertEqual(payload["page_size"], 50)
        self.assertEqual(payload["total"], 75)
        self.assertEqual(payload["total_pages"], 2)
        self.assertEqual(payload["summary"]["ready_for_review"], 70)

    def test_list_drafts_defaults_to_fifty_rows_per_page(self) -> None:
        """Active drafts endpoint defaults to the fixed 50-row page size."""
        response = self.client.get("/api/document-requests/drafts")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.repo.list_active_calls[-1], (1, 50))
        self.assertEqual(response.json()["page_size"], 50)

    def test_list_history_returns_paginated_metadata(self) -> None:
        """History endpoint forwards pagination and returns history summary counts."""
        response = self.client.get("/api/document-requests/history?page=3&page_size=50")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(self.repo.list_history_calls[-1], (3, 50))
        self.assertEqual(payload["page"], 3)
        self.assertEqual(payload["page_size"], 50)
        self.assertEqual(payload["total"], 125)
        self.assertEqual(payload["total_pages"], 3)
        self.assertEqual(payload["summary"], {"total": 125, "approved": 80, "rejected": 45})

    def test_list_endpoints_reject_invalid_pagination(self) -> None:
        """List endpoints reject zero or oversized pagination values."""
        self.assertEqual(self.client.get("/api/document-requests/drafts?page=0").status_code, 422)
        self.assertEqual(self.client.get("/api/document-requests/history?page_size=51").status_code, 422)

    def test_clear_history_deletes_historical_traces(self) -> None:
        """Clear history endpoint deletes historical drafts and linked traces."""
        response = self.client.delete("/api/document-requests/history")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.repo.clear_history_called)
        self.assertEqual(response.json(), {"drafts": 3, "extractions": 2, "emails": 2})

    def test_fetch_new_starts_background_run_and_reports_progress(self) -> None:
        """Fetch returns 202 at once; the background run result is visible via fetch-status."""
        response = self.client.post("/api/document-requests/emails/fetch-new")

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["status"], "running")
        # TestClient runs background tasks before returning, so the run is finished here.
        run = self.client.get("/api/document-requests/emails/fetch-status?source=gmail").json()
        self.assertEqual(run["status"], "success")
        self.assertEqual(run["summary"]["total"], 1)
        self.assertEqual(run["summary"]["fetched"], 1)
        self.assertEqual(run["summary"]["drafts_created"], 1)
        self.assertEqual(self.repo.progress_updates[-1]["fetched"], 1)

    def test_fetch_new_returns_409_while_a_run_is_active(self) -> None:
        """A second fetch while one is running is refused instead of duplicating work."""
        self.repo.run_active = True

        response = self.client.post("/api/document-requests/emails/fetch-new")

        self.assertEqual(response.status_code, 409)
        self.assertFalse(self.repo.email_inserted)

    def test_fetch_status_is_idle_before_any_run(self) -> None:
        """Status endpoint reports idle for a source that never ran."""
        response = self.client.get("/api/document-requests/emails/fetch-status?source=scenarios")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "idle")

    def test_approve_returns_409_when_draft_already_decided(self) -> None:
        """A second approve (double click) never sends the email again."""
        self.repo.draft["status"] = "approved"

        response = self.client.post("/api/document-requests/drafts/draft-1/approve")

        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.gmail_client.sent, [])

    def test_manual_email_endpoint_processes_without_debug_or_gmail(self) -> None:
        """Manual local processing creates a review row without requiring Gmail."""
        app = FastAPI()
        app.include_router(document_requests.router, prefix="/api/document-requests")
        app.dependency_overrides[document_requests.get_connection] = fake_connection
        app.dependency_overrides[document_requests.get_repository] = lambda: self.repo
        app.dependency_overrides[document_requests.get_repository_scope] = lambda: (lambda: nullcontext(self.repo))
        app.dependency_overrides[document_requests.get_gmail_client] = lambda: None
        app.dependency_overrides[document_requests.get_extraction_service] = lambda: FakeExtractor()
        app.dependency_overrides[document_requests.get_agent_factory] = lambda: (lambda repo: FakeNoGmailAgent())
        client = TestClient(app)

        response = client.post(
            "/api/document-requests/emails/manual",
            json={
                "from": "Customer <customer@example.com>",
                "subject": "Order 6090004185",
                "body": "Please send order status.",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["fetched"], 1)
        self.assertEqual(response.json()["drafts_created"], 1)
        self.assertTrue(self.repo.email_inserted)

    def test_seed_scenarios_endpoint_processes_without_debug(self) -> None:
        """Scenario seeding uses real scenario emails and no DEBUG guard."""
        scenario_email = GmailEmail(
            gmail_message_id="scenario-scenario1",
            sender_email="customer@example.com",
            subject="Scenario order",
            body="Please send documents.",
        )

        with patch.object(document_requests, "load_scenario_emails", return_value=[scenario_email]):
            response = self.client.post("/api/document-requests/emails/seed-scenarios")

        self.assertEqual(response.status_code, 202)
        run = self.client.get("/api/document-requests/emails/fetch-status?source=scenarios").json()
        self.assertEqual(run["status"], "success")
        self.assertEqual(run["summary"]["fetched"], 1)
        self.assertEqual(run["summary"]["drafts_created"], 1)
        self.assertEqual(self.repo.deleted_ids, ["scenario-scenario1"])

    def test_load_scenario_emails_defaults_to_anonymized_data(self) -> None:
        """Scenario email loading defaults to the anonymized fixture directory."""
        captured: list[Path] = []

        def fake_loader(source_dir: Path) -> list[GmailEmail]:
            """Capture the source directory and return no emails."""
            captured.append(source_dir)
            return []

        with patch.dict("os.environ", {}, clear=True), patch.object(
            document_requests, "load_scenario_emails_from_dir", side_effect=fake_loader
        ):
            result = document_requests.load_scenario_emails()

        self.assertEqual(result, [])
        self.assertEqual(captured[0].name, "anonymized")
        self.assertEqual(captured[0].parent.name, "data")

    def test_oversized_bodies_are_rejected(self) -> None:
        """F22-04898: manual emails and edited drafts have length limits."""
        too_long = "x" * (document_requests.MAX_BODY_LENGTH + 1)
        manual = self.client.post(
            "/api/document-requests/emails/manual",
            json={"from_header": "a@example.com", "subject": "Hi", "body": too_long},
        )
        self.assertEqual(manual.status_code, 422)
        decision = self.client.post("/api/document-requests/drafts/draft-1/reject", json={"body": too_long})
        self.assertEqual(decision.status_code, 422)

    def test_approve_sends_gmail_draft(self) -> None:
        """Approve endpoint sends the Gmail draft and marks the row approved."""
        response = self.client.post("/api/document-requests/drafts/draft-1/approve")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "approved")
        self.assertEqual(self.gmail_client.sent, [("me", "gmail-draft-1")])
        self.assertEqual(self.repo.draft["decided_by"], "local-developer")

    def test_approve_saves_edited_body_and_updates_gmail_before_send(self) -> None:
        """Approve endpoint persists the reviewed body and sends the updated Gmail draft."""
        response = self.client.post(
            "/api/document-requests/drafts/draft-1/approve",
            json={"body": "Edited final reply."},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["body"], "Edited final reply.")
        self.assertEqual(self.repo.saved_bodies, [("draft-1", "Edited final reply.")])
        self.assertEqual(self.gmail_client.sent, [("me", "gmail-draft-1")])
        self.assertEqual(self.gmail_client.updated[0][0:2], ("me", "gmail-draft-1"))
        decoded = base64.urlsafe_b64decode(self.gmail_client.updated[0][2].encode("ascii"))
        self.assertIn(b"Edited final reply.", decoded)

    def test_reject_deletes_gmail_draft_and_marks_rejected(self) -> None:
        """Reject endpoint deletes the Gmail draft and marks the row rejected."""
        response = self.client.post("/api/document-requests/drafts/draft-1/reject")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "rejected")
        self.assertEqual(self.gmail_client.deleted, [("me", "gmail-draft-1")])

    def test_reject_saves_edited_body_before_marking_rejected(self) -> None:
        """Reject endpoint persists the final reviewed body for audit history."""
        response = self.client.post(
            "/api/document-requests/drafts/draft-1/reject",
            json={"body": "Edited rejected reply."},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["body"], "Edited rejected reply.")
        self.assertEqual(response.json()["status"], "rejected")
        self.assertEqual(self.repo.saved_bodies, [("draft-1", "Edited rejected reply.")])


class DocumentPreviewHeaderTests(unittest.TestCase):
    """F22-04866: stored documents can never run as a page in the UI origin."""

    def test_pdf_is_inline_with_sandbox_and_nosniff(self) -> None:
        """Allowlisted types stay inline but sandboxed."""
        result = document_requests.document_response_headers("application/pdf", "Invoice 1.pdf")
        self.assertEqual(result["media_type"], "application/pdf")
        self.assertEqual(result["headers"]["Content-Disposition"], 'inline; filename="Invoice 1.pdf"')
        self.assertEqual(result["headers"]["X-Content-Type-Options"], "nosniff")
        self.assertTrue(result["headers"]["Content-Security-Policy"].startswith("sandbox"))

    def test_active_content_is_downloaded_as_octet_stream(self) -> None:
        """HTML and SVG are served as attachments with a neutral type."""
        for mime_type in ("text/html", "image/svg+xml", "application/xhtml+xml", ""):
            with self.subTest(mime_type=mime_type):
                result = document_requests.document_response_headers(mime_type, "x.html")
                self.assertEqual(result["media_type"], "application/octet-stream")
                self.assertTrue(result["headers"]["Content-Disposition"].startswith("attachment;"))

    def test_file_name_cannot_break_the_header(self) -> None:
        """Quotes, backslashes, CR/LF and non-ASCII characters are replaced."""
        name = document_requests.safe_download_name('a"b\\c\r\nd\u00e9.pdf')
        self.assertEqual(name, "a_b_c__d_.pdf")


if __name__ == "__main__":
    unittest.main()
