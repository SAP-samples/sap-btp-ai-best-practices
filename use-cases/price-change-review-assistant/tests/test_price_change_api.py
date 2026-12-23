from __future__ import annotations

import unittest
import base64
from collections.abc import Iterator
from datetime import datetime, timezone
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.app.price_changes.batch_resolution import BatchPriceChangeProcessingError, PersistedDraftResult
from api.app.price_changes.extraction_service import ExtractionResult
from api.app.price_changes.models import (
    AgentProposal,
    FetchSummary,
    ManualEmailRequest,
    RawExtraction,
    RawExtractionItem,
    RequestedPrice,
)
from api.app.price_changes.settings import PriceChangeSettings
from api.app.routers import price_changes
from api.app.security import AuthenticatedUser, require_user


class FakeResult:
    def __init__(self, rows: list[dict[str, object]] | None = None) -> None:
        self.rows = rows or []

    def mappings(self) -> "FakeResult":
        return self

    def all(self) -> list[dict[str, object]]:
        return self.rows

    def first(self) -> dict[str, object] | None:
        return self.rows[0] if self.rows else None


class FakeConnection:
    def __init__(self) -> None:
        """Create an in-memory fake HANA connection for API tests.

        Returns:
            None.
        """
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.row = {
            "draft_id": "draft-1",
            "gmail_message_id": "m1",
            "supplier_id": "SUP001",
            "material_code": "8510031",
            "original_price": "2150.00",
            "requested_new_price": "2450.00",
            "currency": "EUR",
            "uom": "EA",
            "effective_from": "2026-04-30",
            "validation_errors_json": "[]",
            "status": "ready_for_review",
        }
        self.attachment_row = {
            "attachment_id": "att-1",
            "gmail_message_id": "m1",
            "source": "manual",
            "filename": "price update.csv",
            "mime_type": "text/csv",
            "file_extension": "csv",
            "size_bytes": 23,
            "content_base64": base64.b64encode(b"sku,new_price\nA1,12.50\n").decode("ascii"),
            "text_preview": "sku,new_price\nA1,12.50",
        }
        self.processing_runs: dict[str, dict[str, object]] = {}
        self.processing_events: list[dict[str, object]] = []

    def execute(self, statement: object, params: dict[str, object] | None = None) -> FakeResult:
        """Record SQL calls and return fake rows for API tests.

        Args:
            statement: SQLAlchemy statement object.
            params: Optional bound parameters.

        Returns:
            FakeResult for the requested SQL marker.
        """
        sql = str(statement)
        self.calls.append((sql, params or {}))
        if sql.startswith("SELECT * FROM price_change_drafts"):
            return FakeResult([self.row])
        if sql.startswith("SELECT * FROM email_attachments"):
            return FakeResult([self.attachment_row])
        if sql.startswith("SELECT * FROM price_change_processing_runs") and params:
            row = self.processing_runs.get(str(params.get("processing_run_id")))
            return FakeResult([row] if row else [])
        if sql.startswith("SELECT * FROM price_change_processing_events") and params:
            run_id = str(params.get("processing_run_id"))
            return FakeResult([row for row in self.processing_events if row["processing_run_id"] == run_id])
        if "FROM email_attachments WHERE gmail_message_id" in sql:
            return FakeResult([
                {
                    "attachment_id": self.attachment_row["attachment_id"],
                    "filename": self.attachment_row["filename"],
                    "mime_type": self.attachment_row["mime_type"],
                    "file_extension": self.attachment_row["file_extension"],
                    "size_bytes": self.attachment_row["size_bytes"],
                }
            ])
        if "FROM price_change_drafts" in sql:
            return FakeResult([self.row])
        if sql.startswith("UPDATE price_change_drafts") and params:
            self.row.update(params)
        if sql.startswith("UPSERT price_change_processing_runs") and params:
            run_id = str(params["processing_run_id"])
            current = self.processing_runs.get(run_id, {})
            current.update(params)
            self.processing_runs[run_id] = current
        if sql.startswith("UPDATE price_change_processing_runs") and params:
            run_id = str(params["processing_run_id"])
            current = self.processing_runs.get(run_id, {"processing_run_id": run_id})
            current.update(params)
            self.processing_runs[run_id] = current
        if sql.startswith("INSERT INTO price_change_processing_events") and params:
            self.processing_events.append(dict(params))
        return FakeResult()


class FakeGmailFetchService:
    """Fake Gmail fetcher that records whether Gmail APIs were requested.

    Attributes:
        list_calls: Number of Gmail list calls.
        full_message_calls: Number of Gmail full-message fetch calls.
    """

    def __init__(self) -> None:
        """Create a fake Gmail fetch service with no messages.

        Returns:
            None.
        """
        self.list_calls = 0
        self.full_message_calls = 0

    def list_inbox_message_refs(self, query: str) -> list[dict[str, str]]:
        """Return no Gmail message references for fetch endpoint tests.

        Args:
            query: Gmail search query.

        Returns:
            Empty list of Gmail message references.
        """
        self.list_calls += 1
        return []

    def get_full_messages(self, message_refs: list[dict[str, str]]) -> list[dict[str, object]]:
        """Return no full Gmail messages for fetch endpoint tests.

        Args:
            message_refs: Message references to fetch.

        Returns:
            Empty list of Gmail messages.
        """
        self.full_message_calls += 1
        return []


class FakeExtractionService:
    """Fake extraction service that returns configurable price-request output."""

    def __init__(self, extraction: RawExtraction | None = None) -> None:
        """Create a fake extractor.

        Args:
            extraction: Optional extraction payload to return for every email.

        Returns:
            None.
        """
        self.extraction = extraction or RawExtraction(
            is_price_request=False,
            reason="Not a price request.",
            confidence=0.8,
            items=[],
        )
        self.emails: list[object] = []
        self.attachments: list[list[object]] = []

    def extract(
        self,
        email: object,
        attachments: list[object] | None = None,
        token_usage_tracker: object | None = None,
        llm_usage_context: object | None = None,
    ) -> ExtractionResult:
        """Record the email and return the configured extraction.

        Args:
            email: Email object passed by the API processing flow.
            token_usage_tracker: Optional token tracker, ignored by the fake.
            llm_usage_context: Optional Cloud Logging context, ignored by the fake.

        Returns:
            ExtractionResult with no validation errors.
        """
        self.emails.append(email)
        self.attachments.append(attachments or [])
        return ExtractionResult(
            extraction=self.extraction,
            raw_model_output=self.extraction.model_dump_json(),
            validation_errors=[],
        )


class FailingExtractionService:
    """Fake extractor that raises to exercise processing-run failure reporting."""

    def extract(
        self,
        email: object,
        attachments: list[object] | None = None,
        token_usage_tracker: object | None = None,
        llm_usage_context: object | None = None,
    ) -> ExtractionResult:
        """Raise a deterministic extraction error.

        Args:
            email: Email object passed by the API processing flow.
            attachments: Optional attachments, ignored.
            token_usage_tracker: Optional token tracker, ignored.
            llm_usage_context: Optional Cloud Logging context, ignored.

        Raises:
            RuntimeError: Always raised for failure-path tests.
        """
        raise RuntimeError("attachment extractor unavailable")


class FakeCompletionModelClient:
    """Fake Stage 2 completion client that records router constructor arguments."""

    instances: list["FakeCompletionModelClient"] = []

    def __init__(
        self,
        model_name: str,
        reasoning_effort: str = "low",
    ) -> None:
        """Create a fake completion model client and record constructor arguments.

        Args:
            model_name: Configured completion model name.
            reasoning_effort: Configured GPT-5 reasoning effort.

        Returns:
            None.
        """
        self.model_name = model_name
        self.reasoning_effort = reasoning_effort
        FakeCompletionModelClient.instances.append(self)


class FakeBatchProcessor:
    """Fake batch processor that returns one ready draft per extracted item."""

    instances: list["FakeBatchProcessor"] = []

    def __init__(self, tools: object, completion_client: object, completion_batch_size: int = 8) -> None:
        """Create a fake batch processor and record constructor arguments.

        Args:
            tools: Price-change tools object passed by the router.
            completion_client: Completion client created by the router.
            completion_batch_size: Configured completion batch size.

        Returns:
            None.
        """
        self.tools = tools
        self.completion_client = completion_client
        self.completion_batch_size = completion_batch_size
        self.calls: list[dict[str, object]] = []
        FakeBatchProcessor.instances.append(self)

    def process_email(
        self,
        email: object,
        extraction: RawExtraction,
        extraction_id: str,
        token_usage_tracker: object | None = None,
        progress_reporter: object | None = None,
        llm_usage_context: object | None = None,
    ) -> list[PersistedDraftResult]:
        """Return ready persisted draft results without calling model services.

        Args:
            email: Email being processed.
            extraction: Raw extraction for the email.
            extraction_id: Persisted extraction id.
            token_usage_tracker: Optional token tracker.
            progress_reporter: Optional progress reporter.
            llm_usage_context: Optional Cloud Logging context.

        Returns:
            Persisted draft results, one per extracted item.
        """
        self.calls.append(
            {
                "email": email,
                "extraction": extraction,
                "extraction_id": extraction_id,
                "token_usage_tracker": token_usage_tracker,
                "progress_reporter": progress_reporter,
                "llm_usage_context": llm_usage_context,
            }
        )
        results: list[PersistedDraftResult] = []
        for item_index, item in enumerate(extraction.items or []):
            draft_id = f"draft-from-batch-{item_index + 1}"
            proposal = AgentProposal(
                status="ready_for_review",
                gmail_message_id=email.gmail_message_id,
                email_date=email.email_date.isoformat(),
                confidence=0.9,
                explanation="Resolved by fake batch processor.",
                supplier_id="SUP001",
                supplier_name="Tech Solutions",
                supplier_email=email.sender_email,
                material_number=item.material_number,
                original_price="10.00",
                requested_new_price="12.00",
                currency="EUR",
                effective_from="2026-05-01",
            )
            results.append(PersistedDraftResult(item_index=item_index, proposal=proposal, draft_id=draft_id))
            if progress_reporter is not None:
                progress_reporter.event("draft_saved", "Draft saved for review", metadata={"draft_id": draft_id})
        return results


class FailingPartialBatchProcessor(FakeBatchProcessor):
    """Fake batch processor that raises after exposing one persisted draft result."""

    def process_email(
        self,
        email: object,
        extraction: RawExtraction,
        extraction_id: str,
        token_usage_tracker: object | None = None,
        progress_reporter: object | None = None,
        llm_usage_context: object | None = None,
    ) -> list[PersistedDraftResult]:
        """Raise a partial-results batch failure after one ready draft result.

        Args:
            email: Email being processed.
            extraction: Raw extraction for the email.
            extraction_id: Persisted extraction id.
            token_usage_tracker: Optional token tracker.
            progress_reporter: Optional progress reporter.
            llm_usage_context: Optional Cloud Logging context.

        Raises:
            BatchPriceChangeProcessingError: Always raised with one partial draft result.
        """
        self.calls.append(
            {
                "email": email,
                "extraction": extraction,
                "extraction_id": extraction_id,
                "token_usage_tracker": token_usage_tracker,
                "progress_reporter": progress_reporter,
                "llm_usage_context": llm_usage_context,
            }
        )
        item = (extraction.items or [RawExtractionItem()])[0]
        partial_result = PersistedDraftResult(
            item_index=0,
            proposal=AgentProposal(
                status="ready_for_review",
                gmail_message_id=email.gmail_message_id,
                email_date=email.email_date.isoformat(),
                confidence=0.9,
                explanation="Resolved before fake batch failure.",
                supplier_id="SUP001",
                supplier_name="Tech Solutions",
                supplier_email=email.sender_email,
                material_number=item.material_number,
                original_price="10.00",
                requested_new_price="12.00",
                currency="EUR",
                effective_from="2026-05-01",
            ),
            draft_id="draft-before-batch-failure",
        )
        if progress_reporter is not None:
            progress_reporter.event(
                "draft_saved",
                "Draft saved for review",
                metadata={"draft_id": partial_result.draft_id},
            )
        raise BatchPriceChangeProcessingError([partial_result], RuntimeError("completion batch failed"))


class FakeS4LookupRepository:
    """Fake S/4 lookup repository injected into API tests."""

    def find_supplier_by_email(self, email: str | None) -> dict[str, object]:
        """Return no supplier for API tests that do not exercise lookup behavior."""
        return {"status": "not_found", "candidates": []}

    def find_supplier_by_id(self, supplier_id: str | None) -> dict[str, object]:
        """Return no supplier for API tests that do not exercise lookup behavior."""
        return {"status": "not_found", "candidates": []}

    def find_supplier_by_name(self, name_or_company: str | None) -> dict[str, object]:
        """Return no supplier for API tests that do not exercise lookup behavior."""
        return {"status": "not_found", "candidates": []}

    def find_material_by_number(self, material_number: str | None) -> dict[str, object]:
        """Return no material for API tests that do not exercise lookup behavior."""
        return {"status": "not_found", "candidates": []}

    def search_materials_by_description(
        self,
        query: str | None,
        supplier_id: str | None = None,
    ) -> dict[str, object]:
        """Return no material for API tests that do not exercise lookup behavior."""
        return {"status": "not_found", "candidates": []}

    def get_current_supplier_material_price(
        self,
        supplier_id: str | None,
        material_number: str | None,
    ) -> dict[str, object]:
        """Return no price for API tests that do not exercise lookup behavior."""
        return {"status": "not_found", "price": None}


class FakeS4PriceApprovalService:
    """Fake user-triggered S/4 price writer for API approval tests."""

    def __init__(self) -> None:
        """Create a successful fake S/4 writer.

        Returns:
            None.
        """
        self.result: dict[str, object] = {
            "status": "created_condition",
            "message": "PPR0 condition created.",
            "condition_record": "0000014000",
        }
        self.calls: list[dict[str, object]] = []

    def approve_draft(self, draft: dict[str, object]) -> dict[str, object]:
        """Record the draft and return the configured S/4 write result.

        Args:
            draft: Reviewed draft from HANA.

        Returns:
            Configured S/4 write result.
        """
        self.calls.append(draft)
        return self.result


def fake_settings() -> PriceChangeSettings:
    return PriceChangeSettings(
        google_credentials_json_b64=None,
        google_token_json_b64=None,
        fetch_max_days=7,
        extractor_model="gpt-4o-mini",
        agent_model="gpt-5.4",
        agent_reasoning_effort="low",
        completion_batch_size=25,
        gmail_mailbox_id="me",
    )


def fake_connection() -> Iterator[FakeConnection]:
    yield FakeConnection()


class PriceChangeApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = FakeConnection()
        self.gmail_service = FakeGmailFetchService()
        self.extraction_service = FakeExtractionService()
        self.s4_lookup = FakeS4LookupRepository()
        self.s4_price_approval = FakeS4PriceApprovalService()
        FakeBatchProcessor.instances = []
        FakeCompletionModelClient.instances = []

        def override_connection() -> Iterator[FakeConnection]:
            """Yield the shared fake connection for one API test.

            Returns:
                Iterator yielding the in-memory fake connection.
            """
            yield self.connection

        app = FastAPI()
        app.include_router(price_changes.router, prefix="/api")
        app.dependency_overrides[require_user] = lambda: AuthenticatedUser(user_id="test-user")
        app.dependency_overrides[price_changes.get_settings] = fake_settings
        app.dependency_overrides[price_changes.get_connection] = override_connection
        app.dependency_overrides[price_changes.get_gmail_fetch_service] = lambda: self.gmail_service
        app.dependency_overrides[price_changes.get_extraction_service] = lambda: self.extraction_service
        app.dependency_overrides[price_changes.get_s4_lookup_repository] = lambda: self.s4_lookup
        app.dependency_overrides[price_changes.get_s4_price_approval_service] = lambda: self.s4_price_approval
        self.client = TestClient(app)

    def test_fetch_new_returns_summary_shape(self) -> None:
        response = self.client.post("/api/emails/fetch-new")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("fetched", payload)
        self.assertIn("created_draft_ids", payload)
        self.assertNotIn("token_usage", payload)

    def test_fetch_new_can_return_empty_token_usage_report(self) -> None:
        response = self.client.post("/api/emails/fetch-new?include_token_usage=true")

        self.assertEqual(response.status_code, 200)
        token_usage = response.json()["token_usage"]
        self.assertEqual(token_usage["records"], [])
        self.assertEqual(token_usage["totals"]["calls"], 0)

    def test_fetch_new_does_not_persist_token_usage_in_summary_json(self) -> None:
        response = self.client.post("/api/emails/fetch-new?include_token_usage=true")

        self.assertEqual(response.status_code, 200)
        _sql, params = next(call for call in self.connection.calls if "summary_json" in call[1])
        self.assertNotIn("token_usage", str(params["summary_json"]))

    def test_manual_email_requires_sender_subject_and_body(self) -> None:
        response = self.client.post("/api/emails/manual", json={"sender_email": "supplier@example.com"})

        self.assertEqual(response.status_code, 422)

    def test_manual_email_persists_unique_synthetic_messages_without_gmail_fetch_state(self) -> None:
        first = self.client.post(
            "/api/emails/manual",
            json={
                "sender_email": "supplier@example.com",
                "subject": "Price update",
                "body": "Please review this request.",
            },
        )
        second = self.client.post(
            "/api/emails/manual",
            json={
                "sender_email": "supplier@example.com",
                "subject": "Price update",
                "body": "Please review this request.",
            },
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        email_inserts = [params for sql, params in self.connection.calls if "INSERT INTO gmail_emails" in sql]
        self.assertEqual(len(email_inserts), 2)
        self.assertTrue(email_inserts[0]["gmail_message_id"].startswith("manual-"))
        self.assertTrue(email_inserts[1]["gmail_message_id"].startswith("manual-"))
        self.assertNotEqual(email_inserts[0]["gmail_message_id"], email_inserts[1]["gmail_message_id"])
        self.assertEqual(email_inserts[0]["sender_email"], "supplier@example.com")
        self.assertIsInstance(email_inserts[0]["email_date"], datetime)
        self.assertIsNotNone(email_inserts[0]["email_date"].tzinfo)
        self.assertEqual(email_inserts[0]["email_date"].tzinfo, timezone.utc)
        self.assertEqual(self.gmail_service.list_calls, 0)
        self.assertFalse(any("gmail_fetch_state" in sql for sql, _params in self.connection.calls))

    def test_manual_non_price_email_skips_agent(self) -> None:
        with (
            patch.object(price_changes, "BatchPriceChangeProcessor", FakeBatchProcessor),
            patch.object(price_changes, "CompletionModelClient", FakeCompletionModelClient),
        ):
            response = self.client.post(
                "/api/emails/manual",
                json={
                    "sender_email": "supplier@example.com",
                    "subject": "Meeting notes",
                    "body": "No price change is requested here.",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["fetched"], 1)
        self.assertEqual(payload["not_price_request"], 1)
        self.assertEqual(payload["drafts_created"], 0)
        self.assertEqual(FakeBatchProcessor.instances, [])
        self.assertTrue(any(params.get("status") == "not_price_request" for _sql, params in self.connection.calls))

    def test_manual_price_email_uses_batch_completion_path(self) -> None:
        self.extraction_service.extraction = RawExtraction(
            is_price_request=True,
            reason="Supplier asks for a price update.",
            confidence=0.9,
            supplier_email="supplier@example.com",
            items=[
                RawExtractionItem(
                    material_number="8510031",
                    requested_price=RequestedPrice(mode="absolute", value="12.00"),
                    currency="EUR",
                    valid_from_raw="2026-05-01",
                )
            ],
        )

        with (
            patch.object(price_changes, "BatchPriceChangeProcessor", FakeBatchProcessor),
            patch.object(price_changes, "CompletionModelClient", FakeCompletionModelClient),
        ):
            response = self.client.post(
                "/api/emails/manual",
                json={
                    "sender_email": "supplier@example.com",
                    "subject": "Price update",
                    "body": "Please change material 8510031 to EUR 12.00 from 2026-05-01.",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["fetched"], 1)
        self.assertEqual(payload["drafts_created"], 1)
        self.assertEqual(payload["ready_for_review"], 1)
        self.assertEqual(payload["created_draft_ids"], ["draft-from-batch-1"])
        self.assertEqual(len(FakeBatchProcessor.instances), 1)
        self.assertEqual(len(FakeBatchProcessor.instances[0].calls), 1)
        self.assertIs(FakeBatchProcessor.instances[0].tools.lookup_repository, self.s4_lookup)
        self.assertEqual(FakeBatchProcessor.instances[0].completion_batch_size, 25)
        self.assertEqual(len(FakeCompletionModelClient.instances), 1)
        self.assertIs(FakeBatchProcessor.instances[0].completion_client, FakeCompletionModelClient.instances[0])
        llm_usage_context = FakeBatchProcessor.instances[0].calls[0]["llm_usage_context"]
        self.assertEqual(llm_usage_context.route, "/api/emails/manual")
        self.assertEqual(llm_usage_context.method, "POST")
        self.assertTrue(llm_usage_context.correlation_id)
        self.assertEqual(FakeCompletionModelClient.instances[0].model_name, "gpt-5.4")
        self.assertEqual(FakeCompletionModelClient.instances[0].reasoning_effort, "low")
        self.assertTrue(any(params.get("status") == "processed" for _sql, params in self.connection.calls))

    def test_process_price_change_email_records_partial_batch_drafts_before_failure(self) -> None:
        """Partial persisted batch drafts are counted before re-raising processor failure."""
        self.extraction_service.extraction = RawExtraction(
            is_price_request=True,
            reason="Supplier asks for a price update.",
            confidence=0.9,
            supplier_email="supplier@example.com",
            items=[
                RawExtractionItem(
                    material_number="8510031",
                    requested_price=RequestedPrice(mode="absolute", value="12.00"),
                    currency="EUR",
                    valid_from_raw="2026-05-01",
                )
            ],
        )
        summary = FetchSummary()
        settings = fake_settings()
        repo = price_changes.PriceChangeRepository(self.connection)
        tools = price_changes.PriceChangeTools(repo, self.s4_lookup)
        email = price_changes.manual_request_to_email(
            ManualEmailRequest(
                sender_email="supplier@example.com",
                subject="Price update",
                body="Please change material 8510031 to EUR 12.00 from 2026-05-01.",
            ),
            datetime.now(timezone.utc),
        )

        with (
            patch.object(price_changes, "BatchPriceChangeProcessor", FailingPartialBatchProcessor),
            patch.object(price_changes, "CompletionModelClient", FakeCompletionModelClient),
            self.assertRaises(BatchPriceChangeProcessingError),
        ):
            price_changes.process_price_change_email(
                email=email,
                summary=summary,
                settings=settings,
                repo=repo,
                extractor=self.extraction_service,
                tools=tools,
            )

        self.assertEqual(summary.fetched, 1)
        self.assertEqual(summary.drafts_created, 1)
        self.assertEqual(summary.created_draft_ids, ["draft-before-batch-failure"])
        self.assertEqual(summary.ready_for_review, 1)
        self.assertEqual(summary.agent_failed, 1)
        status_updates = [params for _sql, params in self.connection.calls if params.get("status") == "agent_failed"]
        self.assertEqual(len(status_updates), 1)
        self.assertIn("completion batch failed", str(status_updates[0]["error_message"]))

    def test_manual_price_email_records_processing_progress_snapshot(self) -> None:
        self.extraction_service.extraction = RawExtraction(
            is_price_request=True,
            reason="Supplier asks for a price update.",
            confidence=0.9,
            supplier_email="supplier@example.com",
            items=[
                RawExtractionItem(
                    material_number="8510031",
                    requested_price=RequestedPrice(mode="absolute", value="12.00"),
                    currency="EUR",
                    valid_from_raw="2026-05-01",
                )
            ],
        )

        with (
            patch.object(price_changes, "BatchPriceChangeProcessor", FakeBatchProcessor),
            patch.object(price_changes, "CompletionModelClient", FakeCompletionModelClient),
        ):
            response = self.client.post(
                "/api/emails/manual",
                json={
                    "sender_email": "supplier@example.com",
                    "subject": "Price update",
                    "body": "Please change material 8510031 to EUR 12.00 from 2026-05-01.",
                    "processing_run_id": "run-manual-1",
                },
            )
        snapshot = self.client.get("/api/processing-runs/run-manual-1")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(snapshot.status_code, 200)
        payload = snapshot.json()
        self.assertEqual(payload["run"]["processing_run_id"], "run-manual-1")
        self.assertEqual(payload["run"]["status"], "success")
        event_messages = [event["message"] for event in payload["events"]]
        self.assertIn("Classifying email", event_messages)
        self.assertIn("Extracting requested price lines", event_messages)
        self.assertIn("Draft saved for review", event_messages)
        self.assertNotIn("Please change material", " ".join(event_messages))

    def test_fetch_new_accepts_processing_run_id_query_parameter(self) -> None:
        response = self.client.post("/api/emails/fetch-new?processing_run_id=run-fetch-1")
        snapshot = self.client.get("/api/processing-runs/run-fetch-1")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(snapshot.status_code, 200)
        self.assertEqual(snapshot.json()["run"]["source_type"], "gmail_fetch")

    def test_processing_run_can_be_created_before_long_manual_upload(self) -> None:
        response = self.client.post(
            "/api/processing-runs",
            json={"processing_run_id": "run-precreated-1", "source_type": "manual"},
        )
        snapshot = self.client.get("/api/processing-runs/run-precreated-1")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(snapshot.status_code, 200)
        self.assertEqual(snapshot.json()["run"]["processing_run_id"], "run-precreated-1")
        self.assertEqual(snapshot.json()["run"]["status"], "running")
        self.assertEqual(snapshot.json()["events"][0]["message"], "Preparing analysis")

    def test_processing_run_is_marked_failed_when_manual_upload_processing_errors(self) -> None:
        self.extraction_service = FailingExtractionService()
        app = FastAPI()

        def override_connection() -> Iterator[FakeConnection]:
            """Yield the shared fake connection for the failure-path test.

            Returns:
                Iterator yielding the in-memory fake connection.
            """
            yield self.connection

        app.include_router(price_changes.router, prefix="/api")
        app.dependency_overrides[require_user] = lambda: AuthenticatedUser(user_id="test-user")
        app.dependency_overrides[price_changes.get_settings] = fake_settings
        app.dependency_overrides[price_changes.get_connection] = override_connection
        app.dependency_overrides[price_changes.get_extraction_service] = lambda: self.extraction_service
        app.dependency_overrides[price_changes.get_s4_lookup_repository] = lambda: self.s4_lookup
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post(
            "/api/emails/manual",
            json={
                "sender_email": "supplier@example.com",
                "subject": "Price update",
                "body": "Please review the attached price file.",
                "processing_run_id": "run-failed-1",
            },
        )
        snapshot = client.get("/api/processing-runs/run-failed-1")

        self.assertEqual(response.status_code, 500)
        self.assertEqual(snapshot.status_code, 200)
        self.assertEqual(snapshot.json()["run"]["status"], "failed")
        self.assertEqual(snapshot.json()["run"]["current_stage"], "analysis_failed")
        self.assertEqual(snapshot.json()["run"]["current_message"], "Analysis failed")
        self.assertIn("attachment extractor unavailable", snapshot.json()["run"]["error_message"])

    def test_manual_email_with_attachments_persists_files_and_processes_email(self) -> None:
        response = self.client.post(
            "/api/emails/manual-with-attachments",
            data={
                "sender_email": "supplier@example.com",
                "subject": "Price update",
                "body": "Please see the attached price file.",
            },
            files=[
                (
                    "attachments",
                    ("../price update.csv", b"sku,new_price\nA1,12.50\n", "text/csv"),
                )
            ],
        )

        self.assertEqual(response.status_code, 200)
        attachment_inserts = [params for sql, params in self.connection.calls if "INSERT INTO email_attachments" in sql]
        self.assertEqual(len(attachment_inserts), 1)
        self.assertEqual(attachment_inserts[0]["filename"], "price update.csv")
        self.assertEqual(attachment_inserts[0]["mime_type"], "text/csv")
        self.assertEqual(response.json()["attachments_downloaded"], 1)
        self.assertEqual(len(self.extraction_service.attachments[0]), 1)

    def test_download_email_attachment_returns_original_bytes_and_filename(self) -> None:
        response = self.client.get("/api/email-attachments/att-1/download")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"sku,new_price\nA1,12.50\n")
        self.assertEqual(response.headers["content-type"], "text/csv; charset=utf-8")
        self.assertIn("price%20update.csv", response.headers["content-disposition"])

    def test_list_drafts_returns_items(self) -> None:
        response = self.client.get("/api/price-change-drafts")

        self.assertEqual(response.status_code, 200)
        self.assertIn("items", response.json())

    def test_list_history_returns_items(self) -> None:
        response = self.client.get("/api/price-change-history")

        self.assertEqual(response.status_code, 200)
        self.assertIn("items", response.json())

    def test_list_history_returns_pagination_metadata_and_caps_limit(self) -> None:
        response = self.client.get("/api/price-change-history?limit=200&offset=50")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("items", payload)
        self.assertEqual(payload["limit"], 50)
        self.assertEqual(payload["offset"], 50)
        self.assertIn("total", payload)
        self.assertIn("approved", payload)
        self.assertIn("rejected", payload)

    def test_reset_history_returns_deleted_count(self) -> None:
        response = self.client.delete("/api/price-change-history")

        self.assertEqual(response.status_code, 200)
        self.assertIn("deleted_history", response.json())
        calls = [sql for sql, _params in self.connection.calls]
        self.assertTrue(any(sql.startswith("DELETE FROM price_change_drafts") for sql in calls))

    def test_approve_draft_returns_updated_draft(self) -> None:
        response = self.client.post("/api/price-change-drafts/draft-1/approve")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "approved")
        self.assertEqual(response.json()["s4_write_result"]["status"], "created_condition")
        self.assertEqual(response.json()["reviewed_by"], "test-user")
        self.assertEqual(len(self.s4_price_approval.calls), 1)
        calls = [sql for sql, _params in self.connection.calls]
        self.assertFalse(any("UPDATE materials" in sql for sql in calls))
        self.assertFalse(any("UPSERT supplier_material_prices" in sql for sql in calls))

    def test_approve_draft_returns_424_and_keeps_draft_active_when_s4_rejects(self) -> None:
        self.s4_price_approval.result = {
            "status": "service_unavailable",
            "service": "API_PURGPRCGCONDITIONRECORD_SRV",
            "condition_type": "PPR0",
            "message": (
                "S/4 price update could not be applied: API_PURGPRCGCONDITIONRECORD_SRV is unavailable. "
                "Ask the SAP team to activate SAP_COM_0294."
            ),
        }

        response = self.client.post("/api/price-change-drafts/draft-1/approve")

        self.assertEqual(response.status_code, 424)
        detail = response.json()["detail"]
        self.assertEqual(detail["s4_status"], "service_unavailable")
        self.assertIn("SAP_COM_0294", detail["message"])
        self.assertEqual(detail["draft"]["status"], "ready_for_review")
        self.assertEqual(detail["draft"]["s4_write_result"]["status"], "service_unavailable")

    def test_reject_draft_returns_updated_draft(self) -> None:
        response = self.client.post("/api/price-change-drafts/draft-1/reject")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "rejected")
        self.assertEqual(response.json()["reviewed_by"], "test-user")

    def test_patch_draft_records_the_signed_in_editor(self) -> None:
        response = self.client.patch("/api/price-change-drafts/draft-1", json={"explanation": "Checked with supplier"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["last_edited_by"], "test-user")

    def test_review_actions_emit_security_events_with_the_user(self) -> None:
        with self.assertLogs("api.app.security_events", level="INFO") as logs:
            self.client.post("/api/price-change-drafts/draft-1/reject")
        self.assertIn("security_event action=reject_draft user=test-user draft_id=draft-1", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
