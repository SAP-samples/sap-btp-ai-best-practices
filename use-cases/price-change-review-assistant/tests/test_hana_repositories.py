from __future__ import annotations

import unittest
from datetime import datetime, timezone
from decimal import Decimal

from api.app.price_changes.models import AgentProposal, EmailAttachment, GmailEmail
from api.app.price_changes.repositories import PriceChangeRepository
from api.app.price_changes.schema import (
    EMAIL_ATTACHMENTS_REQUIRED_COLUMNS,
    PROCESSING_EVENTS_TABLE,
    PROCESSING_RUNS_TABLE,
    reset_draft_audit_columns_cache,
    reset_email_attachments_schema_cache,
    reset_processing_progress_schema_cache,
)


class FakeResult:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows

    def mappings(self) -> "FakeResult":
        return self

    def all(self) -> list[dict[str, object]]:
        return self.rows

    def first(self) -> dict[str, object] | None:
        return self.rows[0] if self.rows else None


class FakeConnection:
    def __init__(self, rows_by_marker: dict[str, list[dict[str, object]]] | None = None) -> None:
        self.rows_by_marker = rows_by_marker or {}
        self.calls: list[tuple[str, dict[str, object]]] = []

    def execute(self, statement: object, params: dict[str, object] | None = None) -> FakeResult:
        sql = str(statement)
        self.calls.append((sql, params or {}))
        for marker, rows in self.rows_by_marker.items():
            if marker in sql:
                return FakeResult(rows)
        return FakeResult([])


class HANARepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_email_attachments_schema_cache()
        reset_processing_progress_schema_cache()
        reset_draft_audit_columns_cache()

    def tearDown(self) -> None:
        reset_email_attachments_schema_cache()
        reset_processing_progress_schema_cache()
        reset_draft_audit_columns_cache()

    def test_email_exists_uses_bound_parameter(self) -> None:
        connection = FakeConnection({"gmail_emails": [{"gmail_message_id": "m1"}]})
        repo = PriceChangeRepository(connection)

        self.assertTrue(repo.email_exists("m1"))
        sql, params = connection.calls[0]
        self.assertIn(":gmail_message_id", sql)
        self.assertEqual(params, {"gmail_message_id": "m1"})

    def test_find_supplier_by_email_returns_candidate(self) -> None:
        connection = FakeConnection(
            {
                "FROM suppliers": [
                    {
                        "supplier_id": "SUP001",
                        "company": "Tech Solutions",
                        "email": "supplier@example.com",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        result = repo.find_supplier_by_email("supplier@example.com")

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["supplier"]["supplier_id"], "SUP001")

    def test_find_supplier_by_id_uses_bound_parameter(self) -> None:
        connection = FakeConnection(
            {
                "FROM suppliers": [
                    {
                        "supplier_id": "SUP001",
                        "company": "Tech Solutions",
                        "email": "supplier@example.com",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        result = repo.find_supplier_by_id("SUP001")

        sql, params = connection.calls[0]
        self.assertIn(":supplier_id", sql)
        self.assertEqual(params, {"supplier_id": "SUP001"})
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["supplier"]["supplier_id"], "SUP001")

    def test_insert_gmail_email_uses_message_fields(self) -> None:
        connection = FakeConnection()
        repo = PriceChangeRepository(connection)
        email = GmailEmail(
            gmail_message_id="m1",
            thread_id="t1",
            sender_name="Sender",
            sender_email="sender@example.com",
            subject="Price update",
            email_date=datetime(2026, 4, 27, 8, 0, tzinfo=timezone.utc),
            body="Body",
        )

        repo.insert_gmail_email(email)

        sql, params = connection.calls[0]
        self.assertIn("INSERT INTO gmail_emails", sql)
        self.assertEqual(params["gmail_message_id"], "m1")
        self.assertEqual(params["sender_email"], "sender@example.com")

    def test_insert_email_attachments_generates_ids_and_stores_content(self) -> None:
        connection = FakeConnection()
        repo = PriceChangeRepository(connection)
        attachment = EmailAttachment(
            filename="price update.csv",
            mime_type="text/csv",
            file_extension="csv",
            size_bytes=23,
            content_base64="c2t1LG5ld19wcmljZQpBMSwxMi41MAo=",
            text_preview="sku,new_price\nA1,12.50",
            source="manual",
        )

        stored = repo.insert_email_attachments("manual-1", [attachment])

        sql, params = next(call for call in connection.calls if "INSERT INTO email_attachments" in call[0])
        self.assertIn("INSERT INTO email_attachments", sql)
        self.assertTrue(stored[0].attachment_id.startswith("att-"))
        self.assertEqual(params["gmail_message_id"], "manual-1")
        self.assertEqual(params["filename"], "price update.csv")
        self.assertEqual(params["content_base64"], attachment.content_base64)

    def test_attachment_summary_creates_missing_attachment_table_before_select(self) -> None:
        connection = FakeConnection({"FROM email_attachments WHERE gmail_message_id": []})
        repo = PriceChangeRepository(connection)

        rows = repo.list_email_attachment_summaries("m1")

        create_index = next(
            index
            for index, call in enumerate(connection.calls)
            if "CREATE COLUMN TABLE email_attachments" in call[0]
        )
        select_index = next(
            index
            for index, call in enumerate(connection.calls)
            if "FROM email_attachments WHERE gmail_message_id" in call[0]
        )
        self.assertEqual(rows, [])
        self.assertLess(create_index, select_index)

    def test_attachment_summary_rejects_incompatible_existing_attachment_table(self) -> None:
        connection = FakeConnection(
            {
                "FROM sys.tables": [{"table_name": "EMAIL_ATTACHMENTS"}],
                "FROM sys.table_columns": [
                    {"column_name": "ATTACHMENT_ID", "data_type_name": "NVARCHAR"}
                ],
            }
        )
        repo = PriceChangeRepository(connection)

        with self.assertRaisesRegex(RuntimeError, "incompatible schema"):
            repo.list_email_attachment_summaries("m1")

    def test_attachment_summary_validates_existing_attachment_table_contract(self) -> None:
        connection = FakeConnection(
            {
                "FROM sys.tables": [{"table_name": "EMAIL_ATTACHMENTS"}],
                "FROM sys.table_columns": [
                    {"column_name": column_name, "data_type_name": data_type}
                    for column_name, data_type in EMAIL_ATTACHMENTS_REQUIRED_COLUMNS.items()
                ],
                "FROM email_attachments WHERE gmail_message_id": [],
            }
        )
        repo = PriceChangeRepository(connection)

        repo.list_email_attachment_summaries("m1")

        create_sql = "\n".join(sql for sql, _params in connection.calls if "CREATE COLUMN TABLE" in sql)
        self.assertEqual(create_sql, "")

    def test_processing_run_snapshot_records_current_stage_and_events(self) -> None:
        connection = FakeConnection(
            {
                "SELECT * FROM price_change_processing_runs": [
                    {
                        "processing_run_id": "run-1",
                        "source_type": "manual",
                        "status": "running",
                        "started_at": datetime(2026, 6, 5, 8, 0, tzinfo=timezone.utc),
                        "finished_at": None,
                        "last_heartbeat_at": datetime(2026, 6, 5, 8, 1, tzinfo=timezone.utc),
                        "current_stage": "checking_material",
                        "current_message": "Checking material in S/4",
                        "error_message": None,
                    }
                ],
                "SELECT * FROM price_change_processing_events": [
                    {
                        "event_id": "evt-1",
                        "processing_run_id": "run-1",
                        "sequence_number": 1,
                        "event_time": datetime(2026, 6, 5, 8, 0, tzinfo=timezone.utc),
                        "level": "info",
                        "stage": "classifying_email",
                        "message": "Classifying email",
                        "metadata_json": "{}",
                    }
                ],
            }
        )
        repo = PriceChangeRepository(connection)

        repo.create_processing_run("run-1", "manual")
        repo.append_processing_event("run-1", "checking_material", "Checking material in S/4")
        repo.complete_processing_run("run-1")
        snapshot = repo.get_processing_run_snapshot("run-1")

        create_sql = "\n".join(sql for sql, _params in connection.calls if "CREATE COLUMN TABLE" in sql)
        self.assertIn(f"CREATE COLUMN TABLE {PROCESSING_RUNS_TABLE}", create_sql)
        self.assertIn(f"CREATE COLUMN TABLE {PROCESSING_EVENTS_TABLE}", create_sql)
        self.assertEqual(snapshot["run"]["processing_run_id"], "run-1")
        self.assertEqual(snapshot["run"]["current_stage"], "checking_material")
        self.assertEqual(snapshot["events"][0]["message"], "Classifying email")
        self.assertTrue(any("UPSERT price_change_processing_runs" in sql for sql, _params in connection.calls))
        self.assertTrue(any("INSERT INTO price_change_processing_events" in sql for sql, _params in connection.calls))

    def test_list_price_change_drafts_adds_attachment_metadata_without_content(self) -> None:
        connection = FakeConnection(
            {
                "SELECT d.*, e.subject": [
                    {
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
                ],
                "FROM email_attachments WHERE gmail_message_id": [
                    {
                        "attachment_id": "att-1",
                        "filename": "request.pdf",
                        "mime_type": "application/pdf",
                        "file_extension": "pdf",
                        "size_bytes": 1024,
                    }
                ],
            }
        )
        repo = PriceChangeRepository(connection)

        rows = repo.list_price_change_drafts()

        self.assertIn('"attachment_id": "att-1"', rows[0]["attachments_json"])
        self.assertIn('"filename": "request.pdf"', rows[0]["attachments_json"])
        self.assertNotIn("content_base64", rows[0]["attachments_json"])

    def test_get_email_attachment_returns_raw_content_row(self) -> None:
        connection = FakeConnection(
            {
                "FROM email_attachments WHERE attachment_id": [
                    {
                        "attachment_id": "att-1",
                        "gmail_message_id": "m1",
                        "filename": "request.pdf",
                        "mime_type": "application/pdf",
                        "file_extension": "pdf",
                        "size_bytes": 13,
                        "content_base64": "JVBERi0xLjcK",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        attachment = repo.get_email_attachment("att-1")

        self.assertEqual(attachment["filename"], "request.pdf")
        self.assertEqual(attachment["content_base64"], "JVBERi0xLjcK")

    def test_insert_price_change_draft_returns_draft_id(self) -> None:
        connection = FakeConnection()
        repo = PriceChangeRepository(connection)
        proposal = AgentProposal(
            status="ready_for_review",
            gmail_message_id="m1",
            email_date="2026-04-27T08:00:00Z",
            confidence=0.9,
            explanation="Resolved from HANA.",
            supplier_id="SUP001",
            material_number="8510031",
            original_price="2150.00",
            requested_new_price="2450.00",
            currency="EUR",
        )

        draft_id = repo.insert_price_change_draft(
            proposal=proposal,
            extraction_id="ext1",
            item_index=0,
            raw_agent_output={"status": "ready_for_review"},
        )

        sql, params = connection.calls[0]
        self.assertIn("INSERT INTO price_change_drafts", sql)
        self.assertEqual(params["gmail_message_id"], "m1")
        self.assertEqual(params["item_index"], 0)
        self.assertTrue(draft_id.startswith("draft-"))

    def test_insert_price_change_draft_binds_decimal_comma_prices_as_decimals(self) -> None:
        """Repository normalizes localized price text before HANA DECIMAL binding."""
        connection = FakeConnection()
        repo = PriceChangeRepository(connection)
        proposal = AgentProposal(
            status="needs_human_review",
            gmail_message_id="m1",
            email_date="2026-04-27T08:00:00Z",
            confidence=0.8,
            explanation="Needs review but should still persist.",
            supplier_name="Hannah Schmidt",
            supplier_email="supplier.contact@example.com",
            material_number="A8622040",
            material_description="Terra-Flex Trail Runners",
            original_price=None,
            requested_new_price="11,236",
            currency=None,
            uom=None,
            price_change_mode="absolute",
            price_change_value="11,236",
            effective_from="2026-01-01",
            validation_errors=[
                "supplier_id is required",
                "original_price is required",
                "currency is required",
                "uom is required",
            ],
        )

        repo.insert_price_change_draft(
            proposal=proposal,
            extraction_id="ext1",
            item_index=0,
            raw_agent_output={"requested_new_price": "11,236"},
        )

        _sql, params = connection.calls[0]
        self.assertIsNone(params["original_price"])
        self.assertEqual(params["requested_new_price"], Decimal("11.236"))
        self.assertEqual(params["price_change_value"], "11,236")

    def test_patch_recomputes_status_and_clears_validation_errors(self) -> None:
        connection = FakeConnection(
            {
                "SELECT * FROM price_change_drafts": [
                    {
                        "draft_id": "draft-1",
                        "gmail_message_id": "m1",
                        "supplier_id": "SUP001",
                        "material_code": "8510031",
                        "original_price": "2150.00",
                        "requested_new_price": "2450.00",
                        "currency": "EUR",
                        "uom": "EA",
                        "effective_from": None,
                        "validation_errors_json": '["effective_from is required"]',
                        "status": "needs_human_review",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        repo.patch_price_change_draft("draft-1", {"effective_from": "2026-04-30", "status": "approved"})

        update_sql, params = next(call for call in connection.calls if call[0].startswith("UPDATE price_change_drafts"))
        self.assertIn("status = :status", update_sql)
        self.assertEqual(params["status"], "ready_for_review")
        self.assertEqual(params["validation_errors_json"], "[]")

    def test_patch_keeps_effective_to_optional(self) -> None:
        connection = FakeConnection(
            {
                "SELECT * FROM price_change_drafts": [
                    {
                        "draft_id": "draft-1",
                        "gmail_message_id": "m1",
                        "supplier_id": "SUP001",
                        "material_code": "8510031",
                        "original_price": "2150.00",
                        "requested_new_price": "2450.00",
                        "currency": "EUR",
                        "uom": "EA",
                        "effective_from": "2026-04-30",
                        "effective_to": None,
                        "validation_errors_json": "[]",
                        "status": "ready_for_review",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        repo.patch_price_change_draft("draft-1", {"effective_to": None})

        _update_sql, params = next(call for call in connection.calls if call[0].startswith("UPDATE price_change_drafts"))
        self.assertEqual(params["status"], "ready_for_review")
        self.assertEqual(params["validation_errors_json"], "[]")

    def test_list_recomputes_stale_validation_errors(self) -> None:
        connection = FakeConnection(
            {
                "SELECT d.*, e.subject": [
                    {
                        "draft_id": "draft-1",
                        "gmail_message_id": "m1",
                        "supplier_id": "SUP001",
                        "material_code": "8510031",
                        "original_price": "2150.00",
                        "requested_new_price": "2450.00",
                        "currency": "EUR",
                        "uom": "EA",
                        "effective_from": "2026-04-30",
                        "effective_to": None,
                        "validation_errors_json": '["effective_from is required"]',
                        "status": "needs_human_review",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        rows = repo.list_price_change_drafts()

        self.assertEqual(rows[0]["status"], "ready_for_review")
        self.assertEqual(rows[0]["validation_errors_json"], "[]")

    def test_list_preserves_non_required_review_errors(self) -> None:
        connection = FakeConnection(
            {
                "SELECT d.*, e.subject": [
                    {
                        "draft_id": "draft-1",
                        "gmail_message_id": "m1",
                        "supplier_id": "SUP003",
                        "material_code": "A8733053",
                        "original_price": "89.00",
                        "requested_new_price": "90.20",
                        "currency": "EUR",
                        "uom": "EA",
                        "effective_from": "2026-05-01",
                        "effective_to": None,
                        "validation_errors_json": '["material could not be resolved in S/4"]',
                        "status": "needs_human_review",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        rows = repo.list_price_change_drafts()

        self.assertEqual(rows[0]["status"], "needs_human_review")
        self.assertEqual(rows[0]["validation_errors_json"], '["material could not be resolved in S/4"]')

    def test_list_drafts_queries_only_active_statuses(self) -> None:
        connection = FakeConnection({"SELECT d.*, e.subject": []})
        repo = PriceChangeRepository(connection)

        repo.list_price_change_drafts()

        sql, _params = connection.calls[0]
        self.assertIn("d.status IN ('ready_for_review', 'needs_human_review', 'failed')", sql)

    def test_list_history_queries_terminal_statuses(self) -> None:
        connection = FakeConnection({"SELECT d.*, e.subject": [{"draft_id": "draft-1", "status": "approved"}]})
        repo = PriceChangeRepository(connection)

        rows = repo.list_price_change_history()

        sql, _params = connection.calls[0]
        self.assertIn("d.status IN ('approved', 'rejected')", sql)
        self.assertEqual(rows[0]["status"], "approved")

    def test_list_history_applies_newest_first_pagination(self) -> None:
        connection = FakeConnection({"SELECT d.*, e.subject": []})
        repo = PriceChangeRepository(connection)

        repo.list_price_change_history(limit=50, offset=50)

        sql, params = connection.calls[0]
        self.assertIn("d.status IN ('approved', 'rejected')", sql)
        self.assertIn("ORDER BY d.updated_at DESC", sql)
        self.assertIn("LIMIT :limit OFFSET :offset", sql)
        self.assertEqual(params, {"limit": 50, "offset": 50})

    def test_history_summary_counts_terminal_statuses(self) -> None:
        connection = FakeConnection(
            {
                "SUM(CASE WHEN status = 'approved'": [
                    {
                        "total": 73,
                        "approved": 1,
                        "rejected": 72,
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        summary = repo.price_change_history_summary()

        sql, _params = connection.calls[0]
        self.assertIn("FROM price_change_drafts", sql)
        self.assertIn("WHERE status IN ('approved', 'rejected')", sql)
        self.assertEqual(summary, {"total": 73, "approved": 1, "rejected": 72})

    def test_reset_history_deletes_terminal_rows_and_private_audit_records(self) -> None:
        connection = FakeConnection(
            {
                "COUNT(*) AS deleted_history": [
                    {"deleted_history": 2},
                ],
                "SELECT DISTINCT gmail_message_id": [
                    {"gmail_message_id": "historical-only"},
                    {"gmail_message_id": "shared-active"},
                ],
                "SELECT DISTINCT extraction_id": [
                    {"extraction_id": "ext-history"},
                ],
            }
        )
        repo = PriceChangeRepository(connection)

        result = repo.reset_price_change_history()

        calls = [sql for sql, _params in connection.calls]
        self.assertEqual(result, {"deleted_history": 2})
        self.assertTrue(any("DELETE FROM email_attachments" in sql for sql in calls))
        self.assertTrue(any("DELETE FROM email_extractions" in sql for sql in calls))
        self.assertTrue(any("DELETE FROM gmail_emails" in sql for sql in calls))
        self.assertTrue(any("DELETE FROM price_change_drafts" in sql for sql in calls))
        gmail_delete_sql = next(sql for sql in calls if sql.startswith("DELETE FROM gmail_emails"))
        self.assertIn("NOT EXISTS", gmail_delete_sql)
        self.assertIn("active_drafts", gmail_delete_sql)

    def test_approve_updates_master_prices_and_marks_approved(self) -> None:
        connection = FakeConnection(
            {
                "SELECT * FROM price_change_drafts": [
                    {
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
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        repo.approve_price_change_draft(
            "draft-1",
            s4_write_result={"status": "created_condition", "condition_record": "0000014000"},
        )

        calls = [call[0] for call in connection.calls]
        self.assertFalse(any("UPDATE materials" in sql for sql in calls))
        self.assertFalse(any("UPSERT supplier_material_prices" in sql for sql in calls))
        audit_update_sql, audit_params = next(
            call for call in connection.calls if call[0].startswith("UPDATE price_change_drafts") and "raw_agent_output_json" in call[0]
        )
        self.assertIn("raw_agent_output_json", audit_update_sql)
        self.assertIn("created_condition", str(audit_params["raw_agent_output_json"]))
        final_update_sql, params = next(
            call for call in reversed(connection.calls) if call[0].startswith("UPDATE price_change_drafts")
        )
        self.assertIn("UPDATE price_change_drafts", final_update_sql)
        self.assertEqual(params["status"], "approved")

    def test_record_s4_write_attempt_keeps_draft_active(self) -> None:
        connection = FakeConnection(
            {
                "SELECT * FROM price_change_drafts": [
                    {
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
                        "raw_agent_output_json": "{}",
                        "status": "ready_for_review",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        repo.record_s4_write_attempt(
            "draft-1",
            {"status": "service_unavailable", "message": "SAP_COM_0294 required"},
        )

        update_sql, params = next(call for call in connection.calls if call[0].startswith("UPDATE price_change_drafts"))
        self.assertIn("raw_agent_output_json", update_sql)
        self.assertIn("s4_write_attempts", str(params["raw_agent_output_json"]))
        self.assertIn("service_unavailable", str(params["raw_agent_output_json"]))
        self.assertNotIn("status = :status", update_sql)

    def test_approval_validation_requires_uom(self) -> None:
        connection = FakeConnection(
            {
                "SELECT * FROM price_change_drafts": [
                    {
                        "draft_id": "draft-1",
                        "gmail_message_id": "m1",
                        "supplier_id": "SUP001",
                        "material_code": "8510031",
                        "original_price": "2150.00",
                        "requested_new_price": "2450.00",
                        "currency": "EUR",
                        "uom": None,
                        "effective_from": "2026-04-30",
                        "validation_errors_json": "[]",
                        "status": "ready_for_review",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        with self.assertRaisesRegex(ValueError, "uom is required"):
            repo.approve_price_change_draft(
                "draft-1",
                s4_write_result={"status": "created_condition"},
            )

    def test_reject_marks_rejected_without_price_updates(self) -> None:
        connection = FakeConnection(
            {
                "SELECT * FROM price_change_drafts": [
                    {
                        "draft_id": "draft-1",
                        "gmail_message_id": "m1",
                        "supplier_id": "SUP001",
                        "material_code": "8510031",
                        "status": "needs_human_review",
                    }
                ]
            }
        )
        repo = PriceChangeRepository(connection)

        repo.reject_price_change_draft("draft-1")

        calls = [call[0] for call in connection.calls]
        self.assertFalse(any("UPDATE materials" in sql for sql in calls))
        final_update_sql, params = next(
            call for call in reversed(connection.calls) if call[0].startswith("UPDATE price_change_drafts")
        )
        self.assertIn("UPDATE price_change_drafts", final_update_sql)
        self.assertEqual(params["status"], "rejected")


    def _review_ready_connection(self, **extra_markers: list[dict[str, object]]) -> FakeConnection:
        """Return a fake connection holding one approvable draft."""
        return FakeConnection(
            {
                **extra_markers,
                "SELECT * FROM price_change_drafts": [
                    {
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
                ],
            }
        )

    def test_approve_and_reject_record_the_reviewer(self) -> None:
        for action in ("approve", "reject"):
            with self.subTest(action=action):
                connection = self._review_ready_connection()
                repo = PriceChangeRepository(connection)
                if action == "approve":
                    repo.approve_price_change_draft("draft-1", actor_id="jane.doe@example.com")
                else:
                    repo.reject_price_change_draft("draft-1", actor_id="jane.doe@example.com")
                sql, params = next(
                    call for call in reversed(connection.calls) if call[0].startswith("UPDATE price_change_drafts")
                )
                self.assertIn("reviewed_by = :reviewed_by", sql)
                self.assertEqual(params["reviewed_by"], "jane.doe@example.com")
                self.assertIsNotNone(params["reviewed_at"])

    def test_patch_records_the_editor(self) -> None:
        connection = self._review_ready_connection()
        repo = PriceChangeRepository(connection)

        repo.patch_price_change_draft("draft-1", {"explanation": "checked"}, actor_id="jane.doe@example.com")

        sql, params = next(call for call in connection.calls if call[0].startswith("UPDATE price_change_drafts"))
        self.assertIn("last_edited_by = :last_edited_by", sql)
        self.assertEqual(params["last_edited_by"], "jane.doe@example.com")

    def test_audit_columns_are_added_once_when_missing(self) -> None:
        connection = self._review_ready_connection(
            **{
                "FROM sys.tables": [{"table_name": "PRICE_CHANGE_DRAFTS"}],
                "FROM sys.table_columns": [
                    {"column_name": "DRAFT_ID", "data_type_name": "NVARCHAR"},
                    {"column_name": "REVIEWED_BY", "data_type_name": "NVARCHAR"},
                ],
            }
        )
        repo = PriceChangeRepository(connection)

        repo.reject_price_change_draft("draft-1", actor_id="jane.doe@example.com")
        repo.reject_price_change_draft("draft-1", actor_id="jane.doe@example.com")

        alters = [sql for sql, _params in connection.calls if sql.startswith("ALTER TABLE")]
        self.assertEqual(
            alters,
            [
                "ALTER TABLE price_change_drafts ADD (LAST_EDITED_BY NVARCHAR(320))",
                "ALTER TABLE price_change_drafts ADD (LAST_EDITED_AT TIMESTAMP)",
                "ALTER TABLE price_change_drafts ADD (REVIEWED_AT TIMESTAMP)",
            ],
        )

if __name__ == "__main__":
    unittest.main()
