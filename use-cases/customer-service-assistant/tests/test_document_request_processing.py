"""Tests for the per-email pipeline: failure isolation and parallel processing.

Run:
    .venv/bin/python -m pytest tests/test_document_request_processing.py -v
"""

from __future__ import annotations

import io
import threading
import time
import unittest
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace

from api.app.document_requests.models import DocumentRequestExtraction, FetchSummary, GmailEmail
from api.app.document_requests.processing import EmailPipeline
from api.app.document_requests.settings import DocumentRequestSettings


class RecordingRepository:
    """Thread-safe fake repository recording what the pipeline stored."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.emails: set[str] = set()
        self.statuses: dict[str, str] = {}
        self.failed_drafts: list[str] = []

    def email_exists(self, gmail_message_id: str) -> bool:
        with self.lock:
            return gmail_message_id in self.emails

    def insert_gmail_email(self, email: GmailEmail) -> None:
        with self.lock:
            self.emails.add(email.gmail_message_id)

    def insert_extraction(self, **kwargs: object) -> str:
        return f"ext-{kwargs['gmail_message_id']}"

    def update_email_status(self, gmail_message_id: str, status: str, error_message: str | None = None) -> None:
        with self.lock:
            self.statuses[gmail_message_id] = status

    def insert_document_email_draft(self, proposal: object, **kwargs: object) -> str:
        with self.lock:
            self.failed_drafts.append(proposal.gmail_message_id)
        return f"failed-draft-{proposal.gmail_message_id}"


class SlowExtractor:
    """Extractor that sleeps (like an LLM call), tracks concurrency, and can fail."""

    def __init__(self, fail_ids: set[str]) -> None:
        self.fail_ids = fail_ids
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def extract(self, email: GmailEmail) -> object:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)
        with self.lock:
            self.active -= 1
        if email.gmail_message_id in self.fail_ids:
            raise RuntimeError("LLM unavailable")

        class Result:
            extraction = DocumentRequestExtraction(
                is_document_request=True, reason="r", confidence=0.9, requested_documents=[], send_all=True
            )
            raw_model_output = "{}"
            validation_errors: list[str] = []

        return Result()


class Agent:
    """Agent fake that fails for selected emails."""

    def __init__(self, fail_ids: set[str]) -> None:
        self.fail_ids = fail_ids

    def resolve_email(self, email: GmailEmail, extraction: object, extraction_id: str) -> tuple[object, str]:
        if email.gmail_message_id in self.fail_ids:
            raise RuntimeError("HANA lookup failed")

        class Proposal:
            status = "ready_for_review"

        return Proposal(), f"draft-{email.gmail_message_id}"


def make_email(message_id: str) -> GmailEmail:
    """Build a minimal email."""
    return GmailEmail(gmail_message_id=message_id, sender_email="c@example.com", subject="s", body="b")


class EmailPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = RecordingRepository()
        self.extractor = SlowExtractor(fail_ids={"llm-fail"})
        self.pipeline = EmailPipeline(
            repository_scope=lambda: nullcontext(self.repo),
            agent_factory=lambda repo: Agent(fail_ids={"agent-fail"}),
            extractor=self.extractor,
            settings=replace(DocumentRequestSettings.from_env(), fetch_max_workers=4),
        )

    def test_one_failing_email_does_not_stop_the_others(self) -> None:
        emails = [make_email(i) for i in ("ok-1", "llm-fail", "agent-fail", "ok-2")]
        summary = FetchSummary(total=4)
        progress: list[int] = []

        with redirect_stdout(io.StringIO()):
            self.pipeline.process_batch(
                emails, summary, route="/test", actor_type="batch", on_progress=lambda s: progress.append(s.fetched)
            )

        self.assertEqual(summary.fetched, 4)
        self.assertEqual(summary.agent_failed, 2)
        self.assertEqual(summary.ready_for_review, 2)
        # Two successful drafts plus one failed-review draft for the agent failure.
        self.assertEqual(summary.drafts_created, 3)
        self.assertEqual(self.repo.statuses["ok-1"], "processed")
        self.assertEqual(self.repo.statuses["llm-fail"], "agent_failed")
        self.assertEqual(self.repo.statuses["agent-fail"], "agent_failed")
        self.assertEqual(self.repo.failed_drafts, ["agent-fail"])
        self.assertEqual(sorted(progress), [1, 2, 3, 4])

    def test_already_stored_email_is_skipped(self) -> None:
        self.repo.emails.add("ok-1")
        summary = FetchSummary()

        self.pipeline.process_batch([make_email("ok-1")], summary, route="/test", actor_type="batch")

        self.assertEqual((summary.skipped_existing, summary.fetched), (1, 0))

    def test_emails_are_processed_in_parallel(self) -> None:
        summary = FetchSummary()

        self.pipeline.process_batch([make_email(f"ok-{i}") for i in range(8)], summary, route="/test", actor_type="batch")

        self.assertEqual(summary.fetched, 8)
        self.assertGreater(self.extractor.max_active, 1)
        self.assertLessEqual(self.extractor.max_active, 4)


if __name__ == "__main__":
    unittest.main()
