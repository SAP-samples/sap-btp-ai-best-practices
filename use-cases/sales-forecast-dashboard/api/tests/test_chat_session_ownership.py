"""Chat sessions and agent files are bound to the user who created them.

Covers findings F22-02434 (any caller could read, reset or delete any
session) and F22-02408 (unauthenticated download of agent-generated files).
The agent itself is replaced by a stub, so no LLM or HANA call is made.

Run:
    cd api && ../.venv/bin/python -m pytest tests/test_chat_session_ownership.py -v
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.agent.session_store import SessionNotFoundError, SessionStore
from app.routers import chatbot
from app.security import AuthenticatedUser, require_user

ALICE = AuthenticatedUser(user_id="alice@example.com")
BOB = AuthenticatedUser(user_id="bob@example.com")


class SessionStoreOwnershipTests(unittest.TestCase):
    """SessionStore never hands one user's session to another user."""

    def setUp(self) -> None:
        self.store = SessionStore(max_sessions=10, session_ttl_hours=1)
        self.store.get_or_create("s-1", owner_id=ALICE.user_id)

    def test_owner_gets_the_session_and_others_do_not(self) -> None:
        self.assertIsNotNone(self.store.get("s-1", owner_id=ALICE.user_id))
        self.assertIsNone(self.store.get("s-1", owner_id=BOB.user_id))
        with self.assertRaises(SessionNotFoundError):
            self.store.get_or_create("s-1", owner_id=BOB.user_id)

    def test_delete_and_list_are_owner_scoped(self) -> None:
        self.assertFalse(self.store.delete("s-1", owner_id=BOB.user_id))
        self.assertEqual(self.store.list_sessions(owner_id=BOB.user_id), [])
        self.assertEqual(len(self.store.list_sessions(owner_id=ALICE.user_id)), 1)
        self.assertTrue(self.store.delete("s-1", owner_id=ALICE.user_id))

    def test_file_access_follows_session_owner(self) -> None:
        self.store.get("s-1", owner_id=ALICE.user_id).attachment_files.add("chart_abc.png")
        self.assertTrue(self.store.owns_file("chart_abc.png", owner_id=ALICE.user_id))
        self.assertFalse(self.store.owns_file("chart_abc.png", owner_id=BOB.user_id))
        self.assertFalse(self.store.owns_file("other.png", owner_id=ALICE.user_id))


class ChatbotRouterOwnershipTests(unittest.TestCase):
    """The chatbot routes answer 404 for sessions and files of other users."""

    def setUp(self) -> None:
        self.store = SessionStore(max_sessions=10, session_ttl_hours=1)
        self.store_patch = patch.object(chatbot, "get_session_store", return_value=self.store)
        self.store_patch.start()
        self.app = FastAPI()
        self.app.include_router(chatbot.router, prefix="/api")
        self.client = TestClient(self.app)
        self.act_as(ALICE)

    def tearDown(self) -> None:
        self.store_patch.stop()

    def act_as(self, user: AuthenticatedUser) -> None:
        """Make every request of the test client come from ``user``."""
        self.app.dependency_overrides[require_user] = lambda: user

    def test_other_users_cannot_read_reset_delete_or_reuse_a_session(self) -> None:
        self.store.get_or_create("s-1", owner_id=ALICE.user_id)
        self.act_as(BOB)
        self.assertEqual(self.client.get("/api/chatbot/session/s-1").status_code, 404)
        self.assertEqual(self.client.get("/api/chatbot/session/s-1/history").status_code, 404)
        self.assertEqual(self.client.post("/api/chatbot/session/s-1/reset").status_code, 404)
        self.assertEqual(self.client.delete("/api/chatbot/session/s-1").status_code, 404)
        chat = self.client.post("/api/chatbot/chat", json={"message": "hi", "session_id": "s-1"})
        self.assertEqual(chat.status_code, 404)
        self.assertEqual(self.client.get("/api/chatbot/sessions").json(), [])
        # The session still exists for its owner.
        self.assertIsNotNone(self.store.get("s-1", owner_id=ALICE.user_id))

    def test_files_are_served_only_to_the_session_owner(self) -> None:
        output_dir = Path(chatbot.OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / "ownership_test_file.csv"
        file_path.write_text("a,b\n1,2\n", encoding="utf-8")
        try:
            session = self.store.get_or_create("s-2", owner_id=ALICE.user_id)
            session.attachment_files.add(file_path.name)
            self.assertEqual(self.client.get(f"/api/chatbot/files/{file_path.name}").status_code, 200)
            self.act_as(BOB)
            self.assertEqual(self.client.get(f"/api/chatbot/files/{file_path.name}").status_code, 404)
        finally:
            file_path.unlink(missing_ok=True)

    def test_files_never_listed_as_attachments_are_not_served(self) -> None:
        self.store.get_or_create("s-3", owner_id=ALICE.user_id)
        self.assertEqual(self.client.get("/api/chatbot/files/residual_stats.json").status_code, 404)


class ChatBindingErrorTests(unittest.TestCase):
    """A missing AI Core/HANA binding reaches the client as 503 with its hint."""

    def test_missing_binding_answers_503_not_a_generic_500(self) -> None:
        from app.integrations.service_bindings import BindingConfigurationError
        from app.main import app

        app.dependency_overrides[require_user] = lambda: ALICE
        self.addCleanup(app.dependency_overrides.clear)
        store = SessionStore(max_sessions=10, session_ttl_hours=1)

        def fail(_message: str):
            raise BindingConfigurationError("AI Core binding missing; run scripts/setup_local_bindings.py locally")

        with patch.object(chatbot, "get_session_store", return_value=store), patch(
            "app.agent.session_store.UserSession.run_query", side_effect=fail
        ):
            response = TestClient(app).post("/api/chatbot/chat", json={"message": "hi"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("AI Core binding missing", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
