from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.app.main import app


class ApiStartupTests(unittest.TestCase):
    def test_app_imports_when_started_from_api_directory(self) -> None:
        """Verify the Uvicorn import path used by local backend startup.

        Returns:
            None.
        """
        api_dir = Path(__file__).resolve().parents[1] / "api"

        result = subprocess.run(
            [sys.executable, "-c", "import app.main"],
            cwd=api_dir,
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_app_exposes_health_and_live_price_change_routes(self) -> None:
        route_paths = {route.path for route in app.routes}

        self.assertIn("/api/health", route_paths)
        self.assertIn("/api/emails/fetch-new", route_paths)
        self.assertIn("/api/price-change-drafts", route_paths)
        self.assertIn("/api/price-change-history", route_paths)
        history_methods = {
            method
            for route in app.routes
            if route.path == "/api/price-change-history"
            for method in route.methods
        }
        self.assertIn("GET", history_methods)
        self.assertIn("DELETE", history_methods)
        self.assertIn("/api/price-change-drafts/{draft_id}/approve", route_paths)
        self.assertIn("/api/price-change-drafts/{draft_id}/reject", route_paths)
        self.assertNotIn("/api/llm-demo/chat", route_paths)
        self.assertNotIn("/api/hana-demo/test", route_paths)
        self.assertNotIn("/api/price-change-demo/requests", route_paths)

    def test_health_endpoint_still_works(self) -> None:
        client = TestClient(app)

        response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")


if __name__ == "__main__":
    unittest.main()
