"""Regressor routes only touch files inside the regressor workspace.

Covers finding F22-02437 (caller-controlled paths allowed arbitrary file
read/write). The public showcase allows these routes for anonymous visitors
(full parity), so the confinement is what keeps them away from the rest of
the container, including the production checkpoints.

Run:
    cd api && ../.venv/bin/python -m pytest tests/test_regressor_paths.py -v
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.models.regressor import EvaluateRequest, InferRequest, TrainRequest, confine_to_workspace
from app.routers import regressor
from app.security import AuthenticatedUser, require_user


class WorkspaceConfinementTests(unittest.TestCase):
    """confine_to_workspace and the request models."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name).resolve()
        self.env = patch.dict(os.environ, {"REGRESSOR_WORKSPACE": str(self.workspace)})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_relative_paths_and_defaults_resolve_inside_the_workspace(self) -> None:
        request = InferRequest(model_b_path="input/model_b.csv")
        self.assertEqual(request.model_b_path, str(self.workspace / "input" / "model_b.csv"))
        self.assertEqual(request.checkpoint_dir, str(self.workspace / "output" / "checkpoints"))
        self.assertEqual(EvaluateRequest().output_dir, str(self.workspace / "output"))
        self.assertIsNone(EvaluateRequest().predictions_bm_path)

    def test_paths_outside_the_workspace_are_rejected(self) -> None:
        checkpoints = Path(__file__).resolve().parents[1] / "app" / "agent" / "input" / "checkpoints"
        for bad in ("../outside.csv", "/etc/passwd", str(checkpoints), "a/../../outside", "", "   "):
            with self.subTest(path=bad), self.assertRaises(ValidationError):
                TrainRequest(model_b_path=bad)

    def test_symlinks_cannot_leave_the_workspace(self) -> None:
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        (self.workspace / "link").symlink_to(outside.name, target_is_directory=True)
        with self.assertRaises(ValueError):
            confine_to_workspace("link/model_b.csv")

    def test_route_answers_422_before_running_the_pipeline(self) -> None:
        app = FastAPI()
        app.include_router(regressor.router, prefix="/api")
        app.dependency_overrides[require_user] = lambda: AuthenticatedUser(user_id="test-user")
        client = TestClient(app)
        with patch.object(regressor, "train_models") as train_models:
            response = client.post("/api/regressor/train", json={"model_b_path": "../../etc/passwd"})
        self.assertEqual(response.status_code, 422)
        train_models.assert_not_called()


if __name__ == "__main__":
    unittest.main()
