from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


class ApiImportTests(unittest.TestCase):
    def test_app_imports_from_api_working_directory(self) -> None:
        """Verify the backend imports when launched with manifest.yaml's api path.

        Returns:
            None.
        """
        repo_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-c", "import app.main"],
            cwd=repo_root / "api",
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
