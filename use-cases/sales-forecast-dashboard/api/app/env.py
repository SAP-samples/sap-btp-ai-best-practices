"""
Single entry point for loading local environment variables.

The API reads its configuration (HANA credentials, AI Core credentials, API
key, ...) from environment variables. During local development those values
live in exactly one file: ``sales-forecast-dashboard/api/.env``.

Why an explicit path:
    ``load_dotenv()`` without arguments searches for the *first* ``.env`` file
    it finds, and where it starts searching depends on how the process was
    launched (the caller's folder for normal runs, the current working
    directory for ``uvicorn --reload`` workers, REPLs and debuggers). That made
    local runs and Cloud Foundry runs pick different files. Pointing at one
    fixed path removes that ambiguity.

On Cloud Foundry:
    ``api/.cfignore`` excludes ``.env``, so the file is not uploaded and
    ``load_app_env()`` is a no-op. The values come from the ``env`` block of
    ``manifest.yaml``, which ``deploy.sh`` fills from ``api/.env``.

Usage:
    from app.env import load_app_env
    load_app_env()
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

# api/app/env.py -> parents[0] = api/app, parents[1] = api
API_DIR: Path = Path(__file__).resolve().parents[1]

# The only .env file the application reads.
ENV_FILE: Path = API_DIR / ".env"


def load_app_env() -> bool:
    """
    Load variables from ``api/.env`` into ``os.environ``.

    Variables that are already set in the process environment are NOT
    overwritten (``override=False``). This keeps Cloud Foundry / shell values
    authoritative over the local file.

    Safe to call several times; later calls do not change values that an
    earlier call already set.

    Returns:
        bool: True if ``api/.env`` exists and was read, False if the file is
        absent (the normal case on Cloud Foundry).
    """
    if not ENV_FILE.is_file():
        return False
    return load_dotenv(dotenv_path=ENV_FILE, override=False)
