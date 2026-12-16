"""Load a local copy of Cloud Foundry bindings for development runs.

On Cloud Foundry the platform sets ``VCAP_SERVICES``. On a laptop there is no
platform, so ``api/scripts/setup_local_bindings.py`` writes the same structure
to ``<repo>/vcap-local.json`` (gitignored, mode 0600)::

    {"VCAP_SERVICES": {"aicore": [{"label": "aicore", "binding_name": "aicore",
                                   "credentials": {...}}]}}

``load_local_bindings()`` copies that object into ``os.environ`` so the rest
of the API reads credentials exactly as it would on Cloud Foundry.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# <repo>/vcap-local.json  (this file lives in <repo>/api/app/integrations/)
LOCAL_BINDINGS_FILE = Path(__file__).resolve().parents[3] / "vcap-local.json"


def load_local_bindings(path: Optional[Path] = None) -> bool:
    """Copy ``vcap-local.json`` into ``VCAP_SERVICES`` when running locally.

    Does nothing when:
      * ``VCAP_APPLICATION`` is set (we are running on Cloud Foundry),
      * ``APP_ENV`` is ``production``,
      * ``VCAP_SERVICES`` is already set (an explicit value always wins),
      * the file does not exist.

    Args:
        path: Optional override of the file location (used by tests).

    Returns:
        True when ``VCAP_SERVICES`` was populated from the file, else False.

    Raises:
        ValueError: If the file exists but is not a valid bindings document.
    """
    if "VCAP_APPLICATION" in os.environ:
        return False
    if os.getenv("APP_ENV", "").strip().lower() == "production":
        return False
    if os.getenv("VCAP_SERVICES"):
        return False

    file_path = path or LOCAL_BINDINGS_FILE
    if not file_path.is_file():
        return False

    try:
        document = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise ValueError(f"{file_path.name} is not valid JSON; re-run setup_local_bindings.py") from None

    services = document.get("VCAP_SERVICES") if isinstance(document, dict) else None
    if not isinstance(services, dict) or not all(
        isinstance(entries, list) and all(isinstance(e, dict) for e in entries)
        for entries in services.values()
    ):
        raise ValueError(
            f"{file_path.name} must contain a 'VCAP_SERVICES' object of binding lists; "
            "re-run setup_local_bindings.py"
        )

    os.environ["VCAP_SERVICES"] = json.dumps(services)
    logger.info("Loaded local service bindings (%s) from %s", ", ".join(sorted(services)), file_path.name)
    return True
