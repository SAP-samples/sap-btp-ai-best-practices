"""
Source-data settings: names that depend on the data provider, kept out of code.

The forecasting code works with generic names (``own_store_count_20mi``,
``master_tables.xlsx``, ...). Some raw source files use provider-specific file
names, column headers, company labels and market spellings. Those values are
configuration, not code: they live in an optional JSON file that is NOT
committed, so the code base stays free of customer-identifying names.

Lookup order for the settings file:
    1. ``SOURCE_SETTINGS_FILE`` environment variable (absolute path), else
    2. ``api/app/config/source_settings.local.json`` (git-ignored).
If no file exists, the generic defaults below apply. They match the anonymized
demo data that ships with the project (for example the company label
"Sample Retailer" in the AWARENESS_CONSIDERATION table).

See ``api/app/config/source_settings.example.json`` for the file format.

Usage:
    from app.source_settings import get_source_settings
    settings = get_source_settings()
    settings.master_tables_file          # "master_tables.xlsx" by default
    settings.awareness_company           # "Sample Retailer" by default
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# api/app/source_settings.py -> api/app/config/source_settings.local.json
DEFAULT_SETTINGS_FILE: Path = Path(__file__).resolve().parent / "config" / "source_settings.local.json"


@dataclass(frozen=True)
class SourceSettings:
    """Provider-specific names used when reading raw source files.

    Attributes:
        master_tables_file: File name of the master-tables workbook (sheets
            PROFIT_CENTER, MARKET, YOUGOV_DMA_MAP) inside the data folder.
        awareness_company: Value of the ``company`` column in the awareness
            data that identifies the retailer whose stores are forecast.
        own_store_count_column: Raw demographics column holding the number of
            the retailer's own stores within 20 miles of a store.
        budget_market_aliases: Upper-case budget ``market_city`` -> upper-case
            ``market_city`` spelling used in YOUGOV_DMA_MAP, for names that
            differ between the two sources.
        budget_dma_market_city: Budget DMA label -> ``market_city`` value of
            YOUGOV_DMA_MAP, for labels the default "text before the first
            comma" rule cannot resolve. A JSON ``null`` skips the label.
    """

    master_tables_file: str = "master_tables.xlsx"
    awareness_company: str = "Sample Retailer"
    own_store_count_column: str = "Own Store within 20 Miles"
    budget_market_aliases: Dict[str, str] = field(default_factory=dict)
    budget_dma_market_city: Dict[str, Optional[str]] = field(default_factory=dict)


def settings_file_path() -> Path:
    """Return the settings file location (env override or the default path).

    Returns:
        Path to the JSON settings file; the file may not exist.
    """
    override = os.getenv("SOURCE_SETTINGS_FILE", "").strip()
    return Path(override) if override else DEFAULT_SETTINGS_FILE


@lru_cache(maxsize=1)
def get_source_settings() -> SourceSettings:
    """Load the source settings once per process.

    Unknown keys in the JSON file are ignored with a warning; missing keys keep
    their generic defaults.

    Returns:
        SourceSettings with values from the settings file, or the defaults
        when no file exists.

    Raises:
        ValueError: if the settings file exists but is not a JSON object.
    """
    path = settings_file_path()
    if not path.is_file():
        return SourceSettings()

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")

    known = set(SourceSettings.__dataclass_fields__)
    unknown = sorted(k for k in data if k not in known and not k.startswith("_"))
    if unknown:
        logger.warning("Ignoring unknown keys in %s: %s", path.name, unknown)

    values = {k: v for k, v in data.items() if k in known}
    logger.info("Loaded source settings from %s", path.name)
    return SourceSettings(**values)
