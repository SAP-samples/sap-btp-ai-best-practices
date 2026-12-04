"""Client-specific constants (brand codes, economic operator, BOM plant) loaded from YAML.

Keeps client names out of the code. The bundled ``client_profile.yaml`` holds FAKE values
matching the anonymized sample data; a deployment on real exports sets
``CLIENT_PROFILE_PATH`` to a private YAML file with the same structure.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import yaml

DEFAULT_PROFILE_PATH = Path(__file__).with_name("client_profile.yaml")


@dataclass(frozen=True)
class ClientProfile:
    """Validated client profile.

    Attributes:
        brand_identities: two-digit brand/division code -> (brand, division or None).
        economic_operator: constant published for F019 on every product model.
        bom_plant: plant code whose MAST rows select the generic-product BOMs.
    """

    brand_identities: Mapping[str, tuple[str, str | None]]
    economic_operator: str
    bom_plant: str


def parse_client_profile(raw: Mapping) -> ClientProfile:
    """Validate a parsed profile mapping.

    Args:
        raw: YAML content with ``brands``, ``economic_operator`` and ``bom_plant``.

    Returns:
        ClientProfile with codes normalized to two digits.

    Raises:
        ValueError: If a brand entry, the economic operator or the BOM plant is missing.
    """

    brands: dict[str, tuple[str, str | None]] = {}
    for code, entry in (raw.get("brands") or {}).items():
        brand = str((entry or {}).get("brand") or "").strip()
        if not brand:
            raise ValueError(f"Client profile brand code {code!r} needs a `brand`")
        division = (entry or {}).get("division")
        brands[str(code).zfill(2)] = (brand, str(division) if division else None)
    operator = str(raw.get("economic_operator") or "").strip()
    if not operator:
        raise ValueError("Client profile needs an `economic_operator`")
    # The plant code is quoted in YAML so codes like "0001" keep their leading zeros.
    bom_plant = str(raw.get("bom_plant") or "").strip()
    if not bom_plant:
        raise ValueError("Client profile needs a `bom_plant`")
    return ClientProfile(MappingProxyType(brands), operator, bom_plant)


@lru_cache(maxsize=1)
def load_client_profile() -> ClientProfile:
    """Load the profile from ``CLIENT_PROFILE_PATH`` or the bundled default (cached).

    Returns:
        The validated ClientProfile used by mapping and publication.
    """

    path = Path(os.getenv("CLIENT_PROFILE_PATH") or DEFAULT_PROFILE_PATH).expanduser()
    return parse_client_profile(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
