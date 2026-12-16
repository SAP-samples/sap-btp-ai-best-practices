"""Read SAP AI Core credentials from Cloud Foundry service bindings.

When a service instance is bound to a Cloud Foundry app, the platform injects
its credentials into the ``VCAP_SERVICES`` environment variable. This module
is the single place where the API reads AI Core credentials, and it reads them
*only* from ``VCAP_SERVICES``:

* On Cloud Foundry, ``VCAP_SERVICES`` comes from the platform binding.
* Locally, ``app.integrations.local_bindings.load_local_bindings`` copies the
  gitignored ``vcap-local.json`` (written by
  ``api/scripts/setup_local_bindings.py``) into ``VCAP_SERVICES``.

There is deliberately **no** fallback to ``AICORE_CLIENT_SECRET``-style
environment variables: hand-copied secrets go stale when a key is rotated,
which is the failure this module exists to prevent.

Binding selection rules (ported from the team template):

1. *Role match*: an entry whose label is ``kind`` or ``user-provided`` and
   whose ``binding_name`` (or ``name`` when no binding name is set) equals
   ``kind``; or a user-provided entry whose tags contain ``kind``.
2. *Label match*: otherwise, the unique entry whose label equals ``kind``
   (a managed ``aicore`` instance bound by its instance name).
3. More than one candidate is a configuration error (fail closed).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

# Role / label used for SAP AI Core bindings.
AICORE_KIND = "aicore"


class BindingConfigurationError(RuntimeError):
    """A binding problem whose message is safe to show (never contains secrets)."""


def _load_vcap_services() -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """Parse ``VCAP_SERVICES`` from the environment.

    Returns:
        The parsed mapping ``{label: [binding, ...]}``, or ``None`` when the
        variable is absent or empty.

    Raises:
        BindingConfigurationError: If the variable is not a JSON object of lists.
    """
    raw = os.getenv("VCAP_SERVICES")
    if not raw:
        return None
    try:
        services = json.loads(raw)
    except json.JSONDecodeError:
        # Do not echo the raw value: it contains credentials.
        raise BindingConfigurationError("VCAP_SERVICES is not valid JSON") from None
    if not isinstance(services, dict) or not all(
        isinstance(entries, list) for entries in services.values()
    ):
        raise BindingConfigurationError("VCAP_SERVICES must map labels to lists of bindings")
    return services


def get_service_credentials(kind: str) -> Optional[Dict[str, Any]]:
    """Return the credentials of the single binding that serves ``kind``.

    Args:
        kind: Binding role and managed service label, e.g. ``"aicore"``.

    Returns:
        The binding's ``credentials`` dict, or ``None`` when no binding matches.

    Raises:
        BindingConfigurationError: If several bindings match, or the matched
            binding has no credentials object.
    """
    services = _load_vcap_services()
    if not services:
        return None

    # Flatten {label: [entry, ...]} into a list of entries carrying their label.
    entries = [
        {**entry, "label": entry.get("label") or label}
        for label, items in services.items()
        for entry in items
        if isinstance(entry, dict)
    ]

    def _role_matches(entry: Dict[str, Any]) -> bool:
        """True when the entry explicitly claims the ``kind`` role."""
        label = entry.get("label")
        if label not in (kind, "user-provided"):
            return False
        if (entry.get("binding_name") or entry.get("name")) == kind:
            return True
        tags = entry.get("tags")
        return label == "user-provided" and isinstance(tags, list) and kind in tags

    # Pass 1: explicit role; pass 2: unique managed label.
    matches = [entry for entry in entries if _role_matches(entry)]
    if not matches:
        matches = [entry for entry in entries if entry.get("label") == kind]
    if not matches:
        return None
    if len(matches) > 1:
        raise BindingConfigurationError(
            f"Multiple {kind} bindings found; bind only one, or give one the binding name '{kind}'"
        )
    credentials = matches[0].get("credentials")
    if not isinstance(credentials, dict):
        raise BindingConfigurationError(f"The {kind} binding has no credentials object")
    return credentials


def _required(credentials: Dict[str, Any], key: str, kind: str) -> str:
    """Return a non-empty string field from a credentials dict or raise."""
    value = credentials.get(key)
    if not isinstance(value, str) or not value.strip():
        raise BindingConfigurationError(f"The {kind} binding credentials are missing '{key}'")
    return value.strip()


def validate_service_url(value: str, kind: str) -> str:
    """Validate a service URL taken from a binding.

    Args:
        value: URL from the binding credentials.
        kind: Service role, used only in error messages.

    Returns:
        The URL without a trailing slash.

    Raises:
        BindingConfigurationError: If the URL is not plain HTTPS with a host,
            or carries user info, a query string or a fragment.
    """
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or any(ord(ch) < 32 for ch in value)
    ):
        raise BindingConfigurationError(f"The {kind} binding contains an invalid service URL")
    return value.rstrip("/")


@dataclass(frozen=True)
class AICoreCredentials:
    """Normalized SAP AI Core connection settings derived from a binding.

    Attributes:
        base_url: AI API URL ending in ``/v2``.
        auth_url: OAuth token endpoint ending in ``/oauth/token``.
        client_id: OAuth client id of the binding.
        client_secret: OAuth client secret (excluded from ``repr``).
        resource_group: AI Core resource group (non-secret app setting).
    """

    base_url: str
    auth_url: str
    client_id: str
    client_secret: str = field(repr=False)
    resource_group: str

    def sdk_kwargs(self) -> Dict[str, str]:
        """Return keyword arguments for ``gen_ai_hub.proxy.core.get_proxy_client``.

        Passing them explicitly stops the SDK from looking at ``AICORE_*``
        environment variables or ``~/.aicore/config.json``.
        """
        return {
            "base_url": self.base_url,
            "auth_url": self.auth_url,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "resource_group": self.resource_group,
        }


def get_aicore_credentials() -> AICoreCredentials:
    """Build ``AICoreCredentials`` from the bound AI Core service.

    Returns:
        The normalized credentials. ``resource_group`` comes from the
        non-secret ``AICORE_RESOURCE_GROUP`` setting (default ``"default"``)
        because bindings do not carry it.

    Raises:
        BindingConfigurationError: If no AI Core binding exists or it is incomplete.
    """
    credentials = get_service_credentials(AICORE_KIND)
    if credentials is None:
        raise BindingConfigurationError(
            "No AI Core binding found. On Cloud Foundry, bind the aicore service "
            "instance to the API app; locally, run "
            "'python api/scripts/setup_local_bindings.py'."
        )
    service_urls = credentials.get("serviceurls")
    if not isinstance(service_urls, dict):
        raise BindingConfigurationError("The aicore binding credentials are missing 'serviceurls'")

    base_url = validate_service_url(_required(service_urls, "AI_API_URL", AICORE_KIND), AICORE_KIND)
    auth_url = validate_service_url(_required(credentials, "url", AICORE_KIND), AICORE_KIND)
    return AICoreCredentials(
        base_url=base_url if base_url.endswith("/v2") else f"{base_url}/v2",
        auth_url=auth_url if auth_url.endswith("/oauth/token") else f"{auth_url}/oauth/token",
        client_id=_required(credentials, "clientid", AICORE_KIND),
        client_secret=_required(credentials, "clientsecret", AICORE_KIND),
        resource_group=(os.getenv("AICORE_RESOURCE_GROUP") or "default").strip() or "default",
    )


def is_aicore_bound() -> bool:
    """Return True when a usable AI Core binding is available.

    Used as a feature toggle (e.g. whether to run AI precomputation or the
    SAP-RPT model). Any binding error counts as "not bound".
    """
    try:
        get_aicore_credentials()
    except BindingConfigurationError:
        return False
    return True
