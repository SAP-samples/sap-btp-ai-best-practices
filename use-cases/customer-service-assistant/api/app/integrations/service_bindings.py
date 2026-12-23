"""Read SAP BTP service credentials from Cloud Foundry service bindings.

Every credential the API uses (XSUAA, AI Core, HANA, Destination,
Connectivity) comes from the ``VCAP_SERVICES`` environment variable that Cloud
Foundry injects for each bound service instance. Nothing secret is read from
``.env`` files or ``cf set-env`` variables.

On a laptop there is no ``VCAP_SERVICES``. ``scripts/setup_local_bindings.py``
writes the same JSON structure into the gitignored ``vcap-local.json`` file at
the repository root (mode 0600). This module reads that file only outside
Cloud Foundry and never when ``APP_ENV=production``.

How a service is selected for a logical ``kind`` (``"xsuaa"``, ``"aicore"``,
``"hana"``, ``"destination"``, ``"connectivity"``), first match wins:

1. Bindings whose CF ``binding_name`` equals ``kind``.
2. User-provided services whose ``tags`` contain ``kind`` (used for HANA,
   bound as a user-provided service holding host/port/user/password/schema,
   and for the public deployment's proxy credential, tagged
   ``shipment-document-request-agent-public-proxy``; see :mod:`app.public_access`).
3. Managed services whose ``label`` equals ``kind``.

If more than one binding matches at the winning level, a
:class:`BindingConfigurationError` asks for a ``binding_name`` instead of
guessing. Error messages never contain credential values.

Example:
    >>> credentials = get_service_credentials("xsuaa")
    >>> credentials["clientid"]  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# Repository root / vcap-local.json (api/app/integrations -> repo root).
LOCAL_VCAP_PATH = Path(__file__).resolve().parents[3] / "vcap-local.json"
USER_PROVIDED_LABEL = "user-provided"


class BindingConfigurationError(ValueError):
    """A service binding is missing or malformed.

    The message is safe to log and to return to the caller: it names the
    service kind and the missing key, never a credential value.
    """


def is_production() -> bool:
    """Return True when the API runs with ``APP_ENV=production``."""
    return os.getenv("APP_ENV", "").strip().lower() == "production"


def load_local_vcap_services(path: Path | None = None) -> dict[str, Any] | None:
    """Read ``VCAP_SERVICES`` from ``vcap-local.json`` for local development.

    Args:
        path: Optional file path; defaults to ``<repo>/vcap-local.json``.

    Returns:
        The ``VCAP_SERVICES`` mapping (label -> list of bindings), or None when
        running in production or inside Cloud Foundry, when the file does not
        exist, or when its content has the wrong shape.
    """
    if is_production() or "VCAP_APPLICATION" in os.environ:
        return None
    target = path or LOCAL_VCAP_PATH
    if not target.exists():
        return None
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    if not isinstance(document, dict):
        return None
    services = document.get("VCAP_SERVICES")
    if not isinstance(services, dict) or any(
        not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries)
        for entries in services.values()
    ):
        return None
    return services


def load_vcap_services() -> dict[str, Any] | None:
    """Return the active ``VCAP_SERVICES`` mapping.

    Returns:
        Parsed ``VCAP_SERVICES`` from the environment when set, otherwise the
        local file content (see :func:`load_local_vcap_services`), or None.

    Raises:
        BindingConfigurationError: ``VCAP_SERVICES`` is set but is not a JSON
            object.
    """
    raw = os.getenv("VCAP_SERVICES")
    if raw is None:
        return load_local_vcap_services()
    if not raw.strip():
        return None
    try:
        services = json.loads(raw)
    except ValueError:
        raise BindingConfigurationError("VCAP_SERVICES is not valid JSON") from None
    if not isinstance(services, dict):
        raise BindingConfigurationError("VCAP_SERVICES must be a JSON object")
    return services


def service_entries(services: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Flatten ``VCAP_SERVICES`` into one list of binding entries.

    Args:
        services: Optional ``VCAP_SERVICES`` mapping; defaults to
            :func:`load_vcap_services`.

    Returns:
        Binding dictionaries, each guaranteed to carry a ``label`` key.
    """
    source = load_vcap_services() if services is None else services
    entries: list[dict[str, Any]] = []
    for label, instances in (source or {}).items():
        if not isinstance(instances, list):
            continue
        for entry in instances:
            if isinstance(entry, dict):
                entries.append({"label": label, **entry})
    return entries


def _has_tag(entry: dict[str, Any], tag: str) -> bool:
    tags = entry.get("tags")
    return isinstance(tags, list) and tag in tags


def select_service_entries(
    entries: list[dict[str, Any]],
    kind: str,
    instance_name: str | None = None,
) -> list[dict[str, Any]]:
    """Return the bindings that match ``kind`` at the highest matching level.

    Args:
        entries: Flattened bindings from :func:`service_entries`.
        kind: Logical service role, e.g. ``"hana"``.
        instance_name: Optional CF service instance name to narrow the result.

    Returns:
        Matching bindings (possibly empty). Callers decide how to treat several.
    """
    levels = (
        [entry for entry in entries if entry.get("binding_name") == kind],
        [
            entry
            for entry in entries
            if entry.get("label") == USER_PROVIDED_LABEL and _has_tag(entry, kind)
        ],
        [entry for entry in entries if entry.get("label") == kind],
    )
    for matches in levels:
        if instance_name:
            matches = [entry for entry in matches if entry.get("name") == instance_name]
        if matches:
            return matches
    return []


def get_service_binding(kind: str, instance_name: str | None = None) -> dict[str, Any] | None:
    """Return the single binding entry for ``kind``.

    Args:
        kind: Logical service role, e.g. ``"destination"``.
        instance_name: Optional CF service instance name to select when several
            instances of the same service are bound.

    Returns:
        The binding dictionary (``label``, ``name``, ``tags``, ``credentials``),
        or None when no binding matches.

    Raises:
        BindingConfigurationError: Several bindings match, or the credentials
            are not a JSON object.
    """
    matches = select_service_entries(service_entries(), kind, instance_name)
    if not matches:
        return None
    if len(matches) > 1:
        raise BindingConfigurationError(
            f"Multiple {kind} bindings found; bind one with binding_name '{kind}'"
        )
    if not isinstance(matches[0].get("credentials"), dict):
        raise BindingConfigurationError(f"The {kind} binding credentials must be an object")
    return matches[0]


def get_service_credentials(kind: str, instance_name: str | None = None) -> dict[str, Any] | None:
    """Return the ``credentials`` object of the binding for ``kind``.

    Args:
        kind: Logical service role, e.g. ``"xsuaa"``.
        instance_name: Optional CF service instance name.

    Returns:
        The credentials dictionary, or None when the service is not bound.

    Raises:
        BindingConfigurationError: See :func:`get_service_binding`.
    """
    binding = get_service_binding(kind, instance_name)
    return None if binding is None else binding["credentials"]


def required_value(credentials: dict[str, Any], key: str, kind: str) -> str:
    """Read a mandatory non-empty string from a credentials object.

    Args:
        credentials: Binding credentials.
        key: Credential key to read.
        kind: Service kind used in the error message.

    Returns:
        The stripped string value.

    Raises:
        BindingConfigurationError: The key is missing or empty.
    """
    value = credentials.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str) or not value.strip():
        raise BindingConfigurationError(f"The {kind} credentials are missing {key}")
    return value.strip()


def validate_service_url(value: str, kind: str, *, allow_local_http: bool = False) -> str:
    """Require a well-formed HTTPS URL without embedded credentials.

    Args:
        value: URL taken from a binding.
        kind: Service kind used in the error message.
        allow_local_http: Accept ``http://localhost`` outside production (tests).

    Returns:
        The URL without a trailing slash.

    Raises:
        BindingConfigurationError: The URL is malformed or not HTTPS.
    """
    try:
        parsed = urlparse(value)
        port = parsed.port
        if (
            not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or any(ord(char) <= 32 or ord(char) == 127 for char in value)
            or (port is not None and not 1 <= port <= 65535)
        ):
            raise ValueError
    except ValueError:
        raise BindingConfigurationError(f"Invalid {kind} service URL") from None
    local_http = (
        allow_local_http
        and not is_production()
        and parsed.hostname in ("localhost", "127.0.0.1", "::1")
        and parsed.scheme == "http"
    )
    if parsed.scheme != "https" and not local_http:
        raise BindingConfigurationError(f"{kind} service URLs must use HTTPS")
    return value.rstrip("/")


def _boolean(value: Any, key: str, kind: str) -> bool:
    """Parse a boolean credential value (JSON bool or "true"/"false")."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise BindingConfigurationError(f"The {kind} {key} setting must be true or false")


# --- AI Core ---------------------------------------------------------------


@dataclass(frozen=True)
class AICoreCredentials:
    """SAP AI Core credentials taken from the ``aicore`` binding.

    Attributes:
        base_url: AI API URL ending in ``/v2``.
        auth_url: OAuth token URL ending in ``/oauth/token``.
        client_id: OAuth client id (hidden from ``repr``).
        client_secret: OAuth client secret (hidden from ``repr``).
        resource_group: AI Core resource group (``AICORE_RESOURCE_GROUP`` env,
            not a secret; defaults to ``default``).
    """

    base_url: str
    auth_url: str
    client_id: str = field(repr=False)
    client_secret: str = field(repr=False)
    resource_group: str = "default"

    def sdk_kwargs(self) -> dict[str, str]:
        """Return explicit SDK arguments.

        Passing every value explicitly makes the SAP Gen AI Hub SDK ignore any
        ``AICORE_*`` environment variables or local config files.

        Returns:
            Keyword arguments for ``gen_ai_hub.proxy.get_proxy_client``.
        """
        return {
            "base_url": self.base_url,
            "auth_url": self.auth_url,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "resource_group": self.resource_group,
        }


def get_aicore_credentials() -> AICoreCredentials:
    """Read and validate the bound SAP AI Core service.

    Returns:
        AICoreCredentials with normalized URLs.

    Raises:
        BindingConfigurationError: AI Core is not bound or the binding is
            incomplete.
    """
    credentials = get_service_credentials("aicore")
    if credentials is None:
        raise BindingConfigurationError(
            "AI Core binding missing; run scripts/setup_local_bindings.py locally "
            "or bind the AI Core service on Cloud Foundry"
        )
    service_urls = credentials.get("serviceurls")
    if not isinstance(service_urls, dict):
        raise BindingConfigurationError("The AI Core credentials are missing serviceurls.AI_API_URL")
    base_url = validate_service_url(required_value(service_urls, "AI_API_URL", "AI Core"), "AI Core")
    auth_url = validate_service_url(required_value(credentials, "url", "AI Core"), "AI Core")
    return AICoreCredentials(
        base_url=base_url if base_url.endswith("/v2") else base_url + "/v2",
        auth_url=auth_url if auth_url.endswith("/oauth/token") else auth_url + "/oauth/token",
        client_id=required_value(credentials, "clientid", "AI Core"),
        client_secret=required_value(credentials, "clientsecret", "AI Core"),
        resource_group=(os.getenv("AICORE_RESOURCE_GROUP") or "default").strip() or "default",
    )


# --- HANA ------------------------------------------------------------------


@dataclass(frozen=True)
class HANACredentials:
    """SAP HANA SQL credentials taken from the ``hana`` binding.

    The binding is either a managed HANA/HDI service or a user-provided
    service tagged ``hana`` holding ``host``, ``port``, ``user``,
    ``password`` and an optional ``schema`` (used as ``currentSchema``).

    Attributes:
        host: SQL endpoint host.
        port: SQL port.
        user: Database user (hidden from ``repr``).
        password: Database password (hidden from ``repr``).
        schema: Optional schema for unqualified table names.
        certificate: Optional PEM trust store for TLS validation.
    """

    host: str
    port: int
    user: str = field(repr=False)
    password: str = field(repr=False)
    schema: str | None = None
    certificate: str | None = field(default=None, repr=False)


def validate_hana_credentials(credentials: dict[str, Any]) -> HANACredentials:
    """Validate HANA binding credentials without exposing their values.

    Args:
        credentials: Raw binding credentials.

    Returns:
        HANACredentials.

    Raises:
        BindingConfigurationError: Port is invalid, a value has the wrong type,
            or the binding tries to disable TLS or certificate validation.
    """
    try:
        port = int(credentials.get("port"))
        if not 1 <= port <= 65535:
            raise ValueError
    except (TypeError, ValueError):
        raise BindingConfigurationError("The HANA credentials require a valid port") from None
    for key in ("schema", "certificate"):
        if credentials.get(key) is not None and not isinstance(credentials[key], str):
            raise BindingConfigurationError(f"The HANA {key} setting must be a string")
    if not _boolean(credentials.get("encrypt", True), "encrypt", "HANA") or not _boolean(
        credentials.get("sslValidateCertificate", True), "sslValidateCertificate", "HANA"
    ):
        raise BindingConfigurationError("HANA requires TLS and certificate validation")
    return HANACredentials(
        host=required_value(credentials, "host", "HANA"),
        port=port,
        # For HDI bindings "user" is the runtime user; never use hdi_user.
        user=required_value(credentials, "user", "HANA"),
        password=required_value(credentials, "password", "HANA"),
        schema=(credentials.get("schema") or "").strip() or None,
        certificate=credentials.get("certificate") or None,
    )


def get_hana_credentials() -> HANACredentials:
    """Read and validate the bound HANA service.

    Returns:
        HANACredentials.

    Raises:
        BindingConfigurationError: HANA is not bound or the binding is invalid.
    """
    credentials = get_service_credentials("hana")
    if credentials is None:
        raise BindingConfigurationError(
            "HANA binding missing; bind a user-provided service tagged 'hana' "
            "(see README.md#service-bindings) or run scripts/setup_local_bindings.py locally"
        )
    return validate_hana_credentials(credentials)


# --- Destination -----------------------------------------------------------


@dataclass(frozen=True)
class DestinationCredentials:
    """SAP BTP Destination service credentials.

    Attributes:
        uri: Destination service REST API base URI.
        token_base_url: OAuth issuer base URL (``/oauth/token`` is appended by callers).
        client_id: OAuth client id (hidden from ``repr``).
        client_secret: OAuth client secret (hidden from ``repr``).
    """

    uri: str
    token_base_url: str
    client_id: str = field(repr=False)
    client_secret: str = field(repr=False)


def get_destination_credentials(instance_name: str | None = None) -> DestinationCredentials | None:
    """Read the bound Destination service.

    Args:
        instance_name: CF instance name to select when several are bound
            (``DESTINATION_SERVICE_NAME``).

    Returns:
        DestinationCredentials, or None when no Destination service is bound.

    Raises:
        BindingConfigurationError: The binding is incomplete or ambiguous.
    """
    credentials = get_service_credentials("destination", instance_name)
    if credentials is None and instance_name:
        # A single binding with another instance name is still unambiguous.
        credentials = get_service_credentials("destination")
    if credentials is None:
        return None
    return DestinationCredentials(
        uri=validate_service_url(required_value(credentials, "uri", "Destination"), "Destination", allow_local_http=True),
        token_base_url=validate_service_url(
            required_value(credentials, "url", "Destination"), "Destination", allow_local_http=True
        ),
        client_id=required_value(credentials, "clientid", "Destination"),
        client_secret=required_value(credentials, "clientsecret", "Destination"),
    )


# --- Connectivity ----------------------------------------------------------


def _first_value(credentials: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = credentials.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


@dataclass(frozen=True)
class ConnectivityCredentials:
    """SAP BTP Connectivity service credentials (on-premise proxy).

    The proxy host is only reachable from inside Cloud Foundry.

    Attributes:
        proxy_host: On-premise proxy host.
        proxy_port: On-premise HTTP proxy port.
        token_base_url: OAuth issuer base URL.
        client_id: OAuth client id (hidden from ``repr``).
        client_secret: OAuth client secret (hidden from ``repr``).
    """

    proxy_host: str
    proxy_port: str
    token_base_url: str
    client_id: str = field(repr=False)
    client_secret: str = field(repr=False)


def get_connectivity_credentials() -> ConnectivityCredentials | None:
    """Read the bound Connectivity service.

    Key names differ slightly between service versions, so several are tried
    (``onpremise_proxy_host``, ``onpremise_proxy_http_port`` /
    ``onpremise_proxy_port``, ``token_service_url`` / ``url``).

    Returns:
        ConnectivityCredentials, or None when Connectivity is not bound.

    Raises:
        BindingConfigurationError: The binding is incomplete or ambiguous.
    """
    credentials = get_service_credentials("connectivity")
    if credentials is None:
        return None
    proxy_host = _first_value(credentials, ("onpremise_proxy_host", "connectivity_proxy_host"))
    proxy_port = _first_value(
        credentials, ("onpremise_proxy_http_port", "onpremise_proxy_port", "connectivity_proxy_port")
    )
    token_url = _first_value(credentials, ("token_service_url", "url"))
    if not proxy_host or not proxy_port or not token_url:
        raise BindingConfigurationError(
            "The Connectivity credentials are missing the proxy host, proxy port or token URL"
        )
    return ConnectivityCredentials(
        proxy_host=proxy_host,
        proxy_port=proxy_port,
        token_base_url=validate_service_url(token_url, "Connectivity", allow_local_http=True),
        client_id=required_value(credentials, "clientid", "Connectivity"),
        client_secret=required_value(credentials, "clientsecret", "Connectivity"),
    )
