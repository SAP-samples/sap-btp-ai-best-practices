"""SAP HANA connection settings built from the bound ``hana`` service.

The API (``app.agent.hana_loader``) and the HANA admin CLIs in
``hana_tables/`` connect with ``hana_ml.ConnectionContext``. This module turns
the validated binding credentials (:func:`app.integrations.service_bindings.get_hana_credentials`)
into the keyword arguments of that constructor, so every caller connects the
same way:

* TLS is always on and the server certificate is always validated
  (``encrypt=True``, ``sslValidateCertificate=True``). The binding loader
  already refuses bindings that try to switch either off.
* ``currentSchema`` comes from the binding's optional ``schema`` value. It
  replaces the former ``HANA_SCHEMA`` environment variable; without it,
  unqualified names resolve to the login user's own schema.
* An optional PEM ``certificate`` in the binding becomes ``sslTrustStore``.

Example:
    >>> from hana_ml import ConnectionContext  # doctest: +SKIP
    >>> connection = ConnectionContext(**hana_connection_kwargs())  # doctest: +SKIP
"""

from __future__ import annotations

from typing import Any

from .service_bindings import HANACredentials, get_hana_credentials


def hana_connect_args(credentials: HANACredentials) -> dict[str, object]:
    """Build the hdbcli connection properties for a HANA binding.

    Args:
        credentials: Validated HANA binding credentials.

    Returns:
        dict: ``encrypt`` and ``sslValidateCertificate`` (always True), plus
        ``currentSchema`` when the binding has a ``schema`` and
        ``sslTrustStore`` when it has a ``certificate``.
    """
    connect_args: dict[str, object] = {"encrypt": True, "sslValidateCertificate": True}
    if credentials.schema:
        # hdbcli property name is camelCase; "current_schema" is silently ignored.
        connect_args["currentSchema"] = credentials.schema
    if credentials.certificate:
        connect_args["sslTrustStore"] = credentials.certificate
    return connect_args


def hana_schema(credentials: HANACredentials) -> str:
    """Return the schema that holds the application tables.

    HANA resolves unqualified names against the login user's own schema, whose
    name is the upper-cased user name. A ``schema`` in the binding overrides it.

    Args:
        credentials: Validated HANA binding credentials.

    Returns:
        str: The binding's ``schema``, else the upper-cased login user.
    """
    return credentials.schema or credentials.user.strip().upper()


def hana_connection_kwargs(credentials: HANACredentials | None = None) -> dict[str, Any]:
    """Build every ``hana_ml.ConnectionContext`` argument from the binding.

    Args:
        credentials: Optional credentials; defaults to the bound ``hana`` service.

    Returns:
        dict: ``address``, ``port``, ``user``, ``password`` and the properties
        of :func:`hana_connect_args`. Contains secrets: never log it.

    Raises:
        BindingConfigurationError: HANA is not bound or the binding is invalid.
    """
    resolved = credentials or get_hana_credentials()
    return {
        "address": resolved.host,
        "port": resolved.port,
        "user": resolved.user,
        "password": resolved.password,
        **hana_connect_args(resolved),
    }
