"""Safe SQLAlchemy HANA engine factory and UTC timestamp helpers.

This module provides:

* ``create_hana_engine`` - builds a pooled HANA engine from the bound ``hana``
  service (Cloud Foundry ``VCAP_SERVICES``, or ``vcap-local.json`` on a laptop,
  see :mod:`app.integrations.service_bindings`) without ever
  string-interpolating the password.
* ``hana_connect_args`` - hdbcli connection properties with TLS and
  certificate validation always enforced.
* ``to_hana_timestamp`` - converts a tz-aware Python ``datetime`` to the naive
  UTC value expected by SAP HANA's TIMESTAMP column type.
* ``from_hana_timestamp`` - restores UTC ``tzinfo`` to a naive datetime read
  back from a HANA TIMESTAMP column.

This module is the sole production HANA engine boundary.
Credentials are never logged, and driver exceptions are never re-raised
verbatim (they could contain credential fragments in their message text).

Schema: when the binding carries ``schema``, it becomes the connection's
``currentSchema``. Without it, unqualified table names resolve to the login
user's own schema, which is where this application's tables have always lived.

Usage::

    from app.persistence.hana import create_hana_engine, to_hana_timestamp

    engine = create_hana_engine()             # reads the bound "hana" service
    engine = create_hana_engine(credentials)  # explicit HANACredentials (tests)
"""

from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Engine

from app.integrations.service_bindings import HANACredentials, get_hana_credentials


def hana_connect_args(credentials: HANACredentials) -> dict[str, object]:
    """Build hdbcli connection properties for one HANA binding.

    Args:
        credentials: Validated HANA binding credentials.

    Returns:
        Connection properties with ``encrypt`` and ``sslValidateCertificate``
        always on, plus ``currentSchema`` and ``sslTrustStore`` when the
        binding supplies ``schema`` or ``certificate``.
    """
    connect_args: dict[str, object] = {"encrypt": True, "sslValidateCertificate": True}
    if credentials.schema:
        connect_args["currentSchema"] = credentials.schema
    if credentials.certificate:
        connect_args["sslTrustStore"] = credentials.certificate
    return connect_args


def create_hana_engine(credentials: HANACredentials | None = None) -> Engine:
    """Create one pooled HANA engine from the bound HANA service.

    Uses SQLAlchemy's ``URL.create`` so the password is never interpolated
    into a connection string, and ``hide_parameters=True`` so bound SQL
    parameters never appear in error messages.

    Args:
        credentials: Optional explicit credentials (tests); defaults to the
            ``hana`` service binding.

    Returns:
        A ``sqlalchemy.engine.Engine`` configured with ``pool_pre_ping=True``.

    Raises:
        BindingConfigurationError: HANA is not bound, the binding is ambiguous
            or incomplete, or it tries to disable TLS / certificate
            validation. The message never contains credential values.
    """
    resolved = credentials or get_hana_credentials()
    url = URL.create(
        "hana",
        username=resolved.user,
        password=resolved.password,
        host=resolved.host,
        port=resolved.port,
    )
    # pool_pre_ping=True causes SQLAlchemy to emit a lightweight ping before
    # handing out a pooled connection, recycling stale connections silently.
    return create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args=hana_connect_args(resolved),
    )


def to_hana_timestamp(value: datetime) -> datetime:
    """Convert an aware datetime to a naive UTC HANA TIMESTAMP value.

    SAP HANA TIMESTAMP columns store naive datetime values.  This helper
    converts the input to UTC and strips the ``tzinfo`` so the value is
    safe for direct insertion into a TIMESTAMP column.

    Args:
        value: A timezone-aware ``datetime`` to convert.

    Returns:
        A naive ``datetime`` representing the same instant in UTC.

    Raises:
        ValueError: If ``value`` does not carry timezone information (is
            naive).  All datetimes stored by this application must be
            tz-aware at the domain layer.
    """
    if value.tzinfo is None:
        raise ValueError(
            "audit datetime must be timezone-aware; naive datetimes are ambiguous"
        )
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def from_hana_timestamp(value: datetime) -> datetime:
    """Restore UTC timezone information to a naive datetime read from HANA.

    Inverse of ``to_hana_timestamp``.  Attaches ``tzinfo=utc`` to a naive
    datetime that was read back from a HANA TIMESTAMP column and is known
    to represent a UTC instant.

    Args:
        value: A naive ``datetime`` value as returned by the HANA driver for
            a TIMESTAMP column.

    Returns:
        The same instant as a timezone-aware ``datetime`` with ``tzinfo`` set
        to ``datetime.timezone.utc``.
    """
    return value.replace(tzinfo=timezone.utc)
