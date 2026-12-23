"""SAP HANA engine and transactional connections for the API.

Credentials come only from the bound ``hana`` service (Cloud Foundry
``VCAP_SERVICES``, or ``vcap-local.json`` on a laptop), see
:mod:`app.integrations.service_bindings`. The binding is a managed HANA/HDI service or a
user-provided service (tag ``hana``) holding ``host``, ``port``, ``user``, ``password`` and an
optional ``schema``. TLS with certificate validation is always on.

Example:
    >>> with hana_connection(get_hana_engine()) as connection:  # doctest: +SKIP
    ...     connection.execute(text("SELECT 1 FROM DUMMY"))
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import URL, create_engine
from sqlalchemy.engine import Connection, Engine

from .service_bindings import HANACredentials, get_hana_credentials


def hana_connect_args(credentials: HANACredentials) -> dict[str, object]:
    """Build hdbcli connection properties for a HANA binding.

    ``currentSchema`` comes from the binding's optional ``schema`` value, so
    unqualified table names resolve to that schema instead of the login user's
    own one (this replaces the former ``HANA_SCHEMA`` environment variable).

    Args:
        credentials: Validated HANA binding credentials.

    Returns:
        Connection properties with TLS and certificate validation enforced.
    """
    connect_args: dict[str, object] = {"encrypt": True, "sslValidateCertificate": True}
    if credentials.schema:
        connect_args["currentSchema"] = credentials.schema
    if credentials.certificate:
        connect_args["sslTrustStore"] = credentials.certificate
    return connect_args


def create_hana_engine(credentials: HANACredentials | None = None) -> Engine:
    """Create a SQLAlchemy engine for SAP HANA.

    Args:
        credentials: Optional credentials; defaults to the bound ``hana`` service.

    Returns:
        A SQLAlchemy Engine bound to SAP HANA.

    Raises:
        BindingConfigurationError: HANA is not bound or the binding is invalid.
    """
    resolved = credentials or get_hana_credentials()
    import sqlalchemy_hana  # noqa: F401  (registers the "hana" dialect)

    return create_engine(
        # URL.create escapes the user and password safely.
        URL.create(
            "hana",
            username=resolved.user,
            password=resolved.password,
            host=resolved.host,
            port=resolved.port,
        ),
        echo=False,
        future=True,
        hide_parameters=True,
        pool_pre_ping=True,
        connect_args=hana_connect_args(resolved),
    )


@lru_cache(maxsize=1)
def get_hana_engine() -> Engine:
    """Return the process-wide HANA engine (one connection pool per process).

    Returns:
        Cached SQLAlchemy Engine built by :func:`create_hana_engine`.
    """
    return create_hana_engine()


@contextmanager
def hana_connection(engine: Engine) -> Iterator[Connection]:
    """Yield a transactional HANA connection that commits on success and rolls back on error.

    Args:
        engine: Engine returned by `create_hana_engine` or `get_hana_engine`.

    Yields:
        An active SQLAlchemy connection inside a transaction.
    """
    with engine.begin() as connection:
        yield connection
