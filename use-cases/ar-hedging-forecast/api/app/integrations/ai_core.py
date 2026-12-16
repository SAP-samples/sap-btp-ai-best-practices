"""SAP Gen AI Hub proxy client built from the AI Core service binding.

Every LangChain model wrapper from ``gen_ai_hub`` accepts a ``proxy_client``.
Passing the client created here makes all model calls use the bound AI Core
credentials instead of the SDK's implicit lookup of ``AICORE_*`` environment
variables or ``~/.aicore/config.json``.
"""

from __future__ import annotations

from functools import lru_cache

from gen_ai_hub.proxy.core import get_proxy_client

from .service_bindings import BindingConfigurationError, get_aicore_credentials


@lru_cache(maxsize=1)
def get_ai_proxy_client():
    """Return the process-wide Gen AI Hub proxy client.

    Returns:
        A ``gen_ai_hub`` proxy client configured with the binding credentials.

    Raises:
        BindingConfigurationError: If no valid AI Core binding is available or
            the SDK rejects its values.
    """
    credentials = get_aicore_credentials()
    try:
        return get_proxy_client("gen-ai-hub", **credentials.sdk_kwargs())
    except (ValueError, KeyError):
        raise BindingConfigurationError(
            "Unable to initialize the Gen AI Hub client from the AI Core binding"
        ) from None


def reset_ai_proxy_client() -> None:
    """Drop the cached proxy client (tests, or after the bindings changed)."""
    get_ai_proxy_client.cache_clear()
