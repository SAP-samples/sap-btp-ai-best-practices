"""Shared SAP Gen AI Hub clients authenticated with the bound AI Core service.

Every LLM call of the API goes through :func:`get_genai_proxy_client`. It builds
one Gen AI Hub proxy client per process from the ``aicore`` binding
(:func:`app.integrations.service_bindings.get_aicore_credentials`) and passes
every credential explicitly, so the SDK never falls back to ``AICORE_*``
environment variables or local config files.

Consumers:

* :func:`create_async_openai_client` - native ``AsyncOpenAI`` client used by the
  ECN impact provider and the drawing-feasibility provider.
* ``app.ecn.assistant`` LangChain chat models receive ``proxy_client=`` from
  :func:`get_genai_proxy_client`.

Example:
    >>> client = create_async_openai_client(max_retries=0)  # doctest: +SKIP
    >>> await client.responses.create(model="gpt-5.4", input="Hello")  # doctest: +SKIP
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.integrations.service_bindings import (
    BindingConfigurationError,
    get_aicore_credentials,
)


@lru_cache(maxsize=1)
def get_genai_proxy_client() -> Any:
    """Return the process-wide Gen AI Hub proxy client.

    Returns:
        ``gen_ai_hub`` proxy client authenticated with the AI Core binding.

    Raises:
        BindingConfigurationError: AI Core is not bound, the binding is
            incomplete, or the SDK rejects it. The message never contains the
            credential values (SDK validation errors can echo them, so they are
            replaced).
    """
    # Imported lazily: importing the SDK is slow and unit tests replace clients.
    from gen_ai_hub.proxy import get_proxy_client

    credentials = get_aicore_credentials()
    try:
        return get_proxy_client("gen-ai-hub", **credentials.sdk_kwargs())
    except (ValueError, KeyError):
        raise BindingConfigurationError(
            "Unable to initialize AI Core; check the AI Core service binding"
        ) from None


def create_async_openai_client(**kwargs: Any) -> Any:
    """Create a native async OpenAI client routed through SAP Gen AI Hub.

    A new client is returned on each call (each long-lived provider owns and
    closes its own HTTP pool); all of them share the cached proxy client and
    therefore the same OAuth token cache.

    Args:
        **kwargs: Extra arguments for ``AsyncOpenAI`` such as ``max_retries``.

    Returns:
        ``gen_ai_hub.proxy.native.openai.AsyncOpenAI`` bound to the AI Core
        proxy client.

    Raises:
        BindingConfigurationError: See :func:`get_genai_proxy_client`.
    """
    from gen_ai_hub.proxy.native.openai import AsyncOpenAI

    return AsyncOpenAI(proxy_client=get_genai_proxy_client(), **kwargs)
