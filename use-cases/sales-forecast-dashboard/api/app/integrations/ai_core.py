"""Shared SAP Gen AI Hub clients authenticated with the bound AI Core service.

Every LLM call of the API goes through :func:`get_genai_proxy_client`. It builds
one Gen AI Hub proxy client per process from the ``aicore`` binding
(:func:`app.integrations.service_bindings.get_aicore_credentials`) and passes
every credential explicitly, so the SDK never falls back to ``AICORE_*``
environment variables or local config files.

Async code (FastAPI background jobs, long-lived providers) uses
:func:`create_async_openai_client`; LangChain wrappers (including subclasses
of ``gen_ai_hub.proxy.langchain.openai.ChatOpenAI``) take
``proxy_client=get_genai_proxy_client()``.

Example:
    >>> responses = get_openai_responses_client()  # doctest: +SKIP
    >>> responses.create(model="gpt-5.4", input="Hello")  # doctest: +SKIP
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from .service_bindings import BindingConfigurationError, get_aicore_credentials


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
    from gen_ai_hub.proxy import get_proxy_client

    credentials = get_aicore_credentials()
    try:
        return get_proxy_client("gen-ai-hub", **credentials.sdk_kwargs())
    except (ValueError, KeyError):
        raise BindingConfigurationError(
            "Unable to initialize AI Core; check the AI Core service binding"
        ) from None


@lru_cache(maxsize=1)
def get_openai_client() -> Any:
    """Return the process-wide native OpenAI client routed through Gen AI Hub.

    Returns:
        ``gen_ai_hub.proxy.native.openai.OpenAI`` bound to the AI Core proxy client.
    """
    from gen_ai_hub.proxy.native.openai import OpenAI

    return OpenAI(proxy_client=get_genai_proxy_client())


def get_openai_responses_client() -> Any:
    """Return the OpenAI Responses API resource of :func:`get_openai_client`.

    Returns:
        Responses resource exposing ``create`` and ``parse``.
    """
    return get_openai_client().responses


def create_async_openai_client(**kwargs: Any) -> Any:
    """Create a native async OpenAI client routed through SAP Gen AI Hub.

    A new client per call (each long-lived owner closes its own HTTP pool);
    all of them share the cached proxy client and its token cache. Replace
    ``AsyncOpenAI(max_retries=0)`` without ``proxy_client`` (which falls back
    to ``AICORE_*`` env vars) with ``create_async_openai_client(max_retries=0)``.

    Args:
        **kwargs: Extra ``AsyncOpenAI`` arguments such as ``max_retries``.

    Returns:
        ``gen_ai_hub.proxy.native.openai.AsyncOpenAI`` bound to the AI Core proxy client.
    """
    from gen_ai_hub.proxy.native.openai import AsyncOpenAI

    return AsyncOpenAI(proxy_client=get_genai_proxy_client(), **kwargs)
