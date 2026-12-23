"""Construct provider-aware SAP Generative AI Hub chat models."""

from __future__ import annotations

from typing import Any

from gen_ai_hub.proxy.langchain.amazon import ChatBedrockConverse
from gen_ai_hub.proxy.langchain.google_genai import ChatGoogleGenerativeAI
from gen_ai_hub.proxy.langchain.openai import ChatOpenAI as SAPChatOpenAI
from langchain_core.language_models.chat_models import BaseChatModel

from app.integrations.ai_core import get_genai_proxy_client

from .config import ModelSettings


class ResponsesCompatibleChatOpenAI(SAPChatOpenAI):
    """Remove the Chat Completions ``n`` field from Responses requests."""

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return the SAP wrapper payload with Responses-only compatibility."""

        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if self._use_responses_api(payload):
            payload.pop("n", None)
        return payload


def create_chat_model(settings: ModelSettings) -> BaseChatModel:
    """Create the configured SAP Generative AI Hub chat model.

    OpenAI Responses calls are made stateless. SAP AI Core does not keep
    response items between requests, so the agent cannot refer back to an
    earlier output item by its id. Without ``store=False``, the second model
    turn of a tool loop replays the first turn's reasoning item by id and the
    endpoint answers HTTP 404. With ``store=False`` and encrypted reasoning
    content included, each turn carries its own reasoning and needs no
    server-side lookup.

    Every wrapper receives the process-wide Gen AI Hub proxy client built from
    the AI Core service binding, so no ``AICORE_*`` environment variable or
    local SDK config file is ever consulted.

    Args:
        settings: Validated provider and model settings.

    Returns:
        LangChain-compatible SAP chat model.

    Raises:
        BindingConfigurationError: AI Core is not bound or the binding is invalid.
    """

    proxy_client = get_genai_proxy_client()

    if settings.provider == "openai":
        options: dict[str, object] = {}
        if settings.max_tokens is not None:
            options["max_completion_tokens"] = settings.max_tokens
        if settings.reasoning_effort:
            options["reasoning_effort"] = settings.reasoning_effort
        if settings.use_responses_api:
            # Never rely on server-side storage of response items (see docstring).
            options["store"] = False
            if settings.reasoning_effort:
                # Return reasoning in encrypted form so later turns can replay it.
                options["include"] = ["reasoning.encrypted_content"]
        return ResponsesCompatibleChatOpenAI(
            proxy_model_name=settings.name,
            use_responses_api=settings.use_responses_api,
            proxy_client=proxy_client,
            **options,
        )

    if settings.provider == "gemini":
        options = {}
        if settings.max_tokens is not None:
            options["max_output_tokens"] = settings.max_tokens
        return ChatGoogleGenerativeAI(
            model=settings.name, proxy_client=proxy_client, **options
        )

    options = {}
    if settings.max_tokens is not None:
        options["max_tokens"] = settings.max_tokens
    return ChatBedrockConverse(
        model_name=settings.name, proxy_client=proxy_client, **options
    )
