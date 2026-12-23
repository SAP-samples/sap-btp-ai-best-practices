"""Common LangGraph helpers backed by SAP Generative AI Hub.

Every model is created with the shared proxy client authenticated by the
``aicore`` service binding (see :mod:`app.integrations.ai_core`).
"""

from __future__ import annotations

from typing import Literal, Optional

from ...integrations.ai_core import get_genai_proxy_client


def make_llm(
    provider: Literal["openai", "bedrock", "vertex"],
    model_name: str,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    top_p: Optional[float] = None,
):
    """Create a LangChain-compatible chat model through SAP Gen AI Hub.

    Args:
        provider: ``openai``, ``bedrock`` or ``vertex``.
        model_name: Gen AI Hub model name.
        temperature: Sampling temperature.
        max_tokens: Output token limit.
        top_p: Optional nucleus sampling value (Bedrock only).

    Returns:
        A LangChain chat model using the bound AI Core service.

    Raises:
        ValueError: Unknown provider.
    """
    proxy_client = get_genai_proxy_client()
    if provider == "openai":
        from gen_ai_hub.proxy.langchain.openai import ChatOpenAI  # type: ignore

        return ChatOpenAI(
            proxy_model_name=model_name,
            proxy_client=proxy_client,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if provider == "bedrock":
        from gen_ai_hub.proxy.langchain.amazon import ChatBedrock  # type: ignore

        return ChatBedrock(
            model_name=model_name,
            proxy_client=proxy_client,
            temperature=temperature,
            model_kwargs={
                "max_tokens": max_tokens,
                **({"top_p": top_p} if top_p is not None else {}),
            },
        )
    if provider == "vertex":
        from gen_ai_hub.proxy.langchain.google_vertexai import ChatVertexAI  # type: ignore

        return ChatVertexAI(
            model_name=model_name,
            proxy_client=proxy_client,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
    raise ValueError(f"Unknown provider: {provider}")
