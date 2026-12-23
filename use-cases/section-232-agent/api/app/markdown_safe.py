"""Markdown-safe JSON responses for chat clients (finding #63, CWE-79/116).

The Joule capability renders API values (product descriptions, file names,
reasoning text) inside Markdown messages. Handlebars escapes HTML but not
Markdown, so a value such as ``[Click](https://example.invalid)`` or a ``|``
that breaks the result table would be rendered as an active link or a fake
table row. The text comes from uploaded workbooks and documents, so it is
not trusted.

A client that renders Markdown adds ``markdown_safe=true`` to the query
string. For such requests, every string value in the JSON response (keys are
left alone) is rewritten so it cannot form Markdown structure:

- ``[`` and ``]`` become ``(`` and ``)``: no links and no images.
- ``|`` becomes ``/``: no extra table cells.
- `````` ` `````` becomes ``'``: no code spans that swallow the layout.
- ``*`` and ``~`` become spaces and dashes: no emphasis or strikethrough.
- line breaks become spaces: no new headings, list items or table rows.
- ``://`` becomes ``: //``: bare URLs are not turned into clickable links.

The browser UI does not send the parameter and gets the data unchanged.

Example:
    GET /api/metal-composition/items?product_code=PC-1&markdown_safe=true
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse, Response

MARKDOWN_SAFE_PARAM = "markdown_safe"

# Single-character replacements that remove Markdown structure.
_CHARACTER_MAP = str.maketrans(
    {
        "[": "(",
        "]": ")",
        "|": "/",
        "`": "'",
        "*": " ",
        "~": "-",
        "\r": " ",
        "\n": " ",
    }
)


def markdown_safe_text(value: str) -> str:
    """Return ``value`` with Markdown-active characters neutralized.

    Input: any string. Output: the same text with the replacements listed in
    the module docstring applied.
    """
    return value.translate(_CHARACTER_MAP).replace("://", ": //")


def make_markdown_safe(payload: Any) -> Any:
    """Return a copy of a decoded JSON value with every string value made safe.

    Dict keys are kept as they are; lists and nested objects are processed
    recursively; numbers, booleans and null are returned unchanged.
    """
    if isinstance(payload, str):
        return markdown_safe_text(payload)
    if isinstance(payload, list):
        return [make_markdown_safe(item) for item in payload]
    if isinstance(payload, dict):
        return {key: make_markdown_safe(value) for key, value in payload.items()}
    return payload


async def markdown_safe_responses(request: Request, call_next) -> Response:
    """HTTP middleware: rewrite JSON responses when ``markdown_safe=true``.

    Inputs: the request and the next handler. Returns the downstream
    response, rebuilt with safe string values when the parameter is set and
    the response is JSON; otherwise the response is passed through as is.
    """
    response = await call_next(request)
    if request.query_params.get(MARKDOWN_SAFE_PARAM, "").lower() != "true":
        return response
    if not response.headers.get("content-type", "").startswith("application/json"):
        return response

    body = b"".join([chunk async for chunk in response.body_iterator])
    headers = {key: value for key, value in response.headers.items() if key.lower() != "content-length"}
    try:
        payload = json.loads(body)
    except ValueError:
        return Response(content=body, status_code=response.status_code, headers=headers)
    return JSONResponse(make_markdown_safe(payload), status_code=response.status_code, headers=headers)
