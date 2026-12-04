"""Authenticated HTTP routes for the extensible knowledge-graph agent."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.observability.llm_usage_logging import (
    extract_client_host_from_request,
    extract_user_id_from_request,
)
from app.security import get_api_key

from .models import KGAgentInvocationRequest, KGAgentInvocationResponse
from .service import (
    AgentUnavailableError,
    ContextConflictError,
    NoSafeQueryError,
)

router = APIRouter(
    prefix="/api/v1/kg-agent",
    tags=["knowledge-graph-agent"],
    dependencies=[Depends(get_api_key)],
)


def _service(request: Request) -> Any:
    """Return the lifespan-owned KG agent or a sanitized readiness error."""

    service = getattr(request.app.state, "kg_agent_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge-graph agent is not ready",
        )
    return service


@router.post("/invocations", response_model=KGAgentInvocationResponse)
async def invoke_agent(
    request: Request,
    payload: KGAgentInvocationRequest,
) -> KGAgentInvocationResponse:
    """Run a multi-step, evidence-grounded knowledge-graph invocation."""

    try:
        result = await _service(request).invoke(
            message=payload.message,
            context_id=payload.context_id,
            subject=payload.subject.model_dump() if payload.subject else None,
            evidence_view=payload.evidence_view,
            user_id=extract_user_id_from_request(request),
            client_host=extract_client_host_from_request(request),
            correlation_id=request.headers.get("x-correlation-id"),
        )
    except KeyError as error:
        identifier = payload.subject.id if payload.subject else "active release"
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent subject '{identifier}' was not found",
        ) from error
    except ContextConflictError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except NoSafeQueryError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    except AgentUnavailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge-graph agent is unavailable",
        ) from error
    return KGAgentInvocationResponse.model_validate(result)


@router.delete(
    "/contexts/{context_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_context(request: Request, context_id: UUID) -> Response:
    """Delete one conversation context idempotently."""

    try:
        await _service(request).clear_context(context_id)
    except ContextConflictError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except AgentUnavailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge-graph agent is unavailable",
        ) from error
    return Response(status_code=status.HTTP_204_NO_CONTENT)
