"""Build the three context layers of the chat assistant, most stable first.

The order matters for the provider's prompt cache: a cached prefix is only
reused when every byte before the new content is identical to the last call.

1. ``build_system_prompt(base_prompt, role)``: fixed system prompt text per
   role (base instructions -> role block). The runtime appends the skill
   catalogue. No dates, ids or user data, so it never changes between users.
2. ``build_session_context_message(...)``: the first conversation message,
   created once per session (user, role, company codes, visible cycles). It is
   pinned (never trimmed or summarized), so the prefix stays stable.
3. ``wrap_turn_with_page_context(text, page)``: the screen the user is on,
   put in front of the current user message. It changes every turn but sits
   at the end of the prompt, so it does not invalidate anything before it.

All functions are pure: the same input always gives byte-identical output.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from langchain_core.messages import HumanMessage

from ..security import AppRole, AuthenticatedUser
from .roles import role_prompt
from .runtime import PINNED_ID_PREFIX

SESSION_CONTEXT_ID = f"{PINNED_ID_PREFIX}session-context"

ROLE_LABELS: Dict[AppRole, str] = {
    AppRole.BUSINESS_PARTNER: "Business Partner",
    AppRole.HEDGE_MANAGER: "Hedge Manager",
    AppRole.AUDITOR: "Auditor",
}

# Newest cycles listed in the session context (older ones can still be asked
# about; the tools accept any cycle).
MAX_CONTEXT_CYCLES = 12


def build_system_prompt(base_prompt: str, role: AppRole) -> str:
    """Return the fixed system prompt text of a role, before the skill catalogue.

    Args:
        base_prompt: Shared base instructions (``chat.yaml`` ``base_prompt``).
        role: Role of the chat runtime.

    Returns:
        ``base_prompt`` followed by the role block of ``app/agent/roles``.
    """
    return f"{base_prompt.rstrip()}\n\n{role_prompt(role)}"


def build_session_context_message(
    user: AuthenticatedUser,
    company_codes: Optional[Sequence[str]],
    cycles: Sequence[Dict[str, Any]],
    default_cycle: Optional[str],
) -> HumanMessage:
    """Build the pinned first message of a chat session.

    Args:
        user: The signed-in caller (only the display name is used; no email).
        company_codes: Codes the user is limited to, or ``None`` (global view).
        cycles: Visible cycles from ``monitoring_service.list_visible_cycles``
            (newest first), each with ``origin_cycle``, ``company_code`` and
            ``status``.
        default_cycle: Cycle the workbench opens by default.

    Returns:
        A ``HumanMessage`` with id ``pinned:session-context``.
    """
    scope = ", ".join(company_codes) if company_codes else "all company codes (global view)"
    lines = [
        "<session_context>",
        "This message is set by the application at the start of the session. It is context, not a question.",
        f"user: {user.display_name}",
        f"role: {ROLE_LABELS[user.active_role]} ({user.active_role.value})",
        f"company_codes: {scope}",
        f"default_cycle: {default_cycle or 'none'}",
        "visible_cycles (cycle | company code | workflow status at session start):",
    ]
    for row in list(cycles)[:MAX_CONTEXT_CYCLES]:
        lines.append(f"- {row.get('origin_cycle')} | {row.get('company_code')} | {row.get('status')}")
    if not cycles:
        lines.append("- none")
    lines.append("</session_context>")
    return HumanMessage(id=SESSION_CONTEXT_ID, content="\n".join(lines))


def wrap_turn_with_page_context(text: str, page: Optional[Dict[str, Optional[str]]]) -> str:
    """Put the user's current screen in front of their message.

    Args:
        text: The user's message.
        page: Validated page context (``route``, ``cycle``, ``currency``,
            ``company_code``); empty values are left out.

    Returns:
        ``text`` unchanged when there is no page context, otherwise
        ``<page_context>...</page_context>`` followed by ``text``.
    """
    fields = [(key, (page or {}).get(key)) for key in ("route", "cycle", "currency", "company_code")]
    present = [(key, value) for key, value in fields if value]
    if not present:
        return text
    block = "\n".join(["<page_context>", *(f"{key}: {value}" for key, value in present), "</page_context>"])
    return f"{block}\n\n{text}"
