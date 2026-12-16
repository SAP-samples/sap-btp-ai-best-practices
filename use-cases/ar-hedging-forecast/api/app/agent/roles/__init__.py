"""Per-role prompt blocks and skill allowlists of the chat assistant.

Each role has a Markdown file in this folder (``<role>.md``) with its mission,
what it may see and which actions it may propose. ``role_prompt(role)`` reads
it once; the text becomes the second block of the fixed system prompt
(base instructions -> role block -> skill catalogue).

``ROLE_SKILLS`` limits which agent skills the role's catalogue offers.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

from ...security import AppRole

_ROLES_DIR = Path(__file__).resolve().parent

# Skills offered to each role (folder names under app/agent/agent_skills).
ROLE_SKILLS: Dict[AppRole, Tuple[str, ...]] = {
    AppRole.BUSINESS_PARTNER: (
        "ar-forecast-language-guardrails",
        "bp-override-review",
        "workbench-user-guide",
    ),
    AppRole.HEDGE_MANAGER: (
        "ar-forecast-language-guardrails",
        "bp-override-review",
        "treasury-risk-diagnosis",
        "workbench-user-guide",
    ),
    AppRole.AUDITOR: (
        "ar-forecast-language-guardrails",
        "audit-evidence-review",
        "treasury-risk-diagnosis",
        "workbench-user-guide",
    ),
}


@lru_cache(maxsize=None)
def role_prompt(role: AppRole) -> str:
    """Return the prompt block of a role (read once from ``<role>.md``).

    Args:
        role: Business role of the chat runtime.

    Returns:
        The Markdown text, stripped of surrounding whitespace.
    """
    return (_ROLES_DIR / f"{role.value}.md").read_text(encoding="utf-8").strip()
