"""CLI script to precompute and store AI guidance cards in SAP HANA.

Run after seeding a new dataset or closing a batch cycle so every proactive
risk-alert card opens instantaneously from ``ARCF_AI_GUIDANCE``.

Example commands:
    PYTHONPATH=api .venv/bin/python api/scripts/precompute_ai_guidance.py --cycle 2026-08
    PYTHONPATH=api .venv/bin/python api/scripts/precompute_ai_guidance.py --cycle 2026-08 --force
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
API_DIR = REPO_ROOT / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

load_dotenv(API_DIR / ".env")

from app.integrations.local_bindings import load_local_bindings  # noqa: E402

# AI Core credentials come from the binding (vcap-local.json when run locally).
load_local_bindings()

from app.db.schema import ensure_hana_ready  # noqa: E402
from app.services.ai_guidance_service import (  # noqa: E402
    close_agent_runtime,
    precompute_cycle_alerts_guidance,
)


async def _run(cycle: str, company_code: str | None, force: bool) -> int:
    ensure_hana_ready()
    try:
        results = await precompute_cycle_alerts_guidance(
            cycle=cycle,
            company_code=company_code,
            force_refresh=force,
            actor_user="cli:precompute_ai_guidance",
        )
        print(
            f"Precomputed {len(results)} AI guidance card(s) for cycle {cycle} "
            f"(force={force})."
        )
        for item in results:
            ctx = item["context"]
            status = "stored-hit" if item["from_store"] else "generated"
            print(
                f"  - {ctx['currency']} | {ctx['focus_alert_id']} | "
                f"{item['guidance']['posture']} | {status} | tools={len(item['tools_used'])}"
            )
        return 0
    finally:
        await close_agent_runtime()


def main() -> int:
    """Parse CLI arguments and run batch AI guidance precomputation."""
    parser = argparse.ArgumentParser(
        description="Precompute and persist AI alert guidance cards into SAP HANA."
    )
    parser.add_argument("--cycle", default="2026-08", help="Origin forecast cycle (YYYY-MM)")
    parser.add_argument("--company-code", default=None, help="Optional company code filter")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate even if a current card already exists in HANA.",
    )
    args = parser.parse_args()
    return asyncio.run(_run(args.cycle, args.company_code, args.force))


if __name__ == "__main__":
    raise SystemExit(main())
