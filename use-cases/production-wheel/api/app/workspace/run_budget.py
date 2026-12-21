"""Run budget check for plant-wide rules (non-blocking draft validation warning).

Plant-wide rules couple the SEFI blocks of a plant:

- ``selection_bound`` business rules (for example lots per day per tank size)
  run the per-SEFI search and then a plant-rule price loop
  (``production_wheel.coupled``);
- a preferred filling line runs one joint model over the whole plant
  (``production_wheel.joint_frontier``).

Both paths use the time left until the run deadline, so their duration is set by
``wall_time_seconds``, not by ``per_block_total_seconds`` (a per-SEFI budget).
Measured on one customer plant (43 SEFIs, 1.59 million candidates, five tank
rules), candidate generation alone took about 22 minutes on Cloud Foundry and a
complete search needed about two hours. ``validate_draft`` adds the warning
below when a draft with such rules has a shorter wall time; the run can still be
launched and then ends with a partial result (``time_limited``) if time runs out.

Example::

    warning = plant_rule_budget_warning(compiled.config, draft["budget"])
    if warning:
        warnings.append(warning)

See ``docs/run-budget.md``.
"""

from __future__ import annotations

from typing import Any, Mapping

from production_wheel.rule_models import SelectionBound, UtilizationBalance
from production_wheel.schemas import RunConfig

from .models import ExecutionBudget

# Wall time recommended for plant-wide rules on a full plant (about 2 hours on
# Cloud Foundry, measured on one customer plant with five tank rules).
PLANT_RULE_RECOMMENDED_WALL_TIME_SECONDS = 7200
# Rule identifiers quoted in the warning before "and N more".
LISTED_RULE_IDS = 3


def plant_wide_rule_labels(config: RunConfig) -> list[str]:
    """Name the plant-wide rules of an effective run configuration.

    Args:
        config: Effective (compiled) run configuration, profile rules included.

    Returns:
        Planner-readable labels: one for the ``selection_bound`` rules (with up
        to ``LISTED_RULE_IDS`` constraint ids) and one for a preferred line.
        Empty when the configuration has no plant-wide rule.
    """
    labels = []
    bound_ids = [rule.constraint_id for rule in config.business_rules if isinstance(rule, SelectionBound)]
    if bound_ids:
        shown = ", ".join(bound_ids[:LISTED_RULE_IDS])
        more = len(bound_ids) - LISTED_RULE_IDS
        suffix = f" and {more} more" if more > 0 else ""
        labels.append(f"{len(bound_ids)} selection bound(s): {shown}{suffix}")
    balance_ids = [rule.constraint_id for rule in config.business_rules if isinstance(rule, UtilizationBalance)]
    if balance_ids:
        shown = ", ".join(balance_ids[:LISTED_RULE_IDS])
        more = len(balance_ids) - LISTED_RULE_IDS
        suffix = f" and {more} more" if more > 0 else ""
        labels.append(f"{len(balance_ids)} utilization balance rule(s): {shown}{suffix}")
    if config.preferred_line:
        labels.append(f"preferred line {config.preferred_line}")
    return labels


def plant_rule_budget_warning(config: RunConfig, budget: Mapping[str, Any] | ExecutionBudget | None) -> str | None:
    """Warn when plant-wide rules run with less than the recommended wall time.

    Args:
        config: Effective (compiled) run configuration of the draft.
        budget: The draft's execution budget (dict or ``ExecutionBudget``);
            missing fields take the ``ExecutionBudget`` defaults.

    Returns:
        One warning sentence for the Validate panel and the assistant, or None
        when there is no plant-wide rule or ``wall_time_seconds`` is at least
        ``PLANT_RULE_RECOMMENDED_WALL_TIME_SECONDS``.
    """
    labels = plant_wide_rule_labels(config)
    if not labels:
        return None
    parsed = budget if isinstance(budget, ExecutionBudget) else ExecutionBudget.model_validate(dict(budget or {}))
    wall_time = parsed.wall_time_seconds
    if wall_time >= PLANT_RULE_RECOMMENDED_WALL_TIME_SECONDS:
        return None
    return (
        f"This draft has plant-wide rules ({'; '.join(labels)}) and wall_time_seconds {wall_time}. "
        "On a full plant, plant-wide rules can need about 2 hours on Cloud Foundry; a shorter run "
        "may end with a partial result (time_limited). Set wall_time_seconds to "
        f"{PLANT_RULE_RECOMMENDED_WALL_TIME_SECONDS} for a complete search. Raising "
        "per_block_total_seconds does not help: it is the solver time per SEFI, not the run's total."
    )
