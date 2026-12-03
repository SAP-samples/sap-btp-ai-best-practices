"""Portfolio master over block options with plant-wide rule rows.

Each block contributes one option (an exact-cover partition). The master picks
one option per block so that every plant rule row stays within its bounds:

    sum_o load_r(o) x_o in [lower_r, upper_r]   for every rule row r
    sum_{o in block b} x_o = 1                   for every block b

Two solves are offered:

- ``solve_master_lp``: the LP relaxation with penalized slack on the rule rows
  (always solvable). Its row duals are the prices used by column generation.
- ``solve_master``: the integer master. It minimizes the coverage numerator
  (optionally under a ``J_CH`` epsilon) and then ``J_CH`` with coverage locked,
  the same lexicographic order as the unconstrained portfolio master. It
  returns the ``_GreenfieldMasterResult`` the frontier converts into points.

Both are built directly with ``highspy``: the master has at most a few thousand
columns, and direct access gives the duals without extra layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import highspy
import numpy as np

from production_wheel.pareto import GreenfieldBlockOption, _GreenfieldMasterResult

_TOLERANCE = 1e-7
_PROOF_GAP_TOLERANCE = 1e-9


@dataclass(frozen=True)
class RuleRow:
    """One plant rule row: identity and bounds (None = unbounded on that side)."""

    rule_id: str
    lower: float | None
    upper: float | None


@dataclass(frozen=True)
class MasterPrices:
    """LP master outcome used to price new block options.

    Attributes:
        objective: LP objective including slack penalties.
        slack: Total slack on the rule rows (0 when the options can meet the rules).
        rule_duals: One dual per rule row (HiGHS sign: reduced cost = c - A^T y).
        block_duals: ``{block_key: dual of its one-option row}``.
        row_slacks: Per-rule-row slack (excess above upper + shortfall below lower).
        row_loads: Per-rule-row achieved LP load across the selected block options.
    """

    objective: float
    slack: float
    rule_duals: np.ndarray
    block_duals: dict
    row_slacks: np.ndarray | None = None
    row_loads: np.ndarray | None = None


def _options_by_block(options: Sequence[GreenfieldBlockOption]):
    """Block keys in sorted order and the option positions of each block."""
    blocks = sorted({option.block_key for option in options})
    positions = {block: [i for i, o in enumerate(options) if o.block_key == block] for block in blocks}
    return blocks, positions


def _highs(time_limit_seconds: float | None, mip_gap: float, random_seed: int) -> highspy.Highs:
    """Quiet single-thread HiGHS instance with the run's limits."""
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("threads", 1)
    highs.setOptionValue("random_seed", int(random_seed))
    highs.setOptionValue("mip_rel_gap", float(mip_gap))
    if time_limit_seconds is not None:
        highs.setOptionValue("time_limit", float(time_limit_seconds))
    return highs


def _add_rows(highs, options, loads, rows, blocks, positions, column_offset=0):
    """Add one-option-per-block rows, then one row per rule (returns their row numbers)."""
    inf = highspy.kHighsInf
    for block in blocks:
        index = np.array(positions[block], dtype=np.int32) + column_offset
        highs.addRow(1.0, 1.0, len(index), index, np.ones(len(index)))
    rule_row_numbers = []
    for r, row in enumerate(rows):
        values = loads[:, r]
        nonzero = np.flatnonzero(values)
        rule_row_numbers.append(highs.getNumRow())
        highs.addRow(-inf if row.lower is None else float(row.lower),
                     inf if row.upper is None else float(row.upper),
                     len(nonzero), nonzero.astype(np.int32) + column_offset, values[nonzero])
    return rule_row_numbers


def option_objective(options: Sequence[GreenfieldBlockOption], kind: str) -> np.ndarray:
    """Coverage numerator or ``J_CH`` of every option."""
    return np.array([o.coverage_numerator if kind == "coverage" else o.j_ch for o in options], dtype=float)


def slack_penalty(options: Sequence[GreenfieldBlockOption], loads: np.ndarray, kind: str) -> float:
    """Penalty per unit of rule slack, large enough that slack is a last resort.

    Switching (even fractionally) from one option of a block to another changes
    the objective by ``d_obj`` and a rule row by ``d_load``. Slack is never
    cheaper than such a switch when the penalty exceeds every ``|d_obj| /
    |d_load|`` ratio; a factor 10 keeps a margin for combined switches.
    """
    objective = option_objective(options, kind)
    blocks, positions = _options_by_block(options)
    steepest = 0.0
    for block in blocks:
        index = positions[block]
        objective_gaps = np.abs(objective[index][:, None] - objective[index][None, :])
        for r in range(loads.shape[1]):
            load_gaps = np.abs(loads[index, r][:, None] - loads[index, r][None, :])
            moving = load_gaps > 1e-12
            if moving.any():
                steepest = max(steepest, float((objective_gaps[moving] / load_gaps[moving]).max()))
    return 1.0 + 10.0 * max(steepest, float(np.abs(objective).max(initial=0.0)))


def solve_master_lp(options: Sequence[GreenfieldBlockOption], loads: np.ndarray, rows: Sequence[RuleRow],
                    kind: str, *, random_seed: int = 0) -> MasterPrices:
    """Solve the LP relaxation with slack and return the prices of every row.

    Args:
        options: Current options of every block.
        loads: Array ``(options, rule rows)`` of each option's rule loads.
        rows: Rule rows in the column order of ``loads``.
        kind: ``"coverage"`` or ``"j_ch"`` (objective of the master).
        random_seed: HiGHS seed.

    Returns:
        ``MasterPrices`` (duals follow HiGHS: reduced cost = c - A^T y).
    """
    blocks, positions = _options_by_block(options)
    penalty = slack_penalty(options, loads, kind)
    count = len(options)
    highs = _highs(None, 0.0, random_seed)
    highs.addVars(count, np.zeros(count), np.ones(count))
    highs.changeColsCost(count, np.arange(count, dtype=np.int32), option_objective(options, kind))
    rule_rows = _add_rows(highs, options, loads, rows, blocks, positions)
    # Slack columns: one that lowers and one that raises each rule row's activity.
    for row_number in rule_rows:
        base = highs.getNumCol()
        highs.addVars(2, np.zeros(2), np.full(2, highspy.kHighsInf))
        highs.changeColsCost(2, np.array([base, base + 1], dtype=np.int32), np.full(2, penalty))
        highs.changeCoeff(row_number, base, -1.0)
        highs.changeCoeff(row_number, base + 1, 1.0)
    highs.run()
    solution = highs.getSolution()
    values = np.asarray(solution.col_value)
    duals = np.asarray(solution.row_dual)
    slack_values = values[count:]
    per_row_slacks = np.array(
        [float(slack_values[2 * i] + slack_values[2 * i + 1]) for i in range(len(rule_rows))],
        dtype=float,
    )
    option_values = values[:count]
    per_row_loads = (
        np.asarray(loads, dtype=float).T @ option_values
        if len(rule_rows) and count
        else np.zeros(len(rule_rows), dtype=float)
    )
    return MasterPrices(
        objective=float(highs.getInfo().objective_function_value),
        slack=float(slack_values.sum()),
        rule_duals=np.array([duals[r] for r in rule_rows], dtype=float),
        block_duals={block: float(duals[i]) for i, block in enumerate(blocks)},
        row_slacks=per_row_slacks,
        row_loads=per_row_loads,
    )


def _run(highs) -> tuple[bool, float | None, float | None, float | None, str, np.ndarray | None]:
    """Run HiGHS and return (has solution, objective, bound, gap, status name, values)."""
    highs.run()
    info = highs.getInfo()
    status = highs.modelStatusToString(highs.getModelStatus())
    if info.primal_solution_status != 2:
        return False, None, None, None, status, None
    bound = float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else None
    gap = float(info.mip_gap) if np.isfinite(info.mip_gap) else None
    return True, float(info.objective_function_value), bound, gap, status, np.asarray(highs.getSolution().col_value)


def _proved(status: str, gap: float | None) -> bool:
    """Whether a tier is optimal within the proof tolerance (same rule as the portfolio master)."""
    return status == "Optimal" and gap is not None and gap <= _PROOF_GAP_TOLERANCE


def solve_master(options: Sequence[GreenfieldBlockOption], loads: np.ndarray, rows: Sequence[RuleRow], *,
                 epsilon_j_ch: float | None, time_limit_seconds: float, mip_gap: float,
                 random_seed: int) -> _GreenfieldMasterResult:
    """Choose one option per block: minimum coverage, then minimum ``J_CH``.

    Args:
        options: Options of every block.
        loads: Array ``(options, rule rows)``.
        rows: Rule rows.
        epsilon_j_ch: Visible ``J_CH`` cap, or None for the coverage anchor.
        time_limit_seconds: HiGHS limit of each of the two tiers.
        mip_gap: Relative MIP gap.
        random_seed: HiGHS seed.

    Returns:
        ``_GreenfieldMasterResult``; ``selected_options`` is empty when no
        combination satisfies the rules (and the epsilon) within the limit.
    """
    blocks, positions = _options_by_block(options)
    count = len(options)
    coverage = option_objective(options, "coverage")
    j_ch = option_objective(options, "j_ch")
    highs = _highs(time_limit_seconds, mip_gap, random_seed)
    highs.addVars(count, np.zeros(count), np.ones(count))
    highs.changeColsIntegrality(count, np.arange(count, dtype=np.int32),
                                np.array([highspy.HighsVarType.kInteger] * count))
    columns = np.arange(count, dtype=np.int32)
    _add_rows(highs, options, loads, rows, blocks, positions)
    if epsilon_j_ch is not None:
        nonzero = np.flatnonzero(j_ch)
        highs.addRow(-highspy.kHighsInf, epsilon_j_ch + _TOLERANCE * max(1.0, abs(epsilon_j_ch)),
                     len(nonzero), nonzero.astype(np.int32), j_ch[nonzero])
    highs.changeColsCost(count, columns, coverage)
    found, value, bound, gap, status, values = _run(highs)
    if not found:
        return _GreenfieldMasterResult((), status, False, None, None, None, None, None, None)
    primary_bound, primary_gap = bound, gap
    primary_exact = _proved(status, gap)
    final_status, final_bound, final_gap = status, bound, gap
    if primary_exact:
        nonzero = np.flatnonzero(coverage)
        highs.addRow(-highspy.kHighsInf, value + _TOLERANCE * max(1.0, abs(value)),
                     len(nonzero), nonzero.astype(np.int32), coverage[nonzero])
        highs.changeColsCost(count, columns, j_ch)
        solution = highspy.HighsSolution()
        solution.col_value = values
        solution.value_valid = True
        highs.setSolution(solution)
        found2, _, bound2, gap2, status2, values2 = _run(highs)
        if found2:
            values, final_status, final_bound, final_gap = values2, status2, bound2, gap2
    selected = tuple(options[i] for i in np.flatnonzero(values > 0.5))
    final_exact = _proved(final_status, final_gap)
    termination = ("optimal" if final_exact else
                   "gap_accepted" if final_status == "Optimal" else final_status)
    return _GreenfieldMasterResult(
        selected, termination, primary_exact and final_exact,
        sum(o.coverage_numerator for o in selected), sum(o.j_ch for o in selected),
        primary_bound, primary_gap, final_bound, final_gap)


def minimum_j_ch(options: Sequence[GreenfieldBlockOption], loads: np.ndarray, rows: Sequence[RuleRow], *,
                 time_limit_seconds: float, mip_gap: float, random_seed: int) -> float | None:
    """Lowest ``J_CH`` any rule-feasible combination of options reaches (None if none)."""
    blocks, positions = _options_by_block(options)
    count = len(options)
    highs = _highs(time_limit_seconds, mip_gap, random_seed)
    highs.addVars(count, np.zeros(count), np.ones(count))
    highs.changeColsIntegrality(count, np.arange(count, dtype=np.int32),
                                np.array([highspy.HighsVarType.kInteger] * count))
    _add_rows(highs, options, loads, rows, blocks, positions)
    highs.changeColsCost(count, np.arange(count, dtype=np.int32), option_objective(options, "j_ch"))
    found, _, _, _, _, values = _run(highs)
    if not found:
        return None
    return float(sum(options[i].j_ch for i in np.flatnonzero(values > 0.5)))
