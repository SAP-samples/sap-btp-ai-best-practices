"""Portfolio master over block options with plant-wide rule rows & O(K) utilization balance.

Each block contributes one option (an exact-cover partition). The master picks
one option per block so that every plant ``SelectionBound`` row stays within its
bounds and every ``UtilizationBalance`` rule is enforced in O(K) rows:

    sum_o load_r(o) x_o in [lower_r, upper_r]        for every SelectionBound row r
    u_min_b <= sum_o load_{b,k}(o) x_o / C_{b,k} <= u_max_b   for every bucket k of balance b
    u_max_b - u_min_b <= max_spread_b (+ s_spread_b)
    u_max_b           <= max_utilization_b (+ s_peak_b)
    sum_{o in block} x_o = 1                         for every block

Three solves are offered:

- ``solve_master_lp``: LP relaxation with penalized slack on all rule & balance
  rows (always solvable). Projects the duals of both ``SelectionBound`` rows and
  ``UtilizationBalance`` bucket rows directly into one ``rule_duals`` vector
  aligned with ``loads`` columns so ``price_block`` stays a linear dot-product.
- ``solve_minimum_soft_slack``: integer master minimizing total elastic slack of
  ``enforcement == "soft"`` ``UtilizationBalance`` rules subject to all hard rules
  (lexicographic minimum-violation tier, no arbitrary blended weights).
- ``solve_master`` / ``minimum_j_ch``: integer masters enforcing all hard rules
  and the locked soft-slack ceiling while tracing the ``(coverage, J_CH)`` frontier.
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
    """One SelectionBound plant rule row: identity and bounds (None = unbounded)."""

    rule_id: str
    lower: float | None
    upper: float | None


@dataclass(frozen=True)
class BalanceSpec:
    """One O(K) UtilizationBalance rule referencing K bucket columns of ``loads``."""

    rule_id: str
    enforcement: str  # "hard" | "soft"
    bucket_row_indexes: tuple[int, ...]
    capacities: tuple[float, ...]
    max_spread: float | None
    max_utilization: float | None
    elastic_tolerance: float = 0.01


@dataclass(frozen=True)
class MasterPrices:
    """LP master outcome used to price new block options.

    Attributes:
        objective: LP objective including slack penalties.
        slack: Total HARD-rule slack (0 when the options can satisfy all hard rules).
        rule_duals: One dual per column of ``loads`` (HiGHS sign: reduced cost = c - A^T y).
        block_duals: ``{block_key: dual of its one-option row}``.
        row_slacks: Per-SelectionBound-row slack.
        row_loads: Per-SelectionBound-row achieved LP load.
        soft_slack: Total SOFT utilization-balance slack in the LP.
        balance_slacks: Per-BalanceSpec slack ``(spread_slack + peak_slack)``.
    """

    objective: float
    slack: float
    rule_duals: np.ndarray
    block_duals: dict
    row_slacks: np.ndarray | None = None
    row_loads: np.ndarray | None = None
    soft_slack: float = 0.0
    balance_slacks: tuple[tuple[str, float, float, float], ...] = ()
    exceeds_dual: float = 0.0
    exceeds_slack: float = 0.0
    fractional_blocks: tuple = ()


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
    """Add one-option-per-block rows, then one row per SelectionBound rule."""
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


def _add_balance_rows(
    highs,
    loads: np.ndarray,
    balance_specs: Sequence[BalanceSpec],
    *,
    include_hard_slack: bool = False,
    hard_penalty: float = 0.0,
    soft_penalty: float = 0.0,
    soft_slack_cap: float | None = None,
    column_offset: int = 0,
):
    """Add O(K) envelope variables (u_min, u_max) and 2K rows for each BalanceSpec.

    Returns:
        ``(bucket_row_refs, spec_meta, hard_slack_cols, soft_slack_cols)``
        where ``bucket_row_refs`` lists ``(load_col_index, capacity, row_hi, row_lo)``
        for LP dual projection.
    """
    inf = highspy.kHighsInf
    bucket_row_refs: list[tuple[int, float, int, int]] = []
    spec_meta: list[tuple[BalanceSpec, int, int, int | None, int | None]] = []
    hard_slack_cols: list[int] = []
    soft_slack_cols: list[int] = []

    for spec in balance_specs:
        u_min = highs.getNumCol()
        u_max = u_min + 1
        highs.addVars(2, np.zeros(2), np.full(2, inf))
        for load_idx, cap in zip(spec.bucket_row_indexes, spec.capacities):
            scaled = loads[:, load_idx] / float(cap)
            nz = np.flatnonzero(scaled)
            row_hi = highs.getNumRow()
            cols_hi = np.append(nz.astype(np.int32) + column_offset, np.int32(u_max))
            vals_hi = np.append(scaled[nz], -1.0)
            highs.addRow(-inf, 0.0, len(cols_hi), cols_hi, vals_hi)

            row_lo = highs.getNumRow()
            cols_lo = np.append(nz.astype(np.int32) + column_offset, np.int32(u_min))
            vals_lo = np.append(scaled[nz], -1.0)
            highs.addRow(0.0, inf, len(cols_lo), cols_lo, vals_lo)
            bucket_row_refs.append((load_idx, float(cap), row_hi, row_lo))

        is_soft = spec.enforcement == "soft"
        needs_slack = is_soft or include_hard_slack
        col_cost = soft_penalty if is_soft else hard_penalty

        spread_slack = None
        if spec.max_spread is not None:
            if needs_slack:
                spread_slack = highs.getNumCol()
                highs.addVars(1, np.zeros(1), np.array([inf]))
                if col_cost != 0.0:
                    highs.changeColsCost(1, np.array([spread_slack], dtype=np.int32), np.array([col_cost]))
                (soft_slack_cols if is_soft else hard_slack_cols).append(spread_slack)
                highs.addRow(
                    -inf,
                    float(spec.max_spread) + _TOLERANCE,
                    3,
                    np.array([u_max, u_min, spread_slack], dtype=np.int32),
                    np.array([1.0, -1.0, -1.0]),
                )
            else:
                highs.addRow(
                    -inf,
                    float(spec.max_spread) + _TOLERANCE,
                    2,
                    np.array([u_max, u_min], dtype=np.int32),
                    np.array([1.0, -1.0]),
                )

        peak_slack = None
        if spec.max_utilization is not None:
            if needs_slack:
                peak_slack = highs.getNumCol()
                highs.addVars(1, np.zeros(1), np.array([inf]))
                if col_cost != 0.0:
                    highs.changeColsCost(1, np.array([peak_slack], dtype=np.int32), np.array([col_cost]))
                (soft_slack_cols if is_soft else hard_slack_cols).append(peak_slack)
                highs.addRow(
                    -inf,
                    float(spec.max_utilization) + _TOLERANCE,
                    2,
                    np.array([u_max, peak_slack], dtype=np.int32),
                    np.array([1.0, -1.0]),
                )
            else:
                highs.addRow(
                    -inf,
                    float(spec.max_utilization) + _TOLERANCE,
                    1,
                    np.array([u_max], dtype=np.int32),
                    np.array([1.0]),
                )

        spec_meta.append((spec, u_min, u_max, spread_slack, peak_slack))

    if soft_slack_cap is not None and soft_slack_cols:
        idx = np.array(soft_slack_cols, dtype=np.int32)
        highs.addRow(-inf, float(soft_slack_cap) + _TOLERANCE, len(idx), idx, np.ones(len(idx)))

    return bucket_row_refs, spec_meta, hard_slack_cols, soft_slack_cols


def option_exceeds(options: Sequence[GreenfieldBlockOption]) -> np.ndarray:
    """Count of groups exceeding max filling RoC in each block option."""
    return np.array(
        [sum(float(item.coefficients.exceeds_filling_roc_cap) for item in o.selected) for o in options],
        dtype=float,
    )


def option_objective(options: Sequence[GreenfieldBlockOption], kind: str) -> np.ndarray:
    """Coverage numerator, ``J_CH``, exceeding-group count, or zeros (Phase-I feasibility)."""
    if kind == "feasibility":
        return np.zeros(len(options), dtype=float)
    if kind == "exceeds":
        return option_exceeds(options)
    return np.array([o.coverage_numerator if kind == "coverage" else o.j_ch for o in options], dtype=float)


def slack_penalty(options: Sequence[GreenfieldBlockOption], loads: np.ndarray, kind: str) -> float:
    """Penalty per unit of rule slack, large enough that slack is a last resort."""
    if kind == "feasibility":
        return 1.0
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


def solve_master_lp(
    options: Sequence[GreenfieldBlockOption],
    loads: np.ndarray,
    rows: Sequence[RuleRow],
    kind: str,
    *,
    balance_specs: Sequence[BalanceSpec] = (),
    random_seed: int = 0,
    exceeds_cap: float | None = None,
) -> MasterPrices:
    """Solve the LP relaxation with penalized slack and project duals to ``loads`` columns."""
    blocks, positions = _options_by_block(options)
    penalty = slack_penalty(options, loads, kind)
    # Tiered slack penalties: hard rules > filling-RoC cap > soft balance > objective.
    exceeds_penalty = 0.75 * penalty
    soft_penalty = 0.5 * penalty
    count = len(options)
    highs = _highs(None, 0.0, random_seed)
    highs.addVars(count, np.zeros(count), np.ones(count))
    highs.changeColsCost(count, np.arange(count, dtype=np.int32), option_objective(options, kind))
    rule_rows = _add_rows(highs, options, loads, rows, blocks, positions)
    # Slack columns on SelectionBound rows.
    sel_slack_cols: list[tuple[int, int]] = []
    for row_number in rule_rows:
        base = highs.getNumCol()
        highs.addVars(2, np.zeros(2), np.full(2, highspy.kHighsInf))
        highs.changeColsCost(2, np.array([base, base + 1], dtype=np.int32), np.full(2, penalty))
        highs.changeCoeff(row_number, base, -1.0)
        highs.changeCoeff(row_number, base + 1, 1.0)
        sel_slack_cols.append((base, base + 1))

    exceeds_row_num: int | None = None
    exceeds_slack_col: int | None = None
    if exceeds_cap is not None and kind != "exceeds":
        exc_vec = option_exceeds(options)
        nz_exc = np.flatnonzero(exc_vec)
        exceeds_row_num = highs.getNumRow()
        exceeds_slack_col = highs.getNumCol()
        highs.addVars(1, np.zeros(1), np.array([highspy.kHighsInf]))
        highs.changeColsCost(1, np.array([exceeds_slack_col], dtype=np.int32), np.array([exceeds_penalty]))
        cols_exc = np.append(nz_exc.astype(np.int32), np.int32(exceeds_slack_col))
        vals_exc = np.append(exc_vec[nz_exc], -1.0)
        highs.addRow(-highspy.kHighsInf, float(exceeds_cap) + _TOLERANCE, len(cols_exc), cols_exc, vals_exc)

    bucket_row_refs, spec_meta, hard_bal_cols, soft_bal_cols = _add_balance_rows(
        highs,
        loads,
        balance_specs,
        include_hard_slack=True,
        hard_penalty=penalty,
        soft_penalty=soft_penalty,
    )

    highs.run()
    solution = highs.getSolution()
    values = np.asarray(solution.col_value)
    duals = np.asarray(solution.row_dual)

    per_row_slacks = np.array(
        [float(values[lo_c] + values[hi_c]) for lo_c, hi_c in sel_slack_cols],
        dtype=float,
    )
    option_values = values[:count]
    sel_count = len(rule_rows)
    per_row_loads = (
        np.asarray(loads[:, :sel_count], dtype=float).T @ option_values
        if sel_count and count
        else np.zeros(sel_count, dtype=float)
    )

    # Project duals from SelectionBound rows AND UtilizationBalance 2K bucket rows
    # onto the unified rule_duals vector aligned with loads.shape[1].
    total_load_cols = loads.shape[1] if loads.ndim == 2 else sel_count
    projected_duals = np.zeros(total_load_cols, dtype=float)
    for r, row_num in enumerate(rule_rows):
        projected_duals[r] = float(duals[row_num])
    for load_idx, cap, row_hi, row_lo in bucket_row_refs:
        projected_duals[load_idx] += (float(duals[row_hi]) + float(duals[row_lo])) / cap

    hard_slack = float(per_row_slacks.sum()) + float(sum(values[c] for c in hard_bal_cols))
    soft_slack = float(sum(values[c] for c in soft_bal_cols))
    exc_dual = float(duals[exceeds_row_num]) if exceeds_row_num is not None else 0.0
    exc_slack = float(values[exceeds_slack_col]) if exceeds_slack_col is not None else 0.0
    bal_diags: list[tuple[str, float, float, float]] = []
    for spec, u_min, u_max, s_sp, s_pk in spec_meta:
        sp_val = float(values[s_sp]) if s_sp is not None else 0.0
        pk_val = float(values[s_pk]) if s_pk is not None else 0.0
        bal_diags.append((
            spec.rule_id,
            float(values[u_max] - values[u_min]),
            float(values[u_max]),
            sp_val + pk_val,
        ))

    fractional = tuple(
        block
        for block in blocks
        if any(1e-4 < float(option_values[i]) < 1.0 - 1e-4 for i in positions[block])
    )
    return MasterPrices(
        objective=float(highs.getInfo().objective_function_value),
        slack=hard_slack,
        rule_duals=projected_duals,
        block_duals={block: float(duals[i]) for i, block in enumerate(blocks)},
        row_slacks=per_row_slacks,
        row_loads=per_row_loads,
        soft_slack=soft_slack,
        balance_slacks=tuple(bal_diags),
        exceeds_dual=exc_dual,
        exceeds_slack=exc_slack,
        fractional_blocks=fractional,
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
    """Whether a tier is optimal within the proof tolerance."""
    return status == "Optimal" and gap is not None and gap <= _PROOF_GAP_TOLERANCE


def _add_exceeds_cap_row(highs, options: Sequence[GreenfieldBlockOption], exceeds_cap: float | None) -> None:
    """Add ``sum_o exceeds(o) * x_o <= exceeds_cap`` when Tier-0 filling-RoC cap is locked."""
    if exceeds_cap is None:
        return
    exc_vec = option_exceeds(options)
    nz = np.flatnonzero(exc_vec)
    if len(nz):
        highs.addRow(-highspy.kHighsInf, float(exceeds_cap) + 1e-6, len(nz), nz.astype(np.int32), exc_vec[nz])


def solve_minimum_exceeds(
    options: Sequence[GreenfieldBlockOption],
    loads: np.ndarray,
    rows: Sequence[RuleRow],
    balance_specs: Sequence[BalanceSpec] = (),
    *,
    time_limit_seconds: float,
    mip_gap: float,
    random_seed: int,
) -> float | None:
    """Lexicographic Tier 0: minimum achievable groups exceeding max filling RoC under hard rules."""
    exc_vec = option_exceeds(options)
    blocks, positions = _options_by_block(options)
    count = len(options)
    highs = _highs(time_limit_seconds, mip_gap, random_seed)
    highs.addVars(count, np.zeros(count), np.ones(count))
    highs.changeColsIntegrality(
        count,
        np.arange(count, dtype=np.int32),
        np.array([highspy.HighsVarType.kInteger] * count),
    )
    _add_rows(highs, options, loads, rows, blocks, positions)
    _add_balance_rows(
        highs,
        loads,
        balance_specs,
        include_hard_slack=False,
        soft_penalty=0.0,
    )
    highs.changeColsCost(count, np.arange(count, dtype=np.int32), exc_vec)
    found, value, _, _, _, _ = _run(highs)
    if not found or value is None:
        return None
    return max(0.0, float(round(value)))


def solve_minimum_soft_slack(
    options: Sequence[GreenfieldBlockOption],
    loads: np.ndarray,
    rows: Sequence[RuleRow],
    balance_specs: Sequence[BalanceSpec],
    *,
    time_limit_seconds: float,
    mip_gap: float,
    random_seed: int,
    exceeds_cap: float | None = None,
) -> float | None:
    """Lexicographic Tier 0b: minimum achievable total soft-balance slack subject to all hard rules."""
    soft_specs = [spec for spec in balance_specs if spec.enforcement == "soft"]
    if not soft_specs:
        return 0.0
    blocks, positions = _options_by_block(options)
    count = len(options)
    highs = _highs(time_limit_seconds, mip_gap, random_seed)
    highs.addVars(count, np.zeros(count), np.ones(count))
    highs.changeColsIntegrality(
        count,
        np.arange(count, dtype=np.int32),
        np.array([highspy.HighsVarType.kInteger] * count),
    )
    _add_rows(highs, options, loads, rows, blocks, positions)
    _add_exceeds_cap_row(highs, options, exceeds_cap)
    _, _, _, soft_cols = _add_balance_rows(
        highs,
        loads,
        balance_specs,
        include_hard_slack=False,
        soft_penalty=1.0,
    )
    if not soft_cols:
        return 0.0
    found, value, _, _, _, _ = _run(highs)
    if not found or value is None:
        return None
    return max(0.0, float(value))


def solve_master(
    options: Sequence[GreenfieldBlockOption],
    loads: np.ndarray,
    rows: Sequence[RuleRow],
    *,
    epsilon_j_ch: float | None,
    time_limit_seconds: float,
    mip_gap: float,
    random_seed: int,
    balance_specs: Sequence[BalanceSpec] = (),
    soft_slack_cap: float | None = None,
    exceeds_cap: float | None = None,
) -> _GreenfieldMasterResult:
    """Choose one option per block: minimum coverage, then minimum ``J_CH``."""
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
    _add_exceeds_cap_row(highs, options, exceeds_cap)
    _add_balance_rows(
        highs,
        loads,
        balance_specs,
        include_hard_slack=False,
        soft_slack_cap=soft_slack_cap,
    )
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
    selected = tuple(options[i] for i in np.flatnonzero(values[:count] > 0.5))
    final_exact = _proved(final_status, final_gap)
    termination = ("optimal" if final_exact else
                   "gap_accepted" if final_status == "Optimal" else final_status)
    return _GreenfieldMasterResult(
        selected, termination, primary_exact and final_exact,
        sum(o.coverage_numerator for o in selected), sum(o.j_ch for o in selected),
        primary_bound, primary_gap, final_bound, final_gap)


def minimum_j_ch(
    options: Sequence[GreenfieldBlockOption],
    loads: np.ndarray,
    rows: Sequence[RuleRow],
    *,
    time_limit_seconds: float,
    mip_gap: float,
    random_seed: int,
    balance_specs: Sequence[BalanceSpec] = (),
    soft_slack_cap: float | None = None,
    exceeds_cap: float | None = None,
) -> float | None:
    """Lowest ``J_CH`` any rule-feasible combination of options reaches (None if none)."""
    blocks, positions = _options_by_block(options)
    count = len(options)
    highs = _highs(time_limit_seconds, mip_gap, random_seed)
    highs.addVars(count, np.zeros(count), np.ones(count))
    highs.changeColsIntegrality(count, np.arange(count, dtype=np.int32),
                                np.array([highspy.HighsVarType.kInteger] * count))
    _add_rows(highs, options, loads, rows, blocks, positions)
    _add_exceeds_cap_row(highs, options, exceeds_cap)
    _add_balance_rows(
        highs,
        loads,
        balance_specs,
        include_hard_slack=False,
        soft_slack_cap=soft_slack_cap,
    )
    highs.changeColsCost(count, np.arange(count, dtype=np.int32), option_objective(options, "j_ch"))
    found, _, _, _, _, values = _run(highs)
    if not found:
        return None
    return float(sum(options[i].j_ch for i in np.flatnonzero(values[:count] > 0.5)))
