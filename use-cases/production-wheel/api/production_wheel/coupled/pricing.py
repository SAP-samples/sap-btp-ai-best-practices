"""Per-block pricing models: new block partitions under plant-rule prices.

The rule-coupled frontier keeps the per-block decomposition and coordinates the
blocks in a small master that chooses one partition (option) per block subject
to the plant-wide rule rows (for example tank capacities in lots per day).
Options produced without rules all use the same tanks, so the master would have
no feasible combination. Column generation fixes that: the master's LP prices
each rule row, and every block is asked for the partition that minimizes

    base objective (coverage numerator or J_CH) + sum_r weight_r * load_r

where ``load_r`` is the block's contribution to rule row ``r``. A high price on
the small-tank row makes partitions on larger tanks attractive.

Pricing models are built directly with ``highspy`` from arrays (no Pyomo), so a
block model is built in seconds and holds little memory. The data of every
block is prepared once in the parent process; workers inherit it through
``fork`` and receive only a block key, weights and limits.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import highspy
import numpy as np

from production_wheel.business_rules import linear_rows
from production_wheel.candidates import Candidate, CandidateMember, CandidatePool
from production_wheel.candidates.models import BlockKey
from production_wheel.optimization.solver import (
    CandidateCoefficients,
    _candidate_member_keys,
    _eligible_candidates,
    _member_key,
    strategy_candidates,
)
from production_wheel.schemas import MatrixMode, RunConfig

# Slack on the matrix-exception cap and on the exact-cover check.
_CAP_TOLERANCE = 1e-6


@dataclass(frozen=True)
class BlockPricingData:
    """Everything a worker needs to build one block's pricing model.

    Attributes:
        pool: The block's candidate library.
        candidates: Solver candidates including cycle stock variants (same
            order and content as ``BlockSolverSession`` uses).
        coefficients: KPI coefficients aligned with ``candidates``.
        index: ``candidate_hash`` -> position in ``candidates``.
        member_count: Number of modeled FINIs of the block (cover rows).
        column_start: CSC column starts of the exact-cover matrix (len n + 1).
        row_index: CSC row indexes (FINI positions) of the exact-cover matrix.
        coverage: Coverage numerator per candidate (coverage days x demand).
        j_ch: ``J_CH`` per candidate.
        matrix_exceptions: Matrix exception pairs per candidate.
        loads: Array ``(rule rows, n)``: each candidate's rule measure.
    """

    pool: CandidatePool
    candidates: tuple[Candidate, ...]
    coefficients: tuple[CandidateCoefficients, ...]
    index: Mapping[str, int]
    member_count: int
    column_start: np.ndarray
    row_index: np.ndarray
    coverage: np.ndarray
    j_ch: np.ndarray
    matrix_exceptions: np.ndarray
    loads: np.ndarray

    @property
    def block_key(self) -> BlockKey:
        """Plant/SEFI identity of the block."""
        return self.pool.block_key

    def selection_loads(self, indexes: Sequence[int]) -> np.ndarray:
        """Sum of each rule measure over the selected candidate positions."""
        if not len(indexes):
            return np.zeros(self.loads.shape[0])
        return self.loads[:, list(indexes)].sum(axis=1)


@dataclass(frozen=True)
class PricedSelection:
    """One partition returned by a pricing solve.

    Attributes:
        indexes: Selected candidate positions (an exact cover of the block).
        optimal: Whether HiGHS proved the priced objective optimal.
        relative_gap: HiGHS MIP gap of the priced objective (None if unknown).
        termination: HiGHS model status name.
    """

    indexes: tuple[int, ...]
    optimal: bool
    relative_gap: float | None
    termination: str


def prepare_block(pool: CandidatePool, members: Sequence[CandidateMember],
                  config: RunConfig) -> BlockPricingData:
    """Compute candidates, coefficients, rule loads and the cover matrix of one block.

    Args:
        pool: Block candidate library.
        members: Modeled FINIs of that block only.
        config: Frozen run configuration (rules, cycle stock policy, matrix mode).

    Returns:
        ``BlockPricingData`` whose rule rows follow ``linear_rows`` order.
    """
    ordered = tuple(sorted(members, key=_member_key))
    candidates, coefficients = strategy_candidates(_eligible_candidates((pool,), config), ordered, config)
    position = {_member_key(member): row for row, member in enumerate(ordered)}
    starts, rows = [0], []
    for candidate in candidates:
        rows.extend(sorted(position[key] for key in _candidate_member_keys(candidate)))
        starts.append(len(rows))
    rule_rows = linear_rows(candidates, ordered, config)
    loads = np.array([[row["coefficients"].get(c.candidate_hash, 0.0) for c in candidates]
                      for row in rule_rows], dtype=float).reshape(len(rule_rows), len(candidates))
    return BlockPricingData(
        pool=pool,
        candidates=candidates,
        coefficients=coefficients,
        index={c.candidate_hash: i for i, c in enumerate(candidates)},
        member_count=len(ordered),
        column_start=np.array(starts, dtype=np.int32),
        row_index=np.array(rows, dtype=np.int32),
        coverage=np.array([c.coverage_days * c.group_demand_litres for c in coefficients], dtype=float),
        j_ch=np.array([c.j_ch for c in coefficients], dtype=float),
        matrix_exceptions=np.array([c.matrix_exceptions for c in coefficients], dtype=float),
        loads=loads,
    )


def is_exact_cover(data: BlockPricingData, indexes: Sequence[int]) -> bool:
    """Whether the positions cover every FINI of the block exactly once."""
    counts = np.zeros(data.member_count, dtype=int)
    for index in indexes:
        counts[data.row_index[data.column_start[index]:data.column_start[index + 1]]] += 1
    return bool(len(indexes)) and bool(np.all(counts == 1))


def price_block(
    data: BlockPricingData,
    base: str,
    weight_sets: Sequence[Sequence[float]],
    *,
    matrix_cap: float | None,
    time_limit_seconds: float,
    mip_gap: float,
    random_seed: int,
    start: Sequence[int] = (),
) -> list[PricedSelection]:
    """Solve the block's exact cover once per weight set and return the partitions.

    Args:
        data: Prepared block data.
        base: ``"coverage"`` or ``"j_ch"``: the objective the master minimizes.
        weight_sets: One weight per rule row for each solve (the negated LP
            duals and scaled variants).
        matrix_cap: Upper bound on matrix exception pairs (keeps the
            DIAGNOSTIC-mode first tier of the block options), or None.
        time_limit_seconds: HiGHS limit for each solve.
        mip_gap: Relative MIP gap.
        random_seed: HiGHS seed (deterministic runs).
        start: A valid partition used as MIP start for every solve.

    Returns:
        One ``PricedSelection`` per weight set that produced an exact cover.
    """
    n = len(data.candidates)
    base_cost = data.coverage if base == "coverage" else data.j_ch
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("threads", 1)
    highs.setOptionValue("random_seed", int(random_seed))
    highs.setOptionValue("mip_rel_gap", float(mip_gap))
    highs.setOptionValue("time_limit", float(time_limit_seconds))
    lp = highspy.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = data.member_count
    lp.col_cost_ = base_cost
    lp.col_lower_ = np.zeros(n)
    lp.col_upper_ = np.ones(n)
    lp.row_lower_ = np.ones(data.member_count)
    lp.row_upper_ = np.ones(data.member_count)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = data.column_start
    lp.a_matrix_.index_ = data.row_index
    lp.a_matrix_.value_ = np.ones(len(data.row_index))
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n
    highs.passModel(lp)
    if matrix_cap is not None and np.any(data.matrix_exceptions):
        nonzero = np.flatnonzero(data.matrix_exceptions)
        highs.addRow(-highspy.kHighsInf, float(matrix_cap) + _CAP_TOLERANCE, len(nonzero),
                     nonzero.astype(np.int32), data.matrix_exceptions[nonzero])
    all_columns = np.arange(n, dtype=np.int32)
    results = []
    for weights in weight_sets:
        cost = base_cost + np.asarray(weights, dtype=float) @ data.loads if data.loads.size else base_cost
        highs.changeColsCost(n, all_columns, np.asarray(cost, dtype=float))
        if start:
            solution = highspy.HighsSolution()
            values = np.zeros(n)
            values[list(start)] = 1.0
            solution.col_value = values
            solution.value_valid = True
            highs.setSolution(solution)
        highs.run()
        status = highs.getModelStatus()
        info = highs.getInfo()
        if info.primal_solution_status != 2:  # 2 = feasible solution available
            continue
        values = np.asarray(highs.getSolution().col_value)
        indexes = tuple(int(i) for i in np.flatnonzero(values > 0.5))
        if not is_exact_cover(data, indexes):
            continue
        gap = float(info.mip_gap) if np.isfinite(info.mip_gap) else None
        results.append(PricedSelection(indexes, status == highspy.HighsModelStatus.kOptimal, gap,
                                       highs.modelStatusToString(status)))
    return results


# Fork-shared registry: set by ``price_blocks`` before the pool starts.
_DATA: Mapping[BlockKey, BlockPricingData] = {}


def _price_registered(block_key, base, weight_sets, matrix_cap, time_limit, mip_gap, seed, start):
    """Worker entry point: price one fork-inherited block."""
    return price_block(_DATA[block_key], base, weight_sets, matrix_cap=matrix_cap,
                       time_limit_seconds=time_limit, mip_gap=mip_gap, random_seed=seed, start=start)


def price_blocks(
    data: Mapping[BlockKey, BlockPricingData],
    requests: Sequence[tuple[BlockKey, str, Sequence[Sequence[float]], float | None, Sequence[int]]],
    *,
    time_limit_seconds: float,
    config: RunConfig,
    worker_count: int,
    on_complete: Callable[[], None] | None = None,
) -> dict[BlockKey, list[PricedSelection]]:
    """Run pricing solves for several blocks, in forked workers when possible.

    Args:
        data: Prepared data of every block.
        requests: ``(block_key, base, weight_sets, matrix_cap, start)`` per block.
        time_limit_seconds: HiGHS limit of each solve.
        config: Run configuration (MIP gap and seed).
        worker_count: Maximum parallel processes (1 = in this process).
        on_complete: Called after each block finishes.

    Returns:
        ``{block_key: [PricedSelection, ...]}``; a block whose solve raised is
        absent (the master keeps its earlier options).
    """
    limits = config.solver_limits
    results: dict[BlockKey, list[PricedSelection]] = {}
    if worker_count <= 1 or len(requests) <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        for key, base, weights, cap, start in requests:
            try:
                results[key] = price_block(data[key], base, weights, matrix_cap=cap,
                                           time_limit_seconds=time_limit_seconds, mip_gap=limits.mip_gap,
                                           random_seed=limits.random_seed, start=start)
            except Exception:  # One block failing keeps the others' columns.
                pass
            if on_complete:
                on_complete()
        return results
    global _DATA
    _DATA = data
    try:
        with ProcessPoolExecutor(max_workers=min(worker_count, len(requests)),
                                 mp_context=multiprocessing.get_context("fork")) as executor:
            futures = {executor.submit(_price_registered, key, base, weights, cap, time_limit_seconds,
                                       limits.mip_gap, limits.random_seed, tuple(start)): key
                       for key, base, weights, cap, start in requests}
            for future in as_completed(futures):
                try:
                    results[futures[future]] = future.result()
                except Exception:  # One block failing keeps the others' columns.
                    pass
                if on_complete:
                    on_complete()
    finally:
        _DATA = {}
    return results


def matrix_cap_for(data: BlockPricingData, option_indexes: Sequence[Sequence[int]],
                   config: RunConfig) -> float | None:
    """Matrix exception cap that keeps the block options' DIAGNOSTIC first tier.

    In DIAGNOSTIC mode every block option first minimizes matrix exception
    pairs; priced partitions may not use more than the best existing option.
    Other modes return None (no cap).
    """
    if config.matrix_mode is not MatrixMode.DIAGNOSTIC or not option_indexes:
        return None
    return float(min(data.matrix_exceptions[list(indexes)].sum() for indexes in option_indexes))
