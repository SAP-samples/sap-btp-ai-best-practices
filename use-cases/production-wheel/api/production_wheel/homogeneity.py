"""Micro-level package volume & PCK homogeneity policy, seeding, polish, and KPIs.

Within compatible volume families (pairs marked ``Y`` in the compatibility matrix),
the optimizer can otherwise scatter identical package volumes and PCK codes across
multiple subgroups when their macro ``(coverage, J_CH)`` cost is nearly tied.

This module provides:

1. ``HomogeneityPolicy``: typed profile/run setting (``"off"`` or
   ``"bounded_secondary"`` with configurable weights and macro degradation cap).
2. ``candidate_homogeneity_penalty``: deterministic block-local mixing penalty
   ``w_vol * max(0, distinct_volumes - 1) + w_pck * max(0, distinct_pcks - 1)``.
3. ``homogeneous_seed_memberships``: deterministic pure-volume / pure-PCK subset
   seeding for restricted candidate pools so large SEFIs never prune pure groups.
4. ``polish_frontier_points``: fast per-SEFI direct-HiGHS bounded micro-polish pass
   on retained Pareto points that minimizes volume/PCK mixing while strictly
   bounding coverage and ``J_CH`` degradation to ``<= max_macro_degradation_pct``
   and preserving 100% of global plant rule loads.
5. ``homogeneity_kpis``: independent portfolio-level homogeneity metrics over
   recomputed ``GroupEvidence``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, Iterable, Literal, Mapping, Sequence

import highspy
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from production_wheel.candidates.models import BlockKey, Candidate, CandidateMember, CandidatePool, MemberKey

_TOLERANCE = 1e-7
_POLISH_TIME_LIMIT_SECONDS = 5.0


class HomogeneityPolicy(BaseModel):
    """Profile/run preference for grouping identical package volumes and PCK codes.

    Attributes:
        mode: ``"off"`` disables homogeneity seeding and polishing (legacy default);
            ``"bounded_secondary"`` seeds pure-volume/PCK candidates and runs the
            bounded per-SEFI polish pass on retained Pareto points.
        volume_weight: Penalty per extra distinct exact package volume in a subgroup.
        pck_weight: Penalty per extra distinct nonempty PCK code in a subgroup.
        max_macro_degradation_pct: Maximum allowed percentage increase in block
            demand-weighted coverage numerator and ``J_CH`` during polishing
            (also guarantees the plant-wide increase stays within the same %).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    mode: Literal["off", "bounded_secondary"] = "off"
    volume_weight: float = Field(default=1.0, ge=0.0)
    pck_weight: float = Field(default=0.35, ge=0.0)
    max_macro_degradation_pct: float = Field(default=3.0, ge=0.0, le=10.0)

    @property
    def enabled(self) -> bool:
        """Whether homogeneity seeding and polishing are active."""
        return self.mode != "off" and (self.volume_weight > 0.0 or self.pck_weight > 0.0)


def candidate_homogeneity_penalty(
    members: Sequence[CandidateMember],
    policy: HomogeneityPolicy | None = None,
) -> float:
    """Return the deterministic exact-volume and PCK mixing penalty for one group.

    Singletons and groups whose members all share one exact package volume and
    one nonempty PCK code score ``0.0``.
    """
    if len(members) <= 1:
        return 0.0
    from production_wheel.matrix import normalize_volume

    active = policy or HomogeneityPolicy(mode="bounded_secondary")
    volumes = {normalize_volume(member.package_volume) for member in members}
    pcks = {member.pck_code for member in members if member.pck_code not in (None, "")}
    extra_volumes = max(0, len(volumes) - 1)
    extra_pcks = max(0, len(pcks) - 1)
    return float(active.volume_weight * extra_volumes + active.pck_weight * extra_pcks)


def homogeneous_seed_memberships(
    members: Sequence[CandidateMember],
    cap: int,
    *,
    max_seeds_per_cluster: int = 128,
) -> dict[MemberKey, set[str]]:
    """Generate deterministic pure-(volume, PCK) and pure-volume seeds of size 4..cap.

    Sizes 1..3 are already mandatory in ``_mandatory_memberships``. For larger
    pure clusters (e.g. seven 1.0 L ``PCK_1000`` FINIs in a 46-FINI SEFI), this
    guarantees that pure clusters—both full clusters up to ``cap`` and demand-ordered
    contiguous windows—enter restricted candidate pools without exponential blow-up.
    """
    if cap < 4:
        return {}
    from production_wheel.matrix import normalize_volume

    by_vol_pck: dict[tuple, list[CandidateMember]] = defaultdict(list)
    by_vol: dict[object, list[CandidateMember]] = defaultdict(list)
    for member in members:
        vol = normalize_volume(member.package_volume)
        by_vol[vol].append(member)
        if member.pck_code not in (None, ""):
            by_vol_pck[(vol, member.pck_code)].append(member)

    seeds: dict[MemberKey, set[str]] = defaultdict(set)

    def add_cluster_seeds(cluster: list[CandidateMember], tier: str) -> None:
        if len(cluster) < 4:
            return
        # Order by descending demand (then fini_id) so high-demand and contiguous-demand
        # pure subgroups are always represented first.
        by_demand = sorted(cluster, key=lambda m: (-float(m.demand_litres), m.fini_id))
        by_id = sorted(cluster, key=lambda m: m.fini_id)
        added = 0
        max_size = min(cap, len(cluster))
        # 1. Full cluster if it fits within cap.
        if len(cluster) <= cap:
            key = tuple(m.fini_id for m in by_id)
            seeds[key].add(tier)
            added += 1
        # 2. Contiguous demand-ordered windows for sizes 4..max_size (fast-mover and
        #    slow-mover pure clusters, e.g. 5 of 7 1.0 L FINIs on a medium PV).
        for size in range(max_size, 3, -1):
            for start in range(0, len(by_demand) - size + 1):
                if added >= max_seeds_per_cluster:
                    return
                window = tuple(sorted(m.fini_id for m in by_demand[start : start + size]))
                if tier not in seeds[window]:
                    seeds[window].add(tier)
                    added += 1
            # Also include top-(size-1) + each remaining member so single-outlier swaps exist.
            if size >= 4 and len(by_demand) > size and added < max_seeds_per_cluster:
                prefix = by_demand[: size - 1]
                for extra in by_demand[size:]:
                    if added >= max_seeds_per_cluster:
                        return
                    subset = tuple(sorted([*(m.fini_id for m in prefix), extra.fini_id]))
                    if tier not in seeds[subset]:
                        seeds[subset].add(tier)
                        added += 1

    for _, cluster in sorted(by_vol_pck.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        add_cluster_seeds(cluster, "homogeneity_pck_seed")
    for _, cluster in sorted(by_vol.items(), key=lambda item: str(item[0])):
        add_cluster_seeds(cluster, "homogeneity_volume_seed")
    return seeds


def homogeneity_kpis(groups: Sequence[object]) -> dict[str, float | int | None]:
    """Compute independent portfolio homogeneity KPIs over ``GroupEvidence`` rows.

    Returns counts and percentages (0..100) over multi-member groups (size >= 2);
    percentages are ``None`` when a portfolio has only singletons.
    """
    multi = [group for group in groups if len(group.member_ids) >= 2]
    if not multi:
        return {
            "multi_member_group_count": 0,
            "same_volume_multi_group_count": 0,
            "same_volume_multi_group_pct": None,
            "same_pck_multi_group_count": 0,
            "same_pck_multi_group_pct": None,
        }
    from production_wheel.matrix import normalize_volume

    same_vol = sum(
        len({normalize_volume(vol) for _, vol in group.package_volumes}) == 1
        for group in multi
    )
    same_pck = sum(bool(group.equal_pck) for group in multi)
    total = len(multi)
    return {
        "multi_member_group_count": total,
        "same_volume_multi_group_count": same_vol,
        "same_volume_multi_group_pct": 100.0 * same_vol / total,
        "same_pck_multi_group_count": same_pck,
        "same_pck_multi_group_pct": 100.0 * same_pck / total,
    }


def _block_polish_selection(
    *,
    candidates: Sequence[Candidate],
    coefficients: Sequence[object],
    member_count: int,
    column_start: np.ndarray,
    row_index: np.ndarray,
    coverage: np.ndarray,
    j_ch: np.ndarray,
    matrix_exceptions: np.ndarray,
    penalties: np.ndarray,
    current_indexes: Sequence[int],
    delta: float,
    keep_matrix_cap: bool,
    loads: np.ndarray | None,
    row_senses: Sequence[str],
    time_limit_seconds: float,
    random_seed: int,
    exceeds_filling_roc: np.ndarray | None = None,
) -> tuple[int, ...] | None:
    """Solve one block's bounded micro-homogeneity polish MILP with direct HiGHS.

    Returns the improved candidate indexes, or ``None`` if the current block
    selection is already pure or cannot be improved within the macro tolerance.
    """
    current_ix = list(current_indexes)
    current_penalty = float(penalties[current_ix].sum())
    if current_penalty <= 1e-9:
        return None
    n = len(candidates)
    if n <= len(current_ix):
        return None
    cur_cov = float(coverage[current_ix].sum())
    cur_jch = float(j_ch[current_ix].sum())
    cur_exc = float(matrix_exceptions[current_ix].sum())

    # Objective: primary = homogeneity penalty; micro secondary = normalized (coverage + j_ch)
    # so equal-homogeneity partitions strictly prefer better macro KPIs.
    cov_scale = max(1.0, abs(cur_cov))
    jch_scale = max(1.0, abs(cur_jch))
    cost = penalties + 1e-6 * (coverage / cov_scale + j_ch / jch_scale)

    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("threads", 1)
    highs.setOptionValue("random_seed", int(random_seed))
    highs.setOptionValue("mip_rel_gap", 0.0)
    highs.setOptionValue("time_limit", float(time_limit_seconds))

    lp = highspy.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = member_count
    lp.col_cost_ = cost
    lp.col_lower_ = np.zeros(n)
    lp.col_upper_ = np.ones(n)
    lp.row_lower_ = np.ones(member_count)
    lp.row_upper_ = np.ones(member_count)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = column_start
    lp.a_matrix_.index_ = row_index
    lp.a_matrix_.value_ = np.ones(len(row_index))
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n
    highs.passModel(lp)

    inf = highspy.kHighsInf

    # 1. Bounded coverage degradation: sum cov_g x_g <= (1 + delta) * cur_cov.
    cov_nz = np.flatnonzero(coverage)
    if len(cov_nz):
        cov_limit = cur_cov * (1.0 + delta) + _TOLERANCE * max(1.0, abs(cur_cov))
        highs.addRow(-inf, cov_limit, len(cov_nz), cov_nz.astype(np.int32), coverage[cov_nz])

    # 2. Bounded J_CH degradation: sum j_ch_g x_g <= (1 + delta) * cur_jch.
    jch_nz = np.flatnonzero(j_ch)
    if len(jch_nz):
        jch_limit = cur_jch * (1.0 + delta) + _TOLERANCE * max(1.0, abs(cur_jch))
        highs.addRow(-inf, jch_limit, len(jch_nz), jch_nz.astype(np.int32), j_ch[jch_nz])

    # 3. Never worsen Tier-0 filling-RoC cap or DIAGNOSTIC compatibility exceptions.
    if exceeds_filling_roc is not None and np.any(exceeds_filling_roc):
        cur_roc_exc = float(exceeds_filling_roc[current_ix].sum())
        roc_nz = np.flatnonzero(exceeds_filling_roc)
        highs.addRow(-inf, cur_roc_exc + 1e-6, len(roc_nz), roc_nz.astype(np.int32), exceeds_filling_roc[roc_nz])
    if keep_matrix_cap and np.any(matrix_exceptions):
        exc_nz = np.flatnonzero(matrix_exceptions)
        highs.addRow(-inf, cur_exc + 1e-6, len(exc_nz), exc_nz.astype(np.int32), matrix_exceptions[exc_nz])

    # 4. Preserve global rule loads on every active rule row.
    if loads is not None and loads.size:
        cur_loads = loads[:, current_ix].sum(axis=1)
        for r, sense in enumerate(row_senses):
            row_vals = loads[r]
            nz = np.flatnonzero(row_vals)
            if not len(nz):
                continue
            target = float(cur_loads[r])
            tol = _TOLERANCE * max(1.0, abs(target))
            if sense == "upper":
                lo, hi = -inf, target + tol
            elif sense == "lower":
                lo, hi = target - tol, inf
            else:
                lo, hi = target - tol, target + tol
            highs.addRow(lo, hi, len(nz), nz.astype(np.int32), row_vals[nz])

    # Warm-start with the current selection (guaranteed feasible).
    solution = highspy.HighsSolution()
    start_vals = np.zeros(n)
    start_vals[current_ix] = 1.0
    solution.col_value = start_vals
    solution.value_valid = True
    highs.setSolution(solution)

    highs.run()
    info = highs.getInfo()
    if info.primal_solution_status != 2:
        return None
    vals = np.asarray(highs.getSolution().col_value)
    chosen = tuple(int(i) for i in np.flatnonzero(vals > 0.5))
    if not chosen:
        return None
    # Verify exact cover defensively.
    counts = np.zeros(member_count, dtype=int)
    for idx in chosen:
        counts[row_index[column_start[idx] : column_start[idx + 1]]] += 1
    if not bool(np.all(counts == 1)):
        return None
    new_penalty = float(penalties[list(chosen)].sum())
    if new_penalty >= current_penalty - 1e-9:
        return None
    return chosen


def polish_frontier_points(
    points: Sequence[object],
    pools: Sequence[CandidatePool],
    members: Sequence[CandidateMember],
    config: object,
    *,
    block_pricing_data: Mapping[BlockKey, object] | None = None,
    row_senses: Sequence[str] = (),
    time_limit_per_block_seconds: float = _POLISH_TIME_LIMIT_SECONDS,
) -> tuple[tuple[object, ...], tuple[object, ...]]:
    """Run the per-SEFI bounded micro-homogeneity polish pass over retained Pareto points.

    Args:
        points: Retained nondominated ``ParetoPoint`` instances.
        pools: Candidate libraries of all modeled blocks.
        members: Canonical modeled FINIs.
        config: ``RunConfig`` holding ``homogeneity_policy``.
        block_pricing_data: Optional prebuilt ``{block_key: BlockPricingData}``
            from ``build_coupled_frontier`` so rule loads and CSC matrices are
            reused with zero recomputation.
        row_senses: Sense per rule row in ``BlockPricingData.loads``:
            ``"upper"``, ``"lower"``, or ``"equal"``.
        time_limit_per_block_seconds: HiGHS limit per polished block solve.

    Returns:
        ``(polished_points, new_block_options)`` where ``new_block_options`` holds
        every newly created ``GreenfieldBlockOption`` (deduplicated by block +
        partition hash) so ``result_bundle`` option lineage stays 100% intact.
    """
    policy: HomogeneityPolicy = config.homogeneity_policy
    if not policy.enabled or not points:
        return tuple(points), ()

    from production_wheel.candidates.models import stable_hash
    from production_wheel.optimization.solver import (
        SelectedCandidate,
        SolveResult,
        _candidate_member_keys,
        _eligible_candidates,
        _member_key,
        strategy_candidates,
    )
    from production_wheel.pareto import _block_option
    from production_wheel.schemas import MatrixMode

    delta = float(policy.max_macro_degradation_pct) / 100.0
    keep_matrix_cap = config.matrix_mode is MatrixMode.DIAGNOSTIC
    keep_exceeds_cap = bool(config.cycle_stock_policy.enforce_group_filling_roc)
    seed = int(config.solver_limits.random_seed)
    pool_by_block = {pool.block_key: pool for pool in pools}
    members_by_block: dict[BlockKey, list[CandidateMember]] = defaultdict(list)
    for member in members:
        members_by_block[member.block_key].append(member)
    by_block_ordered = {
        key: tuple(sorted(items, key=_member_key))
        for key, items in members_by_block.items()
    }
    member_by_key = {_member_key(member): member for member in members}

    prepared: dict[BlockKey, dict[str, object]] = {}
    new_options_by_key: dict[tuple[BlockKey, str], object] = {}

    def get_block_arrays(block_key: BlockKey) -> dict[str, object]:
        if block_key in prepared:
            return prepared[block_key]
        if block_pricing_data is not None and block_key in block_pricing_data:
            data = block_pricing_data[block_key]
            candidates = data.candidates
            coefficients = data.coefficients
            index = data.index
            member_count = data.member_count
            col_start = data.column_start
            row_idx = data.row_index
            cov = data.coverage
            jch = data.j_ch
            exc = data.matrix_exceptions
            roc_exc = data.exceeds_filling_roc
            loads = data.loads
        else:
            pool = pool_by_block[block_key]
            ordered = by_block_ordered[block_key]
            candidates, coefficients = strategy_candidates(
                _eligible_candidates((pool,), config), ordered, config, pools=(pool,)
            )
            position = {_member_key(m): r for r, m in enumerate(ordered)}
            starts, rows = [0], []
            for cand in candidates:
                rows.extend(sorted(position[k] for k in _candidate_member_keys(cand)))
                starts.append(len(rows))
            index = {c.candidate_hash: i for i, c in enumerate(candidates)}
            member_count = len(ordered)
            col_start = np.array(starts, dtype=np.int32)
            row_idx = np.array(rows, dtype=np.int32)
            cov = np.array([c.coverage_days * c.group_demand_litres for c in coefficients], dtype=float)
            jch = np.array([c.j_ch for c in coefficients], dtype=float)
            exc = np.array([c.matrix_exceptions for c in coefficients], dtype=float)
            roc_exc = np.array([float(c.exceeds_filling_roc_cap) for c in coefficients], dtype=float)
            loads = None
        penalties = np.array(
            [
                candidate_homogeneity_penalty(
                    [member_by_key[(*c.block_key, fid)] for fid in c.member_ids],
                    policy,
                )
                for c in candidates
            ],
            dtype=float,
        )
        entry = {
            "candidates": candidates,
            "coefficients": coefficients,
            "index": index,
            "member_count": member_count,
            "column_start": col_start,
            "row_index": row_idx,
            "coverage": cov,
            "j_ch": jch,
            "matrix_exceptions": exc,
            "exceeds_filling_roc": roc_exc,
            "loads": loads,
            "penalties": penalties,
        }
        prepared[block_key] = entry
        return entry

    polished_points = []
    for point in points:
        if not getattr(point, "selected", ()):
            polished_points.append(point)
            continue
        by_block_selected: dict[BlockKey, list[SelectedCandidate]] = defaultdict(list)
        for item in point.selected:
            by_block_selected[item.candidate.block_key].append(item)

        new_selected: list[SelectedCandidate] = []
        block_hashes: list[str] = []
        point_changed = False

        for block_key in sorted(by_block_selected):
            items = by_block_selected[block_key]
            has_mixing = any(
                candidate_homogeneity_penalty(
                    [member_by_key[(*block_key, fid)] for fid in item.candidate.member_ids],
                    policy,
                )
                > 1e-9
                for item in items
            )
            if not has_mixing:
                new_selected.extend(items)
                ordered_hashes = sorted(item.candidate.candidate_hash for item in items)
                block_hashes.append(stable_hash({"block": block_key, "candidates": ordered_hashes}))
                continue

            arrays = get_block_arrays(block_key)
            idx_map: Mapping[str, int] = arrays["index"]  # type: ignore[assignment]
            if any(item.candidate.candidate_hash not in idx_map for item in items):
                new_selected.extend(items)
                ordered_hashes = sorted(item.candidate.candidate_hash for item in items)
                block_hashes.append(stable_hash({"block": block_key, "candidates": ordered_hashes}))
                continue
            current_ix = [idx_map[item.candidate.candidate_hash] for item in items]
            improved = _block_polish_selection(
                candidates=arrays["candidates"],  # type: ignore[arg-type]
                coefficients=arrays["coefficients"],  # type: ignore[arg-type]
                member_count=int(arrays["member_count"]),  # type: ignore[arg-type]
                column_start=arrays["column_start"],  # type: ignore[arg-type]
                row_index=arrays["row_index"],  # type: ignore[arg-type]
                coverage=arrays["coverage"],  # type: ignore[arg-type]
                j_ch=arrays["j_ch"],  # type: ignore[arg-type]
                matrix_exceptions=arrays["matrix_exceptions"],  # type: ignore[arg-type]
                penalties=arrays["penalties"],  # type: ignore[arg-type]
                current_indexes=current_ix,
                delta=delta,
                keep_matrix_cap=keep_matrix_cap,
                loads=arrays["loads"],  # type: ignore[arg-type]
                row_senses=row_senses,
                time_limit_seconds=time_limit_per_block_seconds,
                random_seed=seed,
                exceeds_filling_roc=arrays["exceeds_filling_roc"] if keep_exceeds_cap else None,  # type: ignore[arg-type]
            )
            if improved is not None:
                cands = arrays["candidates"]  # type: ignore[index]
                coeffs = arrays["coefficients"]  # type: ignore[index]
                chosen_items = tuple(SelectedCandidate(cands[i], coeffs[i]) for i in improved)
                new_selected.extend(chosen_items)
                ordered_hashes = sorted(item.candidate.candidate_hash for item in chosen_items)
                part_hash = stable_hash({"block": block_key, "candidates": ordered_hashes})
                block_hashes.append(part_hash)
                if (block_key, part_hash) not in new_options_by_key:
                    pool = pool_by_block[block_key]
                    sr = SolveResult(
                        status="optimal",
                        termination_condition="optimal",
                        has_incumbent=True,
                        result_class="homogeneity-polish",
                        selected=chosen_items,
                        objective_levels=(),
                        primary_objective=None,
                        primary_best_bound=None,
                        primary_relative_gap=0.0,
                        incumbent_objective=None,
                        best_bound=None,
                        relative_gap=0.0,
                        candidate_count=len(cands),
                        pool_completeness=pool.completeness,
                    )
                    new_options_by_key[(block_key, part_hash)] = _block_option(
                        pool, sr, "homogeneity_polish"
                    )
                point_changed = True
            else:
                new_selected.extend(items)
                ordered_hashes = sorted(item.candidate.candidate_hash for item in items)
                block_hashes.append(stable_hash({"block": block_key, "candidates": ordered_hashes}))

        if not point_changed:
            polished_points.append(point)
            continue

        selected_tuple = tuple(new_selected)
        total_demand = sum(item.coefficients.group_demand_litres for item in selected_tuple)
        mean_cov = (
            sum(item.coefficients.coverage_days * item.coefficients.group_demand_litres for item in selected_tuple)
            / total_demand
            if total_demand > 0
            else point.demand_weighted_mean_coverage_days
        )
        total_jch = sum(item.coefficients.j_ch for item in selected_tuple)
        max_cov = max(item.coefficients.coverage_days for item in selected_tuple)
        portfolio_hash = stable_hash({"partitions": block_hashes})
        solve_result = point.solve_result
        if solve_result is not None:
            updated_levels = tuple(
                replace(level, value=float(mean_cov))
                if level.name == "demand_weighted_mean_coverage_days"
                else replace(level, value=float(total_jch))
                if level.name == "j_ch"
                else level
                for level in solve_result.objective_levels
            )
            solve_result = replace(
                solve_result,
                selected=selected_tuple,
                objective_levels=updated_levels,
                primary_objective=float(mean_cov) if mean_cov is not None else solve_result.primary_objective,
                incumbent_objective=float(total_jch),
                warm_start_group_count=len(selected_tuple),
            )
        polished_points.append(
            replace(
                point,
                selected=selected_tuple,
                maximum_coverage_days=float(max_cov),
                j_ch=float(total_jch),
                demand_weighted_mean_coverage_days=float(mean_cov) if mean_cov is not None else None,
                portfolio_hash=portfolio_hash,
                solve_result=solve_result,
            )
        )
    return tuple(polished_points), tuple(new_options_by_key.values())
