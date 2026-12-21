"""Fast (<1s) aggregate LP feasibility & tank-utilization envelope pre-check.

Before launching hours-long block search and column generation, this module
builds a lightweight continuous LP over modeled SEFI blocks x eligible PVs
(e.g. ~2,200 variables for a mid-size plant, solving in <0.5 s with direct ``highspy``) to:

1. Check simultaneous aggregate feasibility of demand-linear ``SelectionBound``
   and ``UtilizationBalance`` rules (e.g. tank capacities, pairwise utilization
   balance rules, batch-share bounds).
2. Compute per-bucket achievable utilization intervals ``[min%, max%]``, eligible
   SEFI counts, minimum achievable peak utilization, and minimum achievable spread.
3. Classify outcomes with a conservative rounding margin (``ROUNDING_MARGIN = 0.05``)
   to account for whole-day ``wheel_roc_days`` rounding:
   - ``"infeasible"`` (blocking): hard-rule violation exceeds the rounding margin,
     or zero eligible SEFIs can meet a positive lower bound, or ``FIXED`` PV mode
     violates a hard bound.
   - ``"borderline"`` (warning): positive LP slack within the rounding margin.
   - ``"feasible"`` (ok, with optional tightness/soft-balance warnings).
"""

from __future__ import annotations

import math
import operator
import time
from collections import defaultdict
from itertools import combinations
from typing import Any, Mapping, Sequence

import highspy
import numpy as np

from production_wheel.business_rules import build_sefi_stats, group_allowed, in_scope, runner_coverage, runner_ratios
from production_wheel.candidates.models import BlockKey, Candidate, CandidateMember, ProductionVersion
from production_wheel.matrix import configured_matrix, matrix_status_lookup, normalize_volume
from production_wheel.rule_models import Expression, GroupRule, SelectionBound, UtilizationBalance
from production_wheel.runners import classify
from production_wheel.schemas import MatrixMode, PVMode, RunConfig
from production_wheel.wheel_roc import days_per_week, wheel_roc_days

DEFAULT_ROUNDING_MARGIN = 1e-5
_ZERO_TOL = 1e-6
_DISCRETE_MILP_MAX_UNITS = 5000
_DISCRETE_MILP_TIME_LIMIT = 2.0

_LINEAR_DEMAND_FIELDS = frozenset({
    "group.batches_per_day",
    "group.batches_per_week",
    "group.batch_count",
    "group.demand_litres",
})
_SCALAR_PV_FIELDS = frozenset({
    "group.pv_lot_litres",
    "group.pv_lot_kg",
    "group.batch_litres",
    "group.pv_id",
    "sefi.max_pv_lot_litres",
    "sefi.min_pv_lot_litres",
    "sefi.max_pv_lot_kg",
    "sefi.pv_count",
    "sefi.fini_count",
    "sefi.total_demand_litres",
    "sefi.has_high_runner",
    "sefi.available_lines",
    "sefi.line_count",
    "sefi.frequency_code",
})


def _expression_degree(expr: Expression) -> int | None:
    """Return homogeneity degree in SEFI demand: 0 (PV scalar), 1 (demand-linear), or None.

    Returns ``None`` when the expression depends on member fields, group size,
    coverage, ``J_CH``, or nonlinear combinations that cannot be relaxed cleanly
    at the SEFI x PV level (for example ``literal(1)`` counting groups has degree 0,
    so a top-level measure must have degree 1 to be demand-linear).
    """
    op = expr.op
    if op == "literal":
        return 0
    if op == "field":
        if expr.field in _LINEAR_DEMAND_FIELDS:
            return 1
        if expr.field in _SCALAR_PV_FIELDS:
            return 0
        return None
    if op in {"count", "sum", "min", "max", "distinct", "any", "all"}:
        return None
    if op == "if":
        cond_deg = _expression_degree(expr.args[0])
        if cond_deg != 0:
            return None
        t_deg = _expression_degree(expr.args[1])
        f_deg = _expression_degree(expr.args[2])
        if t_deg is None or f_deg is None:
            return None
        # Allow a branch to be literal 0 alongside a degree-1 branch (standard indicator).
        t_zero = expr.args[1].op == "literal" and expr.args[1].value in (0, 0.0)
        f_zero = expr.args[2].op == "literal" and expr.args[2].value in (0, 0.0)
        if t_deg == f_deg:
            return t_deg
        if (t_deg == 1 and f_zero) or (f_deg == 1 and t_zero):
            return 1
        return None
    if op in {"and", "or", "not", "eq", "ne", "gt", "gte", "lt", "lte", "in", "contains"}:
        degs = [_expression_degree(arg) for arg in expr.args]
        return 0 if all(d == 0 for d in degs) else None
    if op in {"add", "sub"}:
        left, right = _expression_degree(expr.args[0]), _expression_degree(expr.args[1])
        if left is None or right is None:
            return None
        if left == right:
            return left
        left_zero = expr.args[0].op == "literal" and expr.args[0].value in (0, 0.0)
        right_zero = expr.args[1].op == "literal" and expr.args[1].value in (0, 0.0)
        if (left == 1 and right_zero) or (right == 1 and left_zero):
            return 1
        return None
    if op == "mul":
        left, right = _expression_degree(expr.args[0]), _expression_degree(expr.args[1])
        if left is None or right is None or (left + right) > 1:
            return None
        return left + right
    if op == "div":
        left, right = _expression_degree(expr.args[0]), _expression_degree(expr.args[1])
        if left is None or right != 0:
            return None
        return left
    return None


def is_pv_demand_linear(expr: Expression) -> bool:
    """Whether ``expr`` is a demand-linear PV measure decomposable over SEFI x PV."""
    return _expression_degree(expr) == 1


def _eval_pv_expr(expr: Expression, group_values: Mapping[str, Any]) -> Any:
    """Evaluate a verified PV-only / demand-linear expression on one (block, PV) pair."""
    op = expr.op
    if op == "literal":
        return expr.value
    if op == "field":
        owner, key = expr.field.split(".", 1)
        if owner == "sefi" and "sefi" in group_values:
            value = group_values["sefi"].get(key)
        else:
            value = group_values.get(key)
        if value is None:
            raise ValueError(f"missing required field for precheck: {expr.field}")
        return value
    if op == "if":
        cond = _eval_pv_expr(expr.args[0], group_values)
        return _eval_pv_expr(expr.args[1] if cond else expr.args[2], group_values)
    values = [_eval_pv_expr(arg, group_values) for arg in expr.args]
    if op == "and":
        return all(values)
    if op == "or":
        return any(values)
    if op == "not":
        return not values[0]
    left, right = values
    funcs = {
        "eq": operator.eq,
        "ne": operator.ne,
        "gt": operator.gt,
        "gte": operator.ge,
        "lt": operator.lt,
        "lte": operator.le,
        "add": operator.add,
        "sub": operator.sub,
        "mul": operator.mul,
        "div": operator.truediv,
        "contains": operator.contains,
        "in": lambda a, b: a in b,
    }
    return funcs[op](left, right)


def _compatibility_components(
    block_members: Sequence[CandidateMember],
    config: RunConfig,
    matrix_lookup: Mapping[tuple[str, str], str],
) -> list[list[CandidateMember]]:
    """Partition a block into exact line/HARD-matrix connected components.

    Two FINIs in different components can never appear in the same subgroup, so
    splitting by connected component is a mathematically exact relaxation that
    exposes isolated 1-FINI components to exact ``wheel_roc_days`` and binary
    integrality.
    """
    n = len(block_members)
    if n <= 1:
        return [list(block_members)] if n == 1 else []
    hard_matrix = config.matrix_mode is MatrixMode.HARD and bool(matrix_lookup)
    vols = [normalize_volume(m.package_volume) for m in block_members] if hard_matrix else []
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        li = block_members[i].eligible_lines
        for j in range(i + 1, n):
            lj = block_members[j].eligible_lines
            if li and lj and not (li & lj):
                continue
            if hard_matrix:
                status = matrix_lookup.get((vols[i], vols[j]))
                if status in ("AVOID", "N"):
                    continue
            adj[i].append(j)
            adj[j].append(i)
    seen = [False] * n
    components: list[list[CandidateMember]] = []
    for i in range(n):
        if seen[i]:
            continue
        comp: list[CandidateMember] = []
        stack = [i]
        seen[i] = True
        while stack:
            u = stack.pop()
            comp.append(block_members[u])
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        components.append(comp)
    return components


def _expr_uses_field_prefix(expr: Expression, prefixes: tuple[str, ...]) -> bool:
    """Whether ``expr`` references any field matching one of ``prefixes``."""
    stack = [expr]
    while stack:
        node = stack.pop()
        if node.op == "field" and node.field and any(node.field.startswith(p) for p in prefixes):
            return True
        stack.extend(node.args)
    return False


def _is_pv_only_expr(expr: Expression) -> bool:
    """Whether ``expr`` depends only on PV/SEFI scalar fields (independent of member subsets)."""
    return _expression_degree(expr) == 0


def _block_pv_units(
    members: Sequence[CandidateMember],
    versions: Sequence[ProductionVersion],
    config: RunConfig,
    *,
    predicates: Sequence[Any] = (),
) -> tuple[list[dict[str, Any]], list[list[int]], list[str]]:
    """Build decision units ``(component, pv)`` grouped into simplexes ``sum x = 1``.

    In ``OPTIMIZED`` mode each compatibility connected component of a SEFI block
    is one simplex over its admissible active positive PVs. In ``FIXED`` mode
    each ``(component, fixed_pv)`` subset forms a 1-option unit.

    Returns ``(units, simplexes, pruned_errors)``.
    """
    by_block: dict[BlockKey, list[CandidateMember]] = defaultdict(list)
    for member in members:
        by_block[member.block_key].append(member)

    pv_lots: dict[BlockKey, dict[str, set[float]]] = defaultdict(lambda: defaultdict(set))
    pv_masses: dict[BlockKey, dict[str, set[float]]] = defaultdict(lambda: defaultdict(set))
    for version in versions:
        if version.is_positive and version.nominal_lot_litres is not None:
            pv_lots[version.block_key][version.pv_id].add(float(version.nominal_lot_litres))
            if version.nominal_lot_kg is not None and math.isfinite(float(version.nominal_lot_kg)) and float(version.nominal_lot_kg) > 0:
                pv_masses[version.block_key][version.pv_id].add(float(version.nominal_lot_kg))

    matrix_lookup: dict[tuple[str, str], str] = {}
    if config.matrix_mode is MatrixMode.HARD and config.matrix_pairs:
        matrix_lookup = matrix_status_lookup(configured_matrix(config, members))

    pv_line_predicates = [
        p for p in (predicates or ()) if getattr(p, "__name__", "") in ("fixed_pv", "allowed_pvs", "required_lines")
    ]
    group_rules = [r for r in config.business_rules if isinstance(r, GroupRule)]
    pv_only_group_rules = [
        r for r in group_rules if _is_pv_only_expr(r.when) and _is_pv_only_expr(r.assertion)
    ]

    dpw = days_per_week(config.demand_days, config.productive_weeks)
    ratios = runner_ratios(members, config)
    sefi_stats = build_sefi_stats(members, config, ratios, versions=versions)
    factor = float(config.canonical_factor)
    units: list[dict[str, Any]] = []
    simplexes: list[list[int]] = []
    pruned_errors: list[str] = []

    def _pv_allowed_for_component(
        block_key: BlockKey,
        comp: Sequence[CandidateMember],
        pv_id: str,
        lot: float,
        lot_kg: float | None,
        group_values: Mapping[str, Any],
    ) -> bool:
        if pv_line_predicates:
            all_lines = tuple(sorted(set().union(*(m.eligible_lines for m in comp))))
            probe = Candidate(
                block_key=block_key,
                member_ids=tuple(sorted(m.fini_id for m in comp)),
                pv_id=pv_id,
                nominal_lot_litres=float(lot),
                effective_batch_litres=float(lot) * factor,
                common_lines=all_lines,
                group_demand_litres=sum(float(m.demand_litres) for m in comp),
                matrix_exception_pairs=(),
                equal_pck=False,
                source_tiers=("precheck",),
                membership_hash="",
                candidate_hash="",
                nominal_lot_kg=lot_kg,
            )
            if not all(pred(probe) for pred in pv_line_predicates):
                return False
        for rule in pv_only_group_rules:
            if not in_scope(block_key, rule.scope):
                continue
            try:
                if bool(_eval_pv_expr(rule.when, group_values)) and not bool(_eval_pv_expr(rule.assertion, group_values)):
                    return False
            except ValueError:
                continue
        if len(comp) == 1 and any(in_scope(block_key, r.scope) for r in group_rules):
            m = comp[0]
            lines = tuple(sorted(m.eligible_lines))
            lines_to_try = lines if config.assign_filling_lines and lines else (None,)
            any_ok = False
            for line in lines_to_try:
                cand = Candidate(
                    block_key=block_key,
                    member_ids=(m.fini_id,),
                    pv_id=pv_id,
                    nominal_lot_litres=float(lot),
                    effective_batch_litres=float(lot) * factor,
                    common_lines=lines,
                    group_demand_litres=float(m.demand_litres),
                    matrix_exception_pairs=(),
                    equal_pck=bool(m.pck_code),
                    source_tiers=("precheck",),
                    membership_hash="",
                    candidate_hash="",
                    selected_line=line,
                    nominal_lot_kg=lot_kg,
                    cycle_stock_strategy="single",
                )
                try:
                    if group_allowed(cand, (m,), config, ratios, sefi_stats=sefi_stats):
                        any_ok = True
                        break
                except ValueError:
                    continue
            if not any_ok:
                return False
        return True

    def make_unit(block_key: BlockKey, pv_id: str, lot: float, lot_kg: float | None,
                  comp: Sequence[CandidateMember]) -> dict[str, Any]:
        demand_litres = sum(float(m.demand_litres) for m in comp)
        singleton = len(comp) == 1
        eff_batch = float(lot) * factor
        daily_demand = float(demand_litres) / float(config.demand_days)
        if singleton and daily_demand > 0:
            # A 1-FINI component cannot split into sub-groups, so its rounded wheel RoC is exact.
            roc = wheel_roc_days(float(config.demand_days) * eff_batch / float(demand_litres)) or 1
            bpd = 1.0 / float(roc)
            bpw = dpw / float(roc)
            min_bpd = bpd
        else:
            bpd = daily_demand / eff_batch if eff_batch > 0 else 0.0
            bpw = bpd * dpw
            if daily_demand > 0 and eff_batch > 0:
                raw_roc = float(config.demand_days) * eff_batch / float(demand_litres)
                if raw_roc >= 1.0:
                    r_whole = wheel_roc_days(raw_roc) or 1
                    if len(comp) == 2:
                        raw0 = float(config.demand_days) * eff_batch / float(comp[0].demand_litres)
                        raw1 = float(config.demand_days) * eff_batch / float(comp[1].demand_litres)
                        b0 = (1.0 / float(wheel_roc_days(raw0) or 1)) if raw0 >= 1.0 else (float(comp[0].demand_litres) / (float(config.demand_days) * eff_batch))
                        b1 = (1.0 / float(wheel_roc_days(raw1) or 1)) if raw1 >= 1.0 else (float(comp[1].demand_litres) / (float(config.demand_days) * eff_batch))
                        min_bpd = min(1.0 / float(r_whole), b0 + b1)
                    else:
                        min_bpd = min(bpd, 1.0 / (raw_roc + 0.5), 1.0 / float(r_whole))
                else:
                    min_bpd = bpd
            else:
                min_bpd = 0.0
        min_bpw = min_bpd * dpw
        base_values = {
            "pv_id": pv_id,
            "pv_lot_litres": float(lot),
            "pv_lot_kg": lot_kg,
            "batch_litres": eff_batch,
            "demand_litres": float(demand_litres),
            "batch_count": float(demand_litres) / eff_batch if eff_batch > 0 else 0.0,
            "batches_per_day": bpd,
            "batches_per_week": bpw,
            "sefi": sefi_stats.get(block_key, {}),
        }
        return {
            "block_key": block_key,
            "pv_id": pv_id,
            "singleton": singleton,
            "demand_litres": float(demand_litres),
            "daily_demand": daily_demand,
            "group_values": base_values,
            "min_group_values": {
                **base_values,
                "batches_per_day": min_bpd,
                "batches_per_week": min_bpw,
            },
        }

    for block_key in sorted(by_block):
        block_members = by_block[block_key]
        lots_map = {
            pv: next(iter(vals))
            for pv, vals in sorted(pv_lots.get(block_key, {}).items())
            if len(vals) == 1
        }
        masses_map = {
            pv: next(iter(vals))
            for pv, vals in pv_masses.get(block_key, {}).items()
            if len(vals) == 1
        }
        components = _compatibility_components(block_members, config, matrix_lookup)
        if config.pv_mode is PVMode.FIXED:
            for comp in components:
                by_fixed_pv: dict[str, list[CandidateMember]] = defaultdict(list)
                for member in comp:
                    if member.fixed_pv:
                        by_fixed_pv[member.fixed_pv].append(member)
                for pv_id, sub_members in sorted(by_fixed_pv.items()):
                    lot = lots_map.get(pv_id)
                    if lot is None:
                        supplied = {float(m.fixed_lot_litres) for m in sub_members if m.fixed_lot_litres}
                        lot = next(iter(supplied)) if len(supplied) == 1 else None
                    if lot is None or lot <= 0:
                        continue
                    unit = make_unit(block_key, pv_id, lot, masses_map.get(pv_id), sub_members)
                    if not _pv_allowed_for_component(block_key, sub_members, pv_id, lot, masses_map.get(pv_id), unit["group_values"]):
                        pruned_errors.append(
                            f"SEFI {block_key[1]} ({block_key[0]}) has no admissible PV after applying PV/line constraints in FIXED mode."
                        )
                        continue
                    idx = len(units)
                    units.append(unit)
                    simplexes.append([idx])
        else:
            if not lots_map:
                continue
            for comp in components:
                indices = []
                for pv_id, lot in lots_map.items():
                    unit = make_unit(block_key, pv_id, lot, masses_map.get(pv_id), comp)
                    if not _pv_allowed_for_component(block_key, comp, pv_id, lot, masses_map.get(pv_id), unit["group_values"]):
                        continue
                    idx = len(units)
                    units.append(unit)
                    indices.append(idx)
                if indices:
                    simplexes.append(indices)
                elif lots_map:
                    pruned_errors.append(
                        f"SEFI {block_key[1]} ({block_key[0]}) has no admissible PV after applying PV/line constraints."
                    )
    return units, simplexes, pruned_errors


def _new_highs() -> highspy.Highs:
    """Create a silent single-threaded HiGHS LP instance."""
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("threads", 1)
    highs.setOptionValue("random_seed", 0)
    return highs


def _build_simplex_lp(num_units: int, simplexes: Sequence[Sequence[int]]) -> highspy.Highs:
    """Create a base LP with x_j in [0, 1] and sum_{j in block} x_j = 1."""
    highs = _new_highs()
    if num_units == 0:
        return highs
    highs.addVars(num_units, np.zeros(num_units), np.ones(num_units))
    for group in simplexes:
        idx = np.array(group, dtype=np.int32)
        highs.addRow(1.0, 1.0, len(idx), idx, np.ones(len(idx)))
    return highs


def _eval_coeffs(
    expr: Expression, scope, units: Sequence[Mapping[str, Any]], *, values_key: str = "group_values"
) -> np.ndarray | None:
    """Evaluate a demand-linear measure across all ``(block, PV)`` units."""
    coeffs = np.zeros(len(units), dtype=float)
    try:
        for i, unit in enumerate(units):
            if not in_scope(unit["block_key"], scope):
                continue
            val = float(_eval_pv_expr(expr, unit[values_key]))
            if not math.isfinite(val):
                return None
            coeffs[i] = val
    except (ValueError, KeyError, TypeError, ZeroDivisionError):
        return None
    return coeffs


def _relative_violation(slack: float, lower: float | None, upper: float | None, max_mag: float) -> float:
    """Normalize LP slack against the rule's bound scale for margin-aware gating."""
    if slack <= _ZERO_TOL:
        return 0.0
    if lower is not None and upper is not None and lower < 0 < upper:
        scale = max(abs(upper), abs(lower), 1e-6)
    elif upper is not None and abs(upper) > 1e-6:
        scale = abs(upper)
    elif lower is not None and abs(lower) > 1e-6:
        scale = abs(lower)
    else:
        scale = max(max_mag, 1.0)
    return float(slack / scale)


def _block_pv_maps(
    versions: Sequence[ProductionVersion],
) -> tuple[dict[BlockKey, dict[str, float]], dict[BlockKey, dict[str, float]]]:
    """Return unambiguous active positive PV lot sizes (L) and masses (kg) per block."""
    pv_lots: dict[BlockKey, dict[str, set[float]]] = defaultdict(lambda: defaultdict(set))
    pv_masses: dict[BlockKey, dict[str, set[float]]] = defaultdict(lambda: defaultdict(set))
    for version in versions:
        if version.is_positive and version.nominal_lot_litres is not None:
            pv_lots[version.block_key][version.pv_id].add(float(version.nominal_lot_litres))
            if (
                version.nominal_lot_kg is not None
                and math.isfinite(float(version.nominal_lot_kg))
                and float(version.nominal_lot_kg) > 0
            ):
                pv_masses[version.block_key][version.pv_id].add(float(version.nominal_lot_kg))
    lots_by_block = {
        bk: {pv: next(iter(vals)) for pv, vals in sorted(pvs.items()) if len(vals) == 1}
        for bk, pvs in pv_lots.items()
    }
    masses_by_block = {
        bk: {pv: next(iter(vals)) for pv, vals in sorted(pvs.items()) if len(vals) == 1}
        for bk, pvs in pv_masses.items()
    }
    return lots_by_block, masses_by_block


def _precheck_group_rules(
    members: Sequence[CandidateMember],
    versions: Sequence[ProductionVersion],
    config: RunConfig,
) -> tuple[list[str], list[str], list[dict[str, Any]], list[str]]:
    """Fast (<0.5s) coverage check for hard ``GroupRule`` constraints.

    Guarantees zero false positives: blocks of size <= 4 (including every
    1-FINI SEFI) are checked exhaustively across all line-feasible subsets and
    allowed ``(PV, line, strategy)`` combinations. Larger blocks are checked via
    singletons plus fast witness groups; any rule that eliminates a singleton on
    a large block without a passing witness is flagged with an explicit warning.
    """
    group_rules = [r for r in config.business_rules if isinstance(r, GroupRule)]
    if not group_rules or not members:
        return [], [], [], []

    by_block: dict[BlockKey, list[CandidateMember]] = defaultdict(list)
    for member in members:
        by_block[member.block_key].append(member)
    lots_by_block, masses_by_block = _block_pv_maps(versions)
    ratios = runner_ratios(members, config)
    sefi_stats = build_sefi_stats(members, config, ratios, versions=versions)
    cs_mode = config.cycle_stock_policy.mode
    factor = float(config.canonical_factor)

    def _pvs_for_subset(bk: BlockKey, subset: Sequence[CandidateMember]) -> list[tuple[str, float, float | None]]:
        lots_map = lots_by_block.get(bk, {})
        masses_map = masses_by_block.get(bk, {})
        if config.pv_mode is PVMode.FIXED:
            aliases = {m.fixed_pv for m in subset}
            if None in aliases or "" in aliases or len(aliases) != 1:
                return []
            pv_id = str(next(iter(aliases)))
            lot = lots_map.get(pv_id)
            if lot is None:
                supplied = {float(m.fixed_lot_litres) for m in subset if m.fixed_lot_litres}
                lot = next(iter(supplied)) if len(supplied) == 1 else None
            if lot is None or lot <= 0:
                return []
            return [(pv_id, lot, masses_map.get(pv_id))]
        return [(pv, lot, masses_map.get(pv)) for pv, lot in lots_map.items()]

    def _subset_allowed(bk: BlockKey, subset: Sequence[CandidateMember]) -> bool:
        common = set.intersection(*(set(m.eligible_lines) for m in subset))
        if not common:
            return False
        pvs = _pvs_for_subset(bk, subset)
        if not pvs:
            return False
        member_ids = tuple(sorted(m.fini_id for m in subset))
        common_lines = tuple(sorted(common))
        demand = sum(m.demand_litres for m in subset)
        pcks = {m.pck_code for m in subset}
        equal_pck = len(pcks) == 1 and None not in pcks and "" not in pcks
        strategies = (
            ("single",)
            if len(subset) == 1 or cs_mode == "single"
            else ("runner_multiple",)
            if cs_mode == "runner_multiple"
            else ("single", "runner_multiple")
        )
        lines_to_try = common_lines if config.assign_filling_lines else (None,)
        for pv_id, lot, lot_kg in pvs:
            eff_batch = lot * factor
            for line in lines_to_try:
                for strat in strategies:
                    cand = Candidate(
                        block_key=bk,
                        member_ids=member_ids,
                        pv_id=pv_id,
                        nominal_lot_litres=lot,
                        effective_batch_litres=eff_batch,
                        common_lines=common_lines,
                        group_demand_litres=demand,
                        matrix_exception_pairs=(),
                        equal_pck=equal_pck,
                        source_tiers=("precheck",),
                        membership_hash="",
                        candidate_hash="",
                        selected_line=line,
                        nominal_lot_kg=lot_kg,
                        cycle_stock_strategy=strat,
                    )
                    try:
                        if group_allowed(cand, subset, config, ratios, sefi_stats=sefi_stats):
                            return True
                    except ValueError:
                        continue
        return False

    uncovered_blocks: list[tuple[BlockKey, int, list[str]]] = []
    unverified_large_blocks: list[BlockKey] = []
    in_scope_rule_ids: set[str] = set()

    for bk in sorted(by_block):
        scoped_rules = [r for r in group_rules if in_scope(bk, r.scope)]
        if not scoped_rules:
            continue
        in_scope_rule_ids.update(r.constraint_id for r in scoped_rules)
        block_members = sorted(by_block[bk], key=lambda m: m.fini_id)
        n = len(block_members)
        cap = min(config.cap_for_block(*bk), n)
        if n <= 4:
            # Exhaustive per-member coverage check: 0 false positives.
            missing: list[str] = []
            for idx, m in enumerate(block_members):
                if _subset_allowed(bk, (m,)):
                    continue
                covered = False
                others = [o for j, o in enumerate(block_members) if j != idx]
                for extra_sz in range(1, cap):
                    for combo in combinations(others, extra_sz):
                        if _subset_allowed(bk, (m, *combo)):
                            covered = True
                            break
                    if covered:
                        break
                if not covered:
                    missing.append(m.fini_id)
            if missing:
                uncovered_blocks.append((bk, n, missing))
        else:
            # Fast witness check for larger blocks (avoid combinatorial blowup in <1s precheck).
            any_unverified = False
            for m in block_members:
                if _subset_allowed(bk, (m,)):
                    continue
                witness_ok = False
                for line in sorted(m.eligible_lines):
                    partners = sorted(
                        (o for o in block_members if o.fini_id != m.fini_id and line in o.eligible_lines),
                        key=lambda x: -x.demand_litres,
                    )
                    if partners and _subset_allowed(bk, (m, *partners[: max(0, cap - 1)])):
                        witness_ok = True
                        break
                    if partners and _subset_allowed(bk, (m, partners[0])):
                        witness_ok = True
                        break
                if not witness_ok:
                    any_unverified = True
                    break
            if any_unverified:
                unverified_large_blocks.append(bk)

    errors: list[str] = []
    warnings: list[str] = []
    diagnostics: list[dict[str, Any]] = []
    unchecked: list[str] = []

    if uncovered_blocks:
        singleton_uncov = [b for b in uncovered_blocks if b[1] == 1]
        multi_uncov = [b for b in uncovered_blocks if b[1] > 1]
        total_finis = sum(len(b[2]) for b in uncovered_blocks)
        sample_sefis = ", ".join(b[0][1] for b in uncovered_blocks[:8])
        if len(uncovered_blocks) > 8:
            sample_sefis += f" (+{len(uncovered_blocks) - 8} more)"
        rule_list = ", ".join(sorted(in_scope_rule_ids))
        errors.append(
            f"Hard group rule(s) ({rule_list}) leave {total_finis} FINI(s) across "
            f"{len(uncovered_blocks)} SEFI(s) with zero valid groups "
            f"({len(singleton_uncov)} single-FINI SEFI(s), {len(multi_uncov)} multi-FINI SEFI(s); "
            f"examples: {sample_sefis})."
        )
    if unverified_large_blocks:
        rule_list = ", ".join(sorted(in_scope_rule_ids))
        unchecked.extend(sorted(in_scope_rule_ids))
        sample_lg = ", ".join(bk[1] for bk in unverified_large_blocks[:5])
        warnings.append(
            f"Group rule(s) ({rule_list}) removed singletons on {len(unverified_large_blocks)} large SEFI(s) "
            f"(e.g. {sample_lg}) and could not be fully verified without full candidate generation; "
            "feasibility will be confirmed during optimization."
        )
    for rule in group_rules:
        if rule.constraint_id not in in_scope_rule_ids:
            continue
        diagnostics.append({
            "constraint_id": rule.constraint_id,
            "kind": rule.kind,
            "enforcement": rule.enforcement,
            "uncovered_sefi_count": len(uncovered_blocks),
            "uncovered_fini_count": sum(len(b[2]) for b in uncovered_blocks),
            "unverified_large_sefi_count": len(unverified_large_blocks),
            "status": "infeasible" if uncovered_blocks else "feasible",
        })
    return errors, warnings, diagnostics, unchecked


def _filling_roc_precheck_summary(
    members: Sequence[CandidateMember],
    versions: Sequence[ProductionVersion],
    config: RunConfig,
) -> dict[str, Any] | None:
    """Fast diagnostic breakdown when ``cycle_stock_policy.enforce_group_filling_roc`` is active."""
    if not config.cycle_stock_policy.enforce_group_filling_roc or not members:
        return None
    max_days = float(config.cycle_stock_policy.max_days)
    demand_days = float(config.demand_days)
    factor = float(config.canonical_factor)
    by_block: dict[BlockKey, list[CandidateMember]] = defaultdict(list)
    for member in members:
        by_block[member.block_key].append(member)
    lots_by_block, _ = _block_pv_maps(versions)

    singleton_total = 0
    singleton_unavoidable = 0
    singleton_pv_constrained = 0
    multi_total = 0
    multi_all_over = 0
    multi_line_or_cap_over = 0

    for bk, ms in sorted(by_block.items()):
        lots_map = lots_by_block.get(bk, {})
        if config.pv_mode is PVMode.FIXED:
            pv_lots = []
            for m in ms:
                if m.fixed_pv and m.fixed_pv in lots_map:
                    pv_lots.append(lots_map[m.fixed_pv])
                elif m.fixed_lot_litres and m.fixed_lot_litres > 0:
                    pv_lots.append(float(m.fixed_lot_litres))
        else:
            pv_lots = list(lots_map.values())
        if not pv_lots:
            continue
        min_lot = min(pv_lots)
        max_lot = max(pv_lots)
        eff_min = min_lot * factor
        eff_max = max_lot * factor
        if len(ms) == 1:
            singleton_total += 1
            r_min = wheel_roc_days(demand_days * eff_min / ms[0].demand_litres) or 1
            r_max = wheel_roc_days(demand_days * eff_max / ms[0].demand_litres) or 1
            if r_min > max_days:
                singleton_unavoidable += 1
            elif r_max > max_days:
                singleton_pv_constrained += 1
        else:
            multi_total += 1
            total_dem = sum(m.demand_litres for m in ms)
            r_all = wheel_roc_days(demand_days * eff_min / total_dem) or 1
            if r_all > max_days:
                multi_all_over += 1
            else:
                cap = config.cap_for_block(*bk)
                any_uncov = False
                for m in ms:
                    best_r = 10**9
                    for line in m.eligible_lines:
                        partners = sorted(
                            (o for o in ms if o.fini_id != m.fini_id and line in o.eligible_lines),
                            key=lambda x: -x.demand_litres,
                        )
                        dem = m.demand_litres + sum(o.demand_litres for o in partners[: max(0, cap - 1)])
                        r = wheel_roc_days(demand_days * eff_min / dem) or 1
                        if r < best_r:
                            best_r = r
                    if best_r > max_days:
                        any_uncov = True
                        break
                if any_uncov:
                    multi_line_or_cap_over += 1

    return {
        "max_days": max_days,
        "total_sefis": len(by_block),
        "singleton_sefis_total": singleton_total,
        "singleton_sefis_unavoidable": singleton_unavoidable,
        "singleton_sefis_pv_constrained": singleton_pv_constrained,
        "multi_fini_sefis_total": multi_total,
        "multi_fini_sefis_all_together_over_cap": multi_all_over,
        "multi_fini_sefis_line_or_cap_over_cap": multi_line_or_cap_over,
    }


def _check_singleton_milp_feasibility(
    units: Sequence[Mapping[str, Any]],
    simplexes: Sequence[Sequence[int]],
    decomposable_bounds: Sequence[tuple[SelectionBound, np.ndarray]],
    decomposable_balances: Sequence[tuple[UtilizationBalance, list[tuple[str, float, np.ndarray]]]],
    *,
    time_limit: float = _DISCRETE_MILP_TIME_LIMIT,
) -> str:
    """Solve a sound mixed-integer feasibility check: binary on 1-FINI components, continuous on multi-FINI.

    Because a 1-FINI component can never split across two PVs, constraining its
    variables to ``{0, 1}`` is mathematically exact (zero false positives) while
    tightening integrality gaps missed by the continuous LP relaxation.

    Returns ``"feasible"``, ``"infeasible"``, or ``"timeout"``.
    """
    num_units = len(units)
    singleton_cols = [i for i, u in enumerate(units) if u.get("singleton")]
    if not singleton_cols or num_units > _DISCRETE_MILP_MAX_UNITS:
        return "feasible"
    inf = highspy.kHighsInf
    milp = _build_simplex_lp(num_units, simplexes)
    milp.setOptionValue("time_limit", float(time_limit))
    milp.setOptionValue("mip_rel_gap", 0.0)
    col_arr = np.array(singleton_cols, dtype=np.int32)
    milp.changeColsIntegrality(len(col_arr), col_arr, np.full(len(col_arr), highspy.HighsVarType.kInteger))
    tol = 1e-5
    for rule, coeffs in decomposable_bounds:
        nz = np.flatnonzero(coeffs)
        if not len(nz):
            continue
        lo = -inf if rule.lower is None else float(rule.lower) - tol
        hi = inf if rule.upper is None else float(rule.upper) + tol
        milp.addRow(lo, hi, len(nz), nz.astype(np.int32), coeffs[nz])
    for rule, bucket_entries in decomposable_balances:
        if rule.enforcement != "hard":
            continue
        u_min_col = milp.getNumCol()
        u_max_col = u_min_col + 1
        milp.addVars(2, np.zeros(2), np.full(2, inf))
        for _, cap, coeffs in bucket_entries:
            scaled = coeffs / cap
            nz = np.flatnonzero(scaled)
            milp.addRow(-inf, 0.0, len(nz) + 1, np.append(nz.astype(np.int32), np.int32(u_max_col)), np.append(scaled[nz], -1.0))
            milp.addRow(0.0, inf, len(nz) + 1, np.append(nz.astype(np.int32), np.int32(u_min_col)), np.append(scaled[nz], -1.0))
        if rule.max_spread is not None:
            milp.addRow(-inf, float(rule.max_spread) + tol, 2, np.array([u_max_col, u_min_col], dtype=np.int32), np.array([1.0, -1.0]))
        if rule.max_utilization is not None:
            milp.addRow(-inf, float(rule.max_utilization) + tol, 1, np.array([u_max_col], dtype=np.int32), np.array([1.0]))
    milp.run()
    status = milp.getModelStatus()
    if status == highspy.HighsModelStatus.kInfeasible:
        return "infeasible"
    if status == highspy.HighsModelStatus.kOptimal or milp.getInfo().primal_solution_status == 2:
        return "feasible"
    return "timeout"


def _runner_basis_discrepancy_warning(
    members: Sequence[CandidateMember],
    versions: Sequence[ProductionVersion],
    config: RunConfig,
    group_rules: Sequence[GroupRule],
) -> str | None:
    """Warn when OPTIMIZED + runner_basis='reference' disagrees with candidate_pv on runner rules."""
    if config.pv_mode is not PVMode.OPTIMIZED or config.runner_basis != "reference":
        return None
    if not any(_expr_uses_field_prefix(r.when, ("member.runner",)) or _expr_uses_field_prefix(r.assertion, ("member.runner",)) for r in group_rules):
        return None
    lots_by_block, _ = _block_pv_maps(versions)
    ratios = runner_ratios(members, config)
    cand_cfg = config.model_copy(update={"runner_basis": "candidate_pv"})
    diff_count = 0
    for m in members:
        pvs = lots_by_block.get(m.block_key, {})
        if len(pvs) < 2:
            continue
        max_batch = max(pvs.values()) * float(config.canonical_factor)
        ratio = ratios.get((*m.block_key, m.fini_id))
        ref_cls = classify(runner_coverage(m, config), ratio, config.runner_thresholds)
        cand_cls = classify(runner_coverage(m, cand_cfg, max_batch), ratio, config.runner_thresholds)
        if ref_cls != cand_cls:
            diff_count += 1
    if diff_count:
        return (
            f"Runner-basis note: {diff_count} FINI(s) on multi-PV SEFIs change runner class between "
            "workbook reference RoC (runner_basis='reference') and candidate PV RoC (runner_basis='candidate_pv')."
        )
    return None


def precheck_rules(
    inputs: Any,
    config: RunConfig,
    *,
    rounding_margin: float = DEFAULT_ROUNDING_MARGIN,
    predicates: Sequence[Any] = (),
) -> dict[str, Any]:
    """Run the <1s aggregate LP feasibility, GroupRule coverage & tank-envelope pre-check.

    Args:
        inputs: ``CanonicalInputs`` (modeled members and production versions).
        config: Effective ``RunConfig`` holding ``business_rules`` and calendar/PV settings.
        rounding_margin: Relative LP-slack threshold above which hard-rule
            infeasibility is considered blocking (default ``0.05`` = 5%).

    Returns:
        Structured dictionary containing ``applicable``, ``status``
        (``"feasible" | "borderline" | "infeasible" | "not_applicable"``),
        ``feasible``, ``blocking``, ``elapsed_seconds``, ``errors``, ``warnings``,
        ``rule_diagnostics``, ``buckets``, ``min_achievable_peak_pct``,
        ``min_achievable_spread_pct``, ``soft_balance_diagnostics``,
        ``non_decomposable_rules``, ``filling_roc_summary``, and ``summary``.
    """
    started = time.perf_counter()
    coupled_rules = [
        rule
        for rule in config.business_rules
        if isinstance(rule, (SelectionBound, UtilizationBalance))
    ]
    group_rules = [
        rule
        for rule in config.business_rules
        if isinstance(rule, GroupRule)
    ]
    has_filling_roc_cap = bool(config.cycle_stock_policy.enforce_group_filling_roc)
    if not coupled_rules and not group_rules and not has_filling_roc_cap:
        return {
            "applicable": False,
            "status": "not_applicable",
            "feasible": True,
            "blocking": False,
            "elapsed_seconds": 0.0,
            "errors": [],
            "warnings": [],
            "rule_diagnostics": [],
            "buckets": [],
            "min_achievable_peak_pct": None,
            "min_achievable_spread_pct": None,
            "soft_balance_diagnostics": [],
            "non_decomposable_rules": [],
            "fully_verified": True,
            "uncovered_tank_pvs": [],
            "filling_roc_summary": None,
            "summary": "",
        }

    members = inputs.members_for(config)
    group_errors, group_warnings, group_diags, unchecked_group_rules = _precheck_group_rules(
        members, inputs.production_versions, config
    )
    if config.pv_mode is PVMode.FIXED and group_errors and any(
        _expr_uses_field_prefix(r.assertion, ("group.pv_",)) or _expr_uses_field_prefix(r.when, ("group.pv_", "sefi.max_pv_"))
        for r in group_rules
    ):
        group_warnings.append(
            "PV mode is FIXED while a group rule constrains PV lot size; switch pv_mode to OPTIMIZED "
            "if the SEFI catalog contains larger/eligible production versions."
        )
    runner_basis_note = _runner_basis_discrepancy_warning(members, inputs.production_versions, config, group_rules)
    if runner_basis_note:
        group_warnings.append(runner_basis_note)
    filling_roc_summary = _filling_roc_precheck_summary(
        members, inputs.production_versions, config
    )
    filling_roc_note = ""
    if filling_roc_summary is not None:
        unavoidable_total = (
            filling_roc_summary["singleton_sefis_unavoidable"]
            + filling_roc_summary["multi_fini_sefis_all_together_over_cap"]
            + filling_roc_summary["multi_fini_sefis_line_or_cap_over_cap"]
        )
        filling_roc_note = (
            f"Filling-RoC cap (<= {filling_roc_summary['max_days']:g} days) active across "
            f"{filling_roc_summary['total_sefis']} SEFIs: "
            f"{filling_roc_summary['singleton_sefis_unavoidable']} single-FINI SEFI(s) and "
            f"{filling_roc_summary['multi_fini_sefis_all_together_over_cap'] + filling_roc_summary['multi_fini_sefis_line_or_cap_over_cap']} "
            f"multi-FINI SEFI(s) ({filling_roc_summary['multi_fini_sefis_all_together_over_cap']} low-demand + "
            f"{filling_roc_summary['multi_fini_sefis_line_or_cap_over_cap']} line/group-size constrained) "
            f"require minimal exceeding groups ({unavoidable_total} SEFIs total)."
        )

    units, simplexes, pruned_errors = _block_pv_units(
        members, inputs.production_versions, config, predicates=predicates
    )
    if pruned_errors and not group_errors:
        group_errors.extend(pruned_errors[:5])
    num_units = len(units)
    if num_units == 0 or not coupled_rules:
        any_grp_blocking = bool(group_errors)
        status = "infeasible" if any_grp_blocking else "feasible"
        summary_text = " ".join(part for part in (filling_roc_note,) if part)
        if any_grp_blocking:
            summary_text = " ".join(part for part in (group_errors[0], summary_text) if part)
        return {
            "applicable": bool(group_rules or has_filling_roc_cap or bool(pruned_errors)),
            "status": status if (group_rules or has_filling_roc_cap or bool(pruned_errors)) else "not_applicable",
            "feasible": not any_grp_blocking,
            "blocking": any_grp_blocking,
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "errors": list(group_errors),
            "warnings": list(group_warnings),
            "rule_diagnostics": list(group_diags),
            "buckets": [],
            "min_achievable_peak_pct": None,
            "min_achievable_spread_pct": None,
            "soft_balance_diagnostics": [],
            "non_decomposable_rules": list(unchecked_group_rules),
            "fully_verified": not bool(unchecked_group_rules),
            "uncovered_tank_pvs": [],
            "filling_roc_summary": filling_roc_summary,
            "summary": summary_text,
        }

    # 1. Classify and evaluate every SelectionBound and UtilizationBalance rule.
    non_decomposable: list[str] = []
    decomposable_bounds: list[tuple[SelectionBound, np.ndarray]] = []
    decomposable_balances: list[tuple[UtilizationBalance, list[tuple[str, float, np.ndarray]]]] = []

    for rule in coupled_rules:
        if isinstance(rule, SelectionBound):
            if not is_pv_demand_linear(rule.measure):
                non_decomposable.append(rule.constraint_id)
                continue
            coeffs = _eval_coeffs(rule.measure, rule.scope, units)
            if coeffs is None:
                non_decomposable.append(rule.constraint_id)
                continue
            decomposable_bounds.append((rule, coeffs))
        else:
            bucket_entries: list[tuple[str, float, np.ndarray]] = []
            ok = True
            for bucket in rule.buckets:
                if not is_pv_demand_linear(bucket.measure):
                    ok = False
                    break
                coeffs = _eval_coeffs(bucket.measure, rule.scope, units)
                if coeffs is None:
                    ok = False
                    break
                bucket_entries.append((bucket.label, float(bucket.capacity), coeffs))
            if not ok:
                non_decomposable.append(rule.constraint_id)
                continue
            decomposable_balances.append((rule, bucket_entries))

    if not decomposable_bounds and not decomposable_balances:
        any_grp_blocking = bool(group_errors)
        all_non_dec = list(dict.fromkeys([*non_decomposable, *unchecked_group_rules]))
        has_any = bool(group_rules or has_filling_roc_cap or non_decomposable)
        non_dec_warnings = list(group_warnings)
        if non_decomposable:
            non_dec_warnings.append(
                f"Pre-check could not verify non-PV-linear rule(s) ({', '.join(non_decomposable)}); "
                "those will be checked during optimization."
            )
        summary_text = " ".join(part for part in (group_errors[0] if group_errors else "", filling_roc_note) if part)
        status = (
            "infeasible"
            if any_grp_blocking
            else "unverified"
            if non_decomposable
            else "feasible"
        ) if has_any else "not_applicable"
        return {
            "applicable": has_any,
            "status": status,
            "feasible": not any_grp_blocking,
            "blocking": any_grp_blocking,
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "errors": list(group_errors),
            "warnings": non_dec_warnings,
            "rule_diagnostics": list(group_diags),
            "buckets": [],
            "min_achievable_peak_pct": None,
            "min_achievable_spread_pct": None,
            "soft_balance_diagnostics": [],
            "non_decomposable_rules": all_non_dec,
            "fully_verified": not bool(all_non_dec),
            "uncovered_tank_pvs": [],
            "filling_roc_summary": filling_roc_summary,
            "summary": summary_text,
        }

    # 2. Identify non-negative capacity buckets for envelope + min-peak/min-spread analysis.
    #    Deduplicate by rounded coeff fingerprint (registering UtilizationBalance buckets
    #    first, since they carry true physical capacities like 12/5/4/3/2 rather than an
    #    85% SelectionBound cap like 10.2/4.25/3.4/2.55/1.7 over the exact same tank range).
    buckets_raw: list[dict[str, Any]] = []
    seen_buckets: set[bytes] = set()

    def register_bucket(label: str, capacity: float, coeffs: np.ndarray, rule_id: str) -> None:
        key = np.round(coeffs, 8).tobytes()
        if key in seen_buckets:
            return
        seen_buckets.add(key)
        buckets_raw.append({
            "label": label,
            "rule_id": rule_id,
            "capacity": float(capacity),
            "coeffs": coeffs,
        })

    for rule, bucket_entries in decomposable_balances:
        for label, cap, coeffs in bucket_entries:
            if cap > 0 and float(coeffs.min()) >= -1e-9:
                register_bucket(label, cap, coeffs, rule.constraint_id)

    for rule, coeffs in decomposable_bounds:
        if rule.upper is not None and rule.upper > 0 and float(coeffs.min()) >= -1e-9:
            register_bucket(rule.constraint_id, float(rule.upper), coeffs, rule.constraint_id)

    # 3. Solve Phase-I simultaneous feasibility LP over all HARD rules (SelectionBound + hard UtilizationBalance).
    #    For non-negative upper-only SelectionBounds, also solve a sound RoC-rounding lower-bound LP
    #    (exact on 1-FINI and 2-FINI components, 1/(raw_roc+0.5) on >=3-FINI) so integer-day RoC
    #    rounding never triggers false positives while genuine violations > 1e-5 are strictly blocked.
    inf = highspy.kHighsInf

    def _run_phase1_lp(use_min_bounds: bool) -> tuple[np.ndarray, list[tuple[SelectionBound, np.ndarray, int, int]], list[tuple[UtilizationBalance, list[tuple[str, float, np.ndarray]], int | None, int | None, int, int]]]:
        lp = _build_simplex_lp(num_units, simplexes)
        b_slacks: list[tuple[SelectionBound, np.ndarray, int, int]] = []
        for rule, coeffs in decomposable_bounds:
            c_use = coeffs
            if use_min_bounds and rule.lower is None and rule.upper is not None and float(coeffs.min()) >= -1e-9:
                alt = _eval_coeffs(rule.measure, rule.scope, units, values_key="min_group_values")
                if alt is not None:
                    c_use = alt
            nz = np.flatnonzero(c_use)
            row_idx = lp.getNumRow()
            lo = -inf if rule.lower is None else float(rule.lower)
            hi = inf if rule.upper is None else float(rule.upper)
            lp.addRow(lo, hi, len(nz), nz.astype(np.int32), c_use[nz])
            base = lp.getNumCol()
            lp.addVars(2, np.zeros(2), np.full(2, inf))
            lp.changeColsCost(2, np.array([base, base + 1], dtype=np.int32), np.array([1.0, 1.0]))
            lp.changeCoeff(row_idx, base, -1.0)
            lp.changeCoeff(row_idx, base + 1, 1.0)
            b_slacks.append((rule, c_use, base, base + 1))

        h_slacks: list[tuple[UtilizationBalance, list[tuple[str, float, np.ndarray]], int | None, int | None, int, int]] = []
        for rule, bucket_entries in decomposable_balances:
            if rule.enforcement != "hard":
                continue
            u_min_col = lp.getNumCol()
            u_max_col = u_min_col + 1
            lp.addVars(2, np.zeros(2), np.full(2, inf))
            for _, cap, coeffs in bucket_entries:
                scaled = coeffs / cap
                nz = np.flatnonzero(scaled)
                cols_hi = np.append(nz.astype(np.int32), np.int32(u_max_col))
                vals_hi = np.append(scaled[nz], -1.0)
                lp.addRow(-inf, 0.0, len(cols_hi), cols_hi, vals_hi)
                cols_lo = np.append(nz.astype(np.int32), np.int32(u_min_col))
                vals_lo = np.append(scaled[nz], -1.0)
                lp.addRow(0.0, inf, len(cols_lo), cols_lo, vals_lo)
            spread_slack = None
            if rule.max_spread is not None:
                spread_slack = lp.getNumCol()
                lp.addVars(1, np.zeros(1), np.array([inf]))
                lp.changeColsCost(1, np.array([spread_slack], dtype=np.int32), np.array([1.0]))
                lp.addRow(
                    -inf,
                    float(rule.max_spread),
                    3,
                    np.array([u_max_col, u_min_col, spread_slack], dtype=np.int32),
                    np.array([1.0, -1.0, -1.0]),
                )
            peak_slack = None
            if rule.max_utilization is not None:
                peak_slack = lp.getNumCol()
                lp.addVars(1, np.zeros(1), np.array([inf]))
                lp.changeColsCost(1, np.array([peak_slack], dtype=np.int32), np.array([1.0]))
                lp.addRow(
                    -inf,
                    float(rule.max_utilization),
                    2,
                    np.array([u_max_col, peak_slack], dtype=np.int32),
                    np.array([1.0, -1.0]),
                )
            h_slacks.append((rule, bucket_entries, spread_slack, peak_slack, u_min_col, u_max_col))
        lp.run()
        return np.asarray(lp.getSolution().col_value), b_slacks, h_slacks

    sol_vals, bound_slack_cols, hard_balance_slacks = _run_phase1_lp(use_min_bounds=False)
    x_vals = sol_vals[:num_units]
    has_nominal_slack = any(
        float(sol_vals[s_up] + sol_vals[s_lo]) > _ZERO_TOL for _, _, s_up, s_lo in bound_slack_cols
    )
    min_bound_slacks: dict[str, float] = {}
    if has_nominal_slack and config.pv_mode is PVMode.OPTIMIZED:
        min_sol, min_b_slacks, _ = _run_phase1_lp(use_min_bounds=True)
        for rule, _, s_up, s_lo in min_b_slacks:
            min_bound_slacks[rule.constraint_id] = float(min_sol[s_up] + min_sol[s_lo])

    rule_diagnostics: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    any_blocking = False
    any_borderline = False

    # Compute individual physical ceilings for bounds that carry positive slack.
    for rule, coeffs, s_up, s_lo in bound_slack_cols:
        excess = float(sol_vals[s_up])
        shortfall = float(sol_vals[s_lo])
        slack = excess + shortfall
        achieved = float(coeffs @ x_vals)
        max_possible = float(sum(max(coeffs[idx] for idx in group) for group in simplexes))
        min_possible = float(sum(min(coeffs[idx] for idx in group) for group in simplexes))
        max_mag = max(abs(max_possible), abs(min_possible), 1.0)
        rel_viol = _relative_violation(slack, rule.lower, rule.upper, max_mag)
        eligible_blocks = sum(1 for group in simplexes if any(coeffs[idx] > 1e-9 for idx in group))
        impossible_lower = (
            rule.lower is not None
            and rule.lower > _ZERO_TOL
            and (eligible_blocks == 0 or max_possible < float(rule.lower) * (1.0 - rounding_margin) - _ZERO_TOL)
        )
        impossible_upper = (
            rule.upper is not None
            and rule.upper <= _ZERO_TOL
            and float(coeffs.min()) >= -1e-9
            and excess > _ZERO_TOL
        )
        if impossible_upper:
            rel_viol = max(rel_viol, 1.0)
        # If the sound integer-day RoC lower bound clears the upper cap (slack <= 1e-5),
        # integer-day rounding can still satisfy the rule -> borderline warning instead of false block.
        min_slack = min_bound_slacks.get(rule.constraint_id, slack)
        saved_by_roc_rounding = (
            config.pv_mode is PVMode.OPTIMIZED
            and rule.lower is None
            and rule.upper is not None
            and slack > _ZERO_TOL
            and min_slack <= 1e-5
            and not impossible_upper
        )
        blocking_rule = (
            (slack > _ZERO_TOL and rel_viol > rounding_margin and not saved_by_roc_rounding)
            or impossible_lower
            or impossible_upper
            or (config.pv_mode is PVMode.FIXED and slack > 1e-5)
        )
        borderline_rule = (not blocking_rule) and (slack > _ZERO_TOL)
        any_blocking = any_blocking or blocking_rule
        any_borderline = any_borderline or borderline_rule
        diag = {
            "constraint_id": rule.constraint_id,
            "kind": rule.kind,
            "enforcement": rule.enforcement,
            "lower": rule.lower,
            "upper": rule.upper,
            "achieved_lp_load": round(achieved, 4),
            "min_physical_load": round(min_possible, 4),
            "max_physical_load": round(max_possible, 4),
            "slack": round(slack, 4),
            "relative_violation": round(rel_viol, 4),
            "status": "infeasible" if blocking_rule else "borderline" if borderline_rule else "feasible",
        }
        rule_diagnostics.append(diag)
        if blocking_rule:
            if excess > shortfall and rule.upper is not None:
                errors.append(
                    f"Rule {rule.constraint_id} is mathematically infeasible: best achievable LP load is "
                    f"{achieved:.2f} vs upper bound {rule.upper:g} (excess {excess:.2f}, {rel_viol * 100:.1f}% over limit)."
                )
            elif rule.lower is not None:
                errors.append(
                    f"Rule {rule.constraint_id} is mathematically infeasible: maximum achievable LP load is "
                    f"{achieved:.2f} (physical ceiling {max_possible:.2f}) vs lower bound {rule.lower:g} "
                    f"(shortfall {shortfall:.2f})."
                )
        elif borderline_rule:
            warnings.append(
                f"Rule {rule.constraint_id} is borderline in aggregate LP pre-check "
                f"(achieved {achieved:.2f}, slack {slack:.2f}, within {rounding_margin * 100:.0f}% rounding margin)."
            )

    for rule, bucket_entries, spread_col, peak_col, u_min_col, u_max_col in hard_balance_slacks:
        s_spread = float(sol_vals[spread_col]) if spread_col is not None else 0.0
        s_peak = float(sol_vals[peak_col]) if peak_col is not None else 0.0
        slack = s_spread + s_peak
        achieved_spread = float(sol_vals[u_max_col] - sol_vals[u_min_col])
        achieved_peak = float(sol_vals[u_max_col])
        blocking_rule = (slack > rounding_margin) or (config.pv_mode is PVMode.FIXED and slack > 1e-5)
        borderline_rule = (not blocking_rule) and (slack > _ZERO_TOL)
        any_blocking = any_blocking or blocking_rule
        any_borderline = any_borderline or borderline_rule
        rule_diagnostics.append({
            "constraint_id": rule.constraint_id,
            "kind": rule.kind,
            "enforcement": rule.enforcement,
            "max_spread": rule.max_spread,
            "max_utilization": rule.max_utilization,
            "achieved_spread_pct": round(achieved_spread * 100.0, 2),
            "achieved_peak_pct": round(achieved_peak * 100.0, 2),
            "slack": round(slack, 4),
            "relative_violation": round(slack, 4),
            "status": "infeasible" if blocking_rule else "borderline" if borderline_rule else "feasible",
        })
        if blocking_rule:
            errors.append(
                f"Hard balance rule {rule.constraint_id} is mathematically infeasible: "
                f"best achievable spread is {achieved_spread * 100:.1f} pp and peak is {achieved_peak * 100:.1f}% "
                f"(switch enforcement to 'soft' or relax bounds)."
            )
        elif borderline_rule:
            warnings.append(
                f"Hard balance rule {rule.constraint_id} is borderline in aggregate LP pre-check "
                f"(spread {achieved_spread * 100:.1f} pp, peak {achieved_peak * 100:.1f}%)."
            )

    # 3b. If the continuous LP did not already block, run a sound mixed-integer feasibility check
    #     (binary on 1-FINI components, continuous on multi-FINI) using the sound RoC lower-bound
    #     coefficients for upper-only bounds so feasibility is monotone with zero false positives.
    if not any_blocking and (bound_slack_cols or hard_balance_slacks):
        has_fractional_singleton = any(
            units[i].get("singleton") and 1e-4 < float(x_vals[i]) < 1.0 - 1e-4
            for i in range(num_units)
        )
        if has_fractional_singleton or any_borderline:
            milp_bounds: list[tuple[SelectionBound, np.ndarray]] = []
            for rule, coeffs in decomposable_bounds:
                c_use = coeffs
                if (
                    config.pv_mode is PVMode.OPTIMIZED
                    and rule.lower is None
                    and rule.upper is not None
                    and float(coeffs.min()) >= -1e-9
                ):
                    alt = _eval_coeffs(rule.measure, rule.scope, units, values_key="min_group_values")
                    if alt is not None:
                        c_use = alt
                milp_bounds.append((rule, c_use))
            milp_status = _check_singleton_milp_feasibility(
                units, simplexes, milp_bounds, decomposable_balances
            )
            if milp_status == "infeasible":
                any_blocking = True
                errors.append(
                    "Discrete pre-check proved no integer PV assignment for 1-FINI components can simultaneously "
                    "satisfy the hard tank/capacity rules (the continuous LP only succeeded by splitting 1-FINI blocks)."
                )
            elif milp_status == "timeout":
                warnings.append(
                    f"Discrete 1-FINI pre-check hit its {_DISCRETE_MILP_TIME_LIMIT:g}s time limit; "
                    "LP feasibility is reported, but tight integer combinations may still fail during optimization."
                )

    # 3c. Human-proof tank bucket coverage check: warn if active PVs fall outside all tank buckets.
    uncovered_tank_pvs: list[dict[str, Any]] = []
    if len(buckets_raw) >= 2:
        covered = np.zeros(num_units, dtype=bool)
        for b in buckets_raw:
            covered |= b["coeffs"] > 1e-9
        uncovered_by_lot: dict[float, set[BlockKey]] = defaultdict(set)
        for i, unit in enumerate(units):
            if not covered[i] and unit["daily_demand"] > 0:
                lot_val = round(float(unit["group_values"]["pv_lot_litres"]), 2)
                uncovered_by_lot[lot_val].add(unit["block_key"])
        if uncovered_by_lot:
            uncovered_tank_pvs = [
                {"pv_lot_litres": lot, "sefi_count": len(sefis)}
                for lot, sefis in sorted(uncovered_by_lot.items())
            ]
            sample_lots = ", ".join(f"{item['pv_lot_litres']:g} L ({item['sefi_count']} SEFIs)" for item in uncovered_tank_pvs[:5])
            warnings.append(
                f"Tank bucket coverage gap: {len(uncovered_tank_pvs)} active PV lot size(s) fall outside all "
                f"configured tank buckets ({sample_lots}). Add or widen bucket ranges (e.g. open upper tail) "
                "so new PVs cannot bypass tank capacity limits."
            )

    # 4. Compute per-bucket [min%, max%] envelopes and portfolio min-peak / min-spread.
    bucket_summaries: list[dict[str, Any]] = []
    min_peak_pct: float | None = None
    min_spread_pct: float | None = None
    if buckets_raw:
        # Subject to individual bucket capacity ceilings (L_k <= C_k) and any active
        # hard SelectionBound caps (e.g. 85% caps over the same tank buckets), check
        # achievable utilization ranges.
        cap_rows = [
            (b["coeffs"], float(b["capacity"]))
            for b in buckets_raw
        ] + [
            (coeffs, float(rule.upper))
            for rule, coeffs in decomposable_bounds
            if rule.upper is not None and rule.upper > 0 and float(coeffs.min()) >= -1e-9
        ]
        env_lp = _build_simplex_lp(num_units, simplexes)
        for c_vec, c_cap in cap_rows:
            nz = np.flatnonzero(c_vec)
            if len(nz):
                env_lp.addRow(-inf, c_cap, len(nz), nz.astype(np.int32), c_vec[nz])
        # Verify whether the pure capacity caps themselves are feasible; if not, drop caps for raw physical range.
        env_lp.run()
        caps_feasible = env_lp.getModelStatus() == highspy.HighsModelStatus.kOptimal
        if not caps_feasible:
            env_lp = _build_simplex_lp(num_units, simplexes)
        all_cols = np.arange(num_units, dtype=np.int32)
        for b in buckets_raw:
            coeffs = b["coeffs"]
            cap = b["capacity"]
            eligible_blocks: set[BlockKey] = set()
            eligible_daily_l = 0.0
            for group in simplexes:
                if any(coeffs[idx] > 1e-9 for idx in group):
                    eligible_blocks.add(units[group[0]]["block_key"])
                    eligible_daily_l += float(units[group[0]]["daily_demand"])
            eligible_sefis = len(eligible_blocks)
            env_lp.changeColsCost(num_units, all_cols, coeffs)
            env_lp.run()
            min_load = float(env_lp.getInfo().objective_function_value) if env_lp.getInfo().primal_solution_status == 2 else 0.0
            env_lp.changeColsCost(num_units, all_cols, -coeffs)
            env_lp.run()
            max_load = -float(env_lp.getInfo().objective_function_value) if env_lp.getInfo().primal_solution_status == 2 else 0.0
            bucket_summaries.append({
                "label": b["label"],
                "rule_id": b["rule_id"],
                "capacity": round(cap, 4),
                "eligible_sefi_count": eligible_sefis,
                "eligible_daily_demand_litres": round(eligible_daily_l, 2),
                "min_load": round(max(0.0, min_load), 4),
                "max_load": round(max(0.0, max_load), 4),
                "min_utilization_pct": round(100.0 * max(0.0, min_load) / cap, 2),
                "max_utilization_pct": round(100.0 * max(0.0, max_load) / cap, 2),
            })

        if len(buckets_raw) >= 2:
            # Min-peak utilization LP: minimize U s.t. L_k / C_k <= U.
            peak_lp = _build_simplex_lp(num_units, simplexes)
            u_col = peak_lp.getNumCol()
            peak_lp.addVars(1, np.zeros(1), np.array([inf]))
            peak_lp.changeColsCost(1, np.array([u_col], dtype=np.int32), np.array([1.0]))
            for b in buckets_raw:
                scaled = b["coeffs"] / b["capacity"]
                nz = np.flatnonzero(scaled)
                cols = np.append(nz.astype(np.int32), np.int32(u_col))
                vals = np.append(scaled[nz], -1.0)
                peak_lp.addRow(-inf, 0.0, len(cols), cols, vals)
            peak_lp.run()
            if peak_lp.getInfo().primal_solution_status == 2:
                min_peak_pct = round(100.0 * float(peak_lp.getInfo().objective_function_value), 2)

            # Min-spread LP: minimize u_max - u_min s.t. u_min <= L_k / C_k <= u_max (and caps if feasible).
            spread_lp = _build_simplex_lp(num_units, simplexes)
            u_min = spread_lp.getNumCol()
            u_max = u_min + 1
            spread_lp.addVars(2, np.zeros(2), np.full(2, inf))
            spread_lp.changeColsCost(2, np.array([u_min, u_max], dtype=np.int32), np.array([-1.0, 1.0]))
            if caps_feasible:
                for c_vec, c_cap in cap_rows:
                    nz = np.flatnonzero(c_vec)
                    if len(nz):
                        spread_lp.addRow(-inf, c_cap, len(nz), nz.astype(np.int32), c_vec[nz])
            for b in buckets_raw:
                scaled = b["coeffs"] / b["capacity"]
                nz = np.flatnonzero(scaled)
                cols_hi = np.append(nz.astype(np.int32), np.int32(u_max))
                vals_hi = np.append(scaled[nz], -1.0)
                spread_lp.addRow(-inf, 0.0, len(cols_hi), cols_hi, vals_hi)
                cols_lo = np.append(nz.astype(np.int32), np.int32(u_min))
                vals_lo = np.append(scaled[nz], -1.0)
                spread_lp.addRow(0.0, inf, len(cols_lo), cols_lo, vals_lo)
            spread_lp.run()
            if spread_lp.getInfo().primal_solution_status == 2:
                min_spread_pct = round(100.0 * max(0.0, float(spread_lp.getInfo().objective_function_value)), 2)

    # 5. Evaluate SOFT UtilizationBalance rules to predict expected elastic slack.
    soft_balance_diagnostics: list[dict[str, Any]] = []
    for rule, bucket_entries in decomposable_balances:
        if rule.enforcement != "soft":
            continue
        soft_lp = _build_simplex_lp(num_units, simplexes)
        # Include hard SelectionBound caps if they are feasible.
        if not any_blocking:
            for b_rule, coeffs in decomposable_bounds:
                nz = np.flatnonzero(coeffs)
                if len(nz):
                    lo = -inf if b_rule.lower is None else float(b_rule.lower)
                    hi = inf if b_rule.upper is None else float(b_rule.upper)
                    soft_lp.addRow(lo, hi, len(nz), nz.astype(np.int32), coeffs[nz])
        u_min_c = soft_lp.getNumCol()
        u_max_c = u_min_c + 1
        soft_lp.addVars(2, np.zeros(2), np.full(2, inf))
        for _, cap, coeffs in bucket_entries:
            scaled = coeffs / cap
            nz = np.flatnonzero(scaled)
            soft_lp.addRow(-inf, 0.0, len(nz) + 1, np.append(nz.astype(np.int32), np.int32(u_max_c)), np.append(scaled[nz], -1.0))
            soft_lp.addRow(0.0, inf, len(nz) + 1, np.append(nz.astype(np.int32), np.int32(u_min_c)), np.append(scaled[nz], -1.0))
        s_spread_c = None
        if rule.max_spread is not None:
            s_spread_c = soft_lp.getNumCol()
            soft_lp.addVars(1, np.zeros(1), np.array([inf]))
            soft_lp.changeColsCost(1, np.array([s_spread_c], dtype=np.int32), np.array([1.0]))
            soft_lp.addRow(-inf, float(rule.max_spread), 3,
                           np.array([u_max_c, u_min_c, s_spread_c], dtype=np.int32),
                           np.array([1.0, -1.0, -1.0]))
        s_peak_c = None
        if rule.max_utilization is not None:
            s_peak_c = soft_lp.getNumCol()
            soft_lp.addVars(1, np.zeros(1), np.array([inf]))
            soft_lp.changeColsCost(1, np.array([s_peak_c], dtype=np.int32), np.array([1.0]))
            soft_lp.addRow(-inf, float(rule.max_utilization), 2,
                           np.array([u_max_c, s_peak_c], dtype=np.int32),
                           np.array([1.0, -1.0]))
        soft_lp.run()
        if soft_lp.getInfo().primal_solution_status == 2:
            vals = np.asarray(soft_lp.getSolution().col_value)
            achieved_spread = float(vals[u_max_c] - vals[u_min_c])
            achieved_peak = float(vals[u_max_c])
            s_sp = float(vals[s_spread_c]) if s_spread_c is not None else 0.0
            s_pk = float(vals[s_peak_c]) if s_peak_c is not None else 0.0
            soft_diag = {
                "constraint_id": rule.constraint_id,
                "max_spread_pct": round(rule.max_spread * 100.0, 2) if rule.max_spread is not None else None,
                "max_utilization_pct": round(rule.max_utilization * 100.0, 2) if rule.max_utilization is not None else None,
                "min_achievable_spread_pct": round(achieved_spread * 100.0, 2),
                "min_achievable_peak_pct": round(achieved_peak * 100.0, 2),
                "expected_spread_slack_pct": round(s_sp * 100.0, 2),
                "expected_peak_slack_pct": round(s_pk * 100.0, 2),
            }
            soft_balance_diagnostics.append(soft_diag)
            if s_sp > 1e-3 or s_pk > 1e-3:
                warnings.append(
                    f"Soft balance rule {rule.constraint_id} will use elastic slack: best achievable "
                    f"spread is {achieved_spread * 100:.1f} pp and peak is {achieved_peak * 100:.1f}% "
                    f"(the optimizer will solve at the best achievable balance without failing)."
                )

    # 6. Assemble planner-readable summary, merge GroupRule diagnostics, and add tightness warning.
    if group_errors:
        errors.extend(group_errors)
        any_blocking = True
    if group_warnings:
        warnings.extend(group_warnings)
    if group_diags:
        rule_diagnostics.extend(group_diags)
    all_non_decomposable = list(dict.fromkeys([*non_decomposable, *unchecked_group_rules]))

    status = "infeasible" if any_blocking else "borderline" if any_borderline else "feasible"
    summary_parts: list[str] = []
    if min_peak_pct is not None and min_spread_pct is not None:
        summary_parts.append(
            f"Minimum achievable uniform peak utilization across {len(buckets_raw)} buckets is "
            f"{min_peak_pct:.1f}%; minimum achievable spread across all buckets is {min_spread_pct:.1f} pp."
        )
        if not any_blocking and min_peak_pct > 97.0:
            warnings.append(
                f"Tank capacities are very tight: minimum achievable peak utilization is {min_peak_pct:.1f}% "
                "(< 3% headroom)."
            )
    if filling_roc_note:
        summary_parts.append(filling_roc_note)
    if any_blocking and summary_parts and not group_errors:
        errors.append(summary_parts[0])
    if non_decomposable:
        warnings.append(
            f"Pre-check skipped non-PV-linear rule(s) ({', '.join(non_decomposable)}); "
            "those will be checked during optimization."
        )

    return {
        "applicable": True,
        "status": status,
        "feasible": not any_blocking and not any_borderline,
        "blocking": any_blocking,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "errors": errors,
        "warnings": warnings,
        "rule_diagnostics": rule_diagnostics,
        "buckets": bucket_summaries,
        "min_achievable_peak_pct": min_peak_pct,
        "min_achievable_spread_pct": min_spread_pct,
        "soft_balance_diagnostics": soft_balance_diagnostics,
        "non_decomposable_rules": all_non_decomposable,
        "fully_verified": not bool(all_non_decomposable),
        "uncovered_tank_pvs": uncovered_tank_pvs,
        "filling_roc_summary": filling_roc_summary,
        "summary": " ".join(summary_parts),
    }
