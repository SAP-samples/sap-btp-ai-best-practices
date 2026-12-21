"""Interpret finite business expressions over canonical candidate facts; never eval code."""

from __future__ import annotations

import math
import operator

import numpy as np

from production_wheel.rule_models import Expression, GroupRule, SelectionBound, UtilizationBalance
from production_wheel.runners import block_minimum, classify, sefi_ratio


def in_scope(block, scope):
    """Return whether a plant/SEFI identity matches the rule's explicit scope."""
    return (scope.plant is None or scope.plant == block[0]) and (scope.sefi is None or scope.sefi == block[1])


def runner_coverage(member, config, batch_litres=None):
    """Return the full-batch coverage days that classify one FINI as a runner.

    Args:
        member: Candidate FINI.
        config: Run configuration (``runner_basis`` and ``demand_days``).
        batch_litres: Effective batch of the proposed PV; required for the
            ``candidate_pv`` basis.

    Returns:
        ``reference`` basis: the source "RoC 1 full SEFI batch" when present
        (the same number SAP settings classify with), else source lot size
        considered / daily demand. ``candidate_pv`` basis: the proposed batch /
        daily demand. ``None`` when the inputs are missing.
    """
    daily = member.demand_litres / config.demand_days
    if config.runner_basis == "candidate_pv":
        return batch_litres / daily
    if member.reference_coverage_source_days is not None and member.reference_coverage_source_days > 0:
        return member.reference_coverage_source_days
    lot = member.lot_size_considered_litres
    return lot / daily if lot is not None and lot > 0 else None


def runner_ratios(members, config):
    """Return each FINI's ratio to the fastest runner of its plant/SEFI block.

    The ratio does not depend on the proposed PV: under ``candidate_pv`` every
    FINI of a block uses the same batch, which cancels out, so a unit batch is used.

    Args:
        members: Every FINI of the population (all blocks), not one candidate.
        config: Run configuration.

    Returns:
        ``{(plant, sefi, fini_id): ratio or None}``.
    """
    coverage = {(*m.block_key, m.fini_id): runner_coverage(m, config, 1.0) for m in members}
    minimum = {}
    for (plant, sefi, _), value in coverage.items():
        minimum.setdefault((plant, sefi), []).append(value)
    minimum = {key: block_minimum(values) for key, values in minimum.items()}
    return {key: sefi_ratio(value, minimum[key[:2]]) for key, value in coverage.items()}


def block_pv_lots_from_versions(versions) -> dict[tuple[str, str], tuple[tuple[str, float, float | None], ...]]:
    """Extract deduplicated active positive PV (pv_id, lot_litres, lot_kg) per block."""
    by_block: dict[tuple[str, str], dict[str, tuple[float, float | None]]] = {}
    for v in versions or ():
        if not getattr(v, "is_positive", False):
            continue
        lot = float(v.nominal_lot_litres)
        raw_kg = getattr(v, "nominal_lot_kg", None)
        kg = float(raw_kg) if raw_kg is not None and math.isfinite(float(raw_kg)) and float(raw_kg) > 0 else None
        bucket = by_block.setdefault(v.block_key, {})
        if v.pv_id not in bucket:
            bucket[v.pv_id] = (lot, kg)
    return {
        block: tuple(sorted(((pv_id, lot, kg) for pv_id, (lot, kg) in entries.items()), key=lambda item: item[0]))
        for block, entries in by_block.items()
    }


def _block_pv_lots_from_pools(pools) -> dict[tuple[str, str], tuple[tuple[str, float, float | None], ...]]:
    """Read catalog PV tuples stored on pools, falling back to candidates when empty."""
    by_block: dict[tuple[str, str], tuple[tuple[str, float, float | None], ...]] = {}
    for pool in pools or ():
        if getattr(pool, "sefi_pv_lots", ()):
            by_block[pool.block_key] = tuple(pool.sefi_pv_lots)
            continue
        seen: dict[str, tuple[float, float | None]] = {}
        for c in getattr(pool, "candidates", ()):
            if c.pv_id not in seen:
                seen[c.pv_id] = (float(c.nominal_lot_litres), getattr(c, "nominal_lot_kg", None))
        by_block[pool.block_key] = tuple(
            sorted(((pv_id, lot, kg) for pv_id, (lot, kg) in seen.items()), key=lambda item: item[0])
        )
    return by_block


def _compute_single_sefi_stats(block_members, config, ratios, pv_lots) -> dict[str, object]:
    """Build block-level ``sefi.*`` facts for one plant/SEFI block."""
    lots = [float(lot) for _, lot, _ in (pv_lots or ()) if lot is not None and math.isfinite(float(lot)) and float(lot) > 0]
    kgs = [float(kg) for _, _, kg in (pv_lots or ()) if kg is not None and math.isfinite(float(kg)) and float(kg) > 0]
    max_lot = max(lots) if lots else None
    min_lot = min(lots) if lots else None
    max_kg = max(kgs) if kgs else None
    available_lines = sorted(set().union(*(m.eligible_lines for m in block_members))) if block_members else []
    freqs = {
        str(getattr(m, "production_frequency_code", None)).strip()
        for m in block_members
        if getattr(m, "production_frequency_code", None) not in (None, "")
    }
    freq_code = next(iter(freqs)) if len(freqs) == 1 else None
    ref_batch = (max_lot * config.canonical_factor) if max_lot is not None else None
    has_high = False
    for m in block_members:
        ratio = ratios.get((*m.block_key, m.fini_id))
        if config.runner_basis == "candidate_pv":
            cov = runner_coverage(m, config, ref_batch) if ref_batch is not None else None
        else:
            cov = runner_coverage(m, config)
        if classify(cov, ratio, config.runner_thresholds) == "high":
            has_high = True
            break
    return {
        "max_pv_lot_litres": max_lot,
        "min_pv_lot_litres": min_lot,
        "max_pv_lot_kg": max_kg,
        "pv_count": len(lots),
        "fini_count": len(block_members),
        "total_demand_litres": sum(m.demand_litres for m in block_members),
        "has_high_runner": has_high,
        "available_lines": available_lines,
        "line_count": len(available_lines),
        "frequency_code": freq_code,
    }


def build_sefi_stats(members, config, ratios=None, *, versions=None, pools=None) -> dict[tuple[str, str], dict[str, object]]:
    """Build ``{block_key: {field: value}}`` for ``sefi.*`` rule fields."""
    by_block: dict[tuple[str, str], list] = {}
    for m in members:
        by_block.setdefault(m.block_key, []).append(m)
    if ratios is None:
        ratios = runner_ratios(members, config)
    pv_map = block_pv_lots_from_versions(versions) if versions is not None else _block_pv_lots_from_pools(pools)
    return {
        block: _compute_single_sefi_stats(block_members, config, ratios, pv_map.get(block, ()))
        for block, block_members in by_block.items()
    }


def facts(candidate, members, config, ratios, sefi_stats=None):
    """Reconstruct rule inputs from FINI primitives and the proposed PV/line.

    Args:
        candidate: Proposed group (members, PV, line).
        members: The candidate's FINIs.
        config: Run configuration.
        ratios: ``runner_ratios`` of the whole population, so the relative
            runner view sees the block's fastest FINI, not only this group.

    Returns:
        ``{"group": {...}, "members": [...]}`` facts used by rule expressions.
        ``group.coverage_days`` and ``group.j_ch`` come from
        ``cycle_stock.strategy_figures`` (whole-day wheel RoC, the run's
        coverage basis) and follow the candidate's cycle stock strategy
        (runner multiples raise coverage and lower ``J_CH``);
        ``member.runner_multiple`` is 1 for every FINI of a single-RoC group.
        ``group.wheel_roc_days`` is the whole-day wheel RoC ``R``;
        ``group.batches_per_week`` is days per week / ``R`` and
        ``group.batches_per_day`` is ``1 / R`` (lots per production day). The
        batch is made every cycle under both strategies (a runner-multiple FINI
        is added to one batch out of k), so these do not depend on the multiples.
        All three are fixed per candidate, so sums of them stay linear rows.
    """
    demand = sum(m.demand_litres for m in members)
    batch = candidate.nominal_lot_litres * config.canonical_factor
    records = []
    for m in members:
        reference = (m.lot_size_considered_litres / (m.demand_litres / config.demand_days)
            if m.lot_size_considered_litres is not None and m.lot_size_considered_litres > 0 else None)
        ratio = ratios.get((*m.block_key, m.fini_id))
        record = {"fini_id": m.fini_id, "volume": m.package_volume, "pck": m.pck_code or None,
            "reference_coverage_days": reference, "sefi_ratio": ratio,
            "runner": classify(runner_coverage(m, config, batch), ratio, config.runner_thresholds),
            "demand_litres": m.demand_litres}
        record.update({name: getattr(m, name) for name in ("xyz_x_dc_count", "xyz_y_dc_count", "xyz_z_dc_count",
            "primary_dc_count", "secondary_dc_count", "sales_scenario", "sales_network_scenario")})
        records.append(record)
    common = sorted(set.intersection(*(set(m.eligible_lines) for m in members)))
    pcks = {m.pck_code for m in members}
    # Imported here: cycle_stock builds on this module's runner_coverage.
    from production_wheel.cycle_stock import strategy_figures
    strategy = getattr(candidate, "cycle_stock_strategy", "single")
    # Same rule as the solver coefficients (production_wheel.wheel_roc): whole-day
    # wheel RoC for J_CH and runner multiples, pallets only in the inventory bases.
    figures = strategy_figures(strategy, members, candidate.nominal_lot_litres, batch, config, ratios,
                               classify_members=False)
    coverage, j_ch = figures.coverage_days, figures.j_ch
    roc = figures.wheel.roc_days
    multiples = {item.fini_id: item.multiple for item in figures.members}
    for record in records:
        record["runner_multiple"] = multiples[record["fini_id"]]
    sefi_data = None
    if isinstance(sefi_stats, dict):
        sefi_data = sefi_stats.get(candidate.block_key) if candidate.block_key in sefi_stats else (
            sefi_stats if "max_pv_lot_litres" in sefi_stats else None
        )
    if sefi_data is None:
        fallback_pv = ((candidate.pv_id, float(candidate.nominal_lot_litres), getattr(candidate, "nominal_lot_kg", None)),)
        sefi_data = _compute_single_sefi_stats(members, config, ratios, fallback_pv)
    return {"group": {"size": len(members), "common_lines": common,
        "selected_line": candidate.selected_line, "pv_id": candidate.pv_id,
        # SEFI batch size of the selected PV (litres and optional kg), its effective (usable) batch
        # and the fractional number of SEFI batches needed to cover the horizon demand.
        "pv_lot_litres": candidate.nominal_lot_litres,
        "pv_lot_kg": getattr(candidate, "nominal_lot_kg", None),
        "batch_litres": batch,
        "batch_count": demand / batch,
        "demand_litres": demand, "coverage_days": coverage, "j_ch": j_ch,
        # Wheel RoC and batch frequency (production_wheel.wheel_roc), e.g. for
        # plant capacity rules: sum of batches_per_day per tank size <= tanks x lots.
        "wheel_roc_days": roc, "batches_per_week": figures.frequency_per_week,
        "batches_per_day": 1.0 / roc if roc else None,
        "cycle_stock_strategy": strategy,
        "equal_pck": len(pcks) == 1 and None not in pcks and "" not in pcks},
        "sefi": sefi_data, "members": records}


def number(value):
    """Require a finite scalar coefficient instead of accepting strings or booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"business rule requires a finite number, got {value!r}")
    return value


def boolean(value):
    """Require actual boolean predicate results; never coerce missing values."""
    if not isinstance(value, bool):
        raise ValueError("business predicate must return true or false")
    return value


def evaluate(expr: Expression, data, member=None):
    """Evaluate a validated expression with explicit missing-data and type errors."""
    op = expr.op
    if op == "literal":
        return expr.value
    if op == "field":
        owner, key = expr.field.split(".", 1)
        if owner == "member" and member is None:
            raise ValueError(f"{expr.field} requires a member aggregate")
        container = member if owner == "member" else data["sefi"] if owner == "sefi" else data["group"]
        value = container.get(key)
        if value is None:
            raise ValueError(f"missing required business rule field: {expr.field}")
        return value
    if op in {"count", "sum", "min", "max", "distinct", "any", "all"}:
        if member is not None:
            raise ValueError("nested member aggregates are not supported")
        values = [evaluate(expr.args[0], data, row) for row in data["members"]]
        if op in {"count", "any", "all"}:
            values = [boolean(value) for value in values]
            return sum(values) if op == "count" else any(values) if op == "any" else all(values)
        if op == "distinct":
            return len(set(values))
        values = [number(value) for value in values]
        return {"sum": sum, "min": min, "max": max}[op](values)
    if op == "if":
        # Only the chosen branch is evaluated, so the other branch may reference absent data.
        chosen = expr.args[1] if boolean(evaluate(expr.args[0], data, member)) else expr.args[2]
        return evaluate(chosen, data, member)
    values = [evaluate(arg, data, member) for arg in expr.args]
    if op in {"and", "or", "not"}:
        values = [boolean(value) for value in values]
        return all(values) if op == "and" else any(values) if op == "or" else not values[0]
    left, right = values
    if op in {"add", "sub", "mul", "div", "gt", "gte", "lt", "lte"}:
        left, right = number(left), number(right)
    functions = {"eq": operator.eq, "ne": operator.ne, "gt": operator.gt,
        "gte": operator.ge, "lt": operator.lt, "lte": operator.le,
        "add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv,
        "contains": operator.contains, "in": lambda a, b: a in b}
    try:
        result = functions[op](left, right)
    except (TypeError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid business expression {op}: {exc}") from exc
    return number(result) if op in {"add", "sub", "mul", "div"} else result


def group_allowed(candidate, members, config, ratios, sefi_stats=None):
    """Apply every in-scope hard group rule to one complete candidate.

    Args:
        candidate: Complete candidate group.
        members: The candidate's FINIs.
        config: Run configuration with business rules.
        ratios: ``runner_ratios`` of the candidate's whole block (or population).
        sefi_stats: Optional ``{block_key: sefi_dict}`` catalog stats for ``sefi.*`` fields.

    Returns:
        ``True`` when every applicable rule holds.
    """
    rules = [r for r in config.business_rules if isinstance(r, GroupRule) and in_scope(candidate.block_key, r.scope)]
    if not rules:
        return True
    data = facts(candidate, members, config, ratios, sefi_stats=sefi_stats)
    for rule in rules:
        try:
            if boolean(evaluate(rule.when, data)) and not boolean(evaluate(rule.assertion, data)):
                return False
        except ValueError as exc:
            raise ValueError(f"rule {rule.constraint_id}: {exc}") from exc
    return True


_VECTORIZABLE_GROUP_FIELDS = frozenset({
    "group.size",
    "group.selected_line",
    "group.pv_id",
    "group.pv_lot_litres",
    "group.pv_lot_kg",
    "group.batch_litres",
    "group.batch_count",
    "group.demand_litres",
    "group.coverage_days",
    "group.wheel_roc_days",
    "group.batches_per_week",
    "group.batches_per_day",
    "group.j_ch",
    "group.equal_pck",
    "group.cycle_stock_strategy",
    "sefi.max_pv_lot_litres",
    "sefi.min_pv_lot_litres",
    "sefi.max_pv_lot_kg",
    "sefi.pv_count",
    "sefi.fini_count",
    "sefi.total_demand_litres",
    "sefi.has_high_runner",
    "sefi.line_count",
    "sefi.frequency_code",
})
_VECTORIZABLE_OPS = frozenset({
    "literal", "field", "and", "or", "not", "if",
    "eq", "ne", "gt", "gte", "lt", "lte", "in",
    "add", "sub", "mul", "div",
})


def is_vectorizable_group_expr(expr: Expression) -> bool:
    """Whether ``expr`` uses only scalar ``group.*`` fields and vectorizable ops."""
    stack = [expr]
    while stack:
        node = stack.pop()
        if node.op not in _VECTORIZABLE_OPS:
            return False
        if node.op == "field" and node.field not in _VECTORIZABLE_GROUP_FIELDS:
            return False
        stack.extend(node.args)
    return True


def _build_group_arrays(candidates, coefficients, sefi_stats=None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Pack candidate, precomputed coefficient, and SEFI catalog fields into 1D NumPy arrays once."""
    n = len(candidates)
    pv_lot_kg_vals = np.empty(n, dtype=float)
    pv_lot_kg_missing = np.zeros(n, dtype=bool)
    selected_line_vals = np.empty(n, dtype=object)
    selected_line_missing = np.zeros(n, dtype=bool)
    sefi_num_fields = (
        ("sefi.max_pv_lot_litres", "max_pv_lot_litres"),
        ("sefi.min_pv_lot_litres", "min_pv_lot_litres"),
        ("sefi.max_pv_lot_kg", "max_pv_lot_kg"),
        ("sefi.pv_count", "pv_count"),
        ("sefi.fini_count", "fini_count"),
        ("sefi.total_demand_litres", "total_demand_litres"),
        ("sefi.line_count", "line_count"),
    )
    sefi_num_vals = {name: np.empty(n, dtype=float) for name, _ in sefi_num_fields}
    sefi_num_missing = {name: np.zeros(n, dtype=bool) for name, _ in sefi_num_fields}
    sefi_has_high_vals = np.zeros(n, dtype=bool)
    sefi_has_high_missing = np.zeros(n, dtype=bool)
    sefi_freq_vals = np.empty(n, dtype=object)
    sefi_freq_missing = np.zeros(n, dtype=bool)

    stats_map = sefi_stats if isinstance(sefi_stats, dict) else {}
    for i, c in enumerate(candidates):
        kg = getattr(c, "nominal_lot_kg", None)
        if kg is None:
            pv_lot_kg_vals[i] = np.nan
            pv_lot_kg_missing[i] = True
        else:
            pv_lot_kg_vals[i] = float(kg)
        line = getattr(c, "selected_line", None)
        if line is None:
            selected_line_vals[i] = None
            selected_line_missing[i] = True
        else:
            selected_line_vals[i] = line
        s = stats_map.get(c.block_key)
        for name, key in sefi_num_fields:
            val = s.get(key) if s is not None else None
            if val is None:
                sefi_num_vals[name][i] = np.nan
                sefi_num_missing[name][i] = True
            else:
                sefi_num_vals[name][i] = float(val)
        hh = s.get("has_high_runner") if s is not None else None
        if hh is None:
            sefi_has_high_missing[i] = True
        else:
            sefi_has_high_vals[i] = bool(hh)
        freq = s.get("frequency_code") if s is not None else None
        if freq is None:
            sefi_freq_vals[i] = None
            sefi_freq_missing[i] = True
        else:
            sefi_freq_vals[i] = freq

    arrays: dict[str, np.ndarray] = {
        "group.size": np.array([len(c.member_ids) for c in candidates], dtype=float),
        "group.selected_line": selected_line_vals,
        "group.pv_id": np.array([c.pv_id for c in candidates], dtype=object),
        "group.pv_lot_litres": np.array([float(c.nominal_lot_litres) for c in candidates], dtype=float),
        "group.pv_lot_kg": pv_lot_kg_vals,
        "group.batch_litres": np.array([float(c.effective_batch_litres) for c in candidates], dtype=float),
        "group.batch_count": np.array([float(coef.batch_count) for coef in coefficients], dtype=float),
        "group.demand_litres": np.array([float(coef.group_demand_litres) for coef in coefficients], dtype=float),
        "group.coverage_days": np.array([float(coef.coverage_days) for coef in coefficients], dtype=float),
        "group.wheel_roc_days": np.array([float(coef.wheel_roc_days) for coef in coefficients], dtype=float),
        "group.batches_per_week": np.array([float(coef.batches_per_week) for coef in coefficients], dtype=float),
        "group.batches_per_day": np.array([float(coef.batches_per_day) for coef in coefficients], dtype=float),
        "group.j_ch": np.array([float(coef.j_ch) for coef in coefficients], dtype=float),
        "group.equal_pck": np.array([bool(c.equal_pck) for c in candidates], dtype=bool),
        "group.cycle_stock_strategy": np.array(
            [getattr(c, "cycle_stock_strategy", "single") for c in candidates], dtype=object
        ),
        **sefi_num_vals,
        "sefi.has_high_runner": sefi_has_high_vals,
        "sefi.frequency_code": sefi_freq_vals,
    }
    missing = {
        "group.pv_lot_kg": pv_lot_kg_missing,
        "group.selected_line": selected_line_missing,
        **sefi_num_missing,
        "sefi.has_high_runner": sefi_has_high_missing,
        "sefi.frequency_code": sefi_freq_missing,
    }
    return arrays, missing


def _eval_vec(expr: Expression, arrays: dict[str, np.ndarray], missing: dict[str, np.ndarray],
              mask: np.ndarray) -> np.ndarray:
    """Evaluate a vectorizable group expression on active positions ``mask``."""
    n = len(mask)
    op = expr.op
    if op == "literal":
        val = expr.value
        if isinstance(val, bool):
            return np.full(n, val, dtype=bool)
        if isinstance(val, (int, float)):
            return np.full(n, float(val), dtype=float)
        arr = np.empty(n, dtype=object)
        arr[:] = [val] * n
        return arr
    if op == "field":
        miss = missing.get(expr.field)
        if miss is not None and bool(np.any(miss & mask)):
            raise ValueError(f"missing required business rule field: {expr.field}")
        return arrays[expr.field]
    if op == "if":
        cond = _eval_vec(expr.args[0], arrays, missing, mask)
        if cond.dtype != bool:
            raise ValueError("business predicate must return true or false")
        t_mask = mask & cond
        f_mask = mask & (~cond)
        has_t = bool(np.any(t_mask))
        has_f = bool(np.any(f_mask))
        if not has_t and not has_f:
            return np.zeros(n, dtype=float)
        t_val = _eval_vec(expr.args[1], arrays, missing, t_mask) if has_t else None
        f_val = _eval_vec(expr.args[2], arrays, missing, f_mask) if has_f else None
        if t_val is not None and f_val is not None:
            if t_val.dtype == bool and f_val.dtype == bool:
                return np.where(cond, t_val, f_val)
            if np.issubdtype(t_val.dtype, np.number) and np.issubdtype(f_val.dtype, np.number):
                return np.where(cond, t_val.astype(float), f_val.astype(float))
            out = np.empty(n, dtype=object)
            out[t_mask] = t_val[t_mask]
            out[f_mask] = f_val[f_mask]
            return out
        chosen = t_val if t_val is not None else f_val
        if chosen.dtype == bool:
            out = np.zeros(n, dtype=bool)
            out[t_mask if t_val is not None else f_mask] = chosen[t_mask if t_val is not None else f_mask]
            return out
        if np.issubdtype(chosen.dtype, np.number):
            out = np.zeros(n, dtype=float)
            active = t_mask if t_val is not None else f_mask
            out[active] = chosen[active].astype(float)
            return out
        out = np.empty(n, dtype=object)
        active = t_mask if t_val is not None else f_mask
        out[active] = chosen[active]
        return out
    if op == "and":
        out = np.ones(n, dtype=bool)
        for arg in expr.args:
            v = _eval_vec(arg, arrays, missing, mask)
            if v.dtype != bool:
                raise ValueError("business predicate must return true or false")
            out &= v
        return out
    if op == "or":
        out = np.zeros(n, dtype=bool)
        for arg in expr.args:
            v = _eval_vec(arg, arrays, missing, mask)
            if v.dtype != bool:
                raise ValueError("business predicate must return true or false")
            out |= v
        return out
    if op == "not":
        v = _eval_vec(expr.args[0], arrays, missing, mask)
        if v.dtype != bool:
            raise ValueError("business predicate must return true or false")
        return ~v
    left = _eval_vec(expr.args[0], arrays, missing, mask)
    right = _eval_vec(expr.args[1], arrays, missing, mask)
    if op == "in":
        if expr.args[1].op == "literal" and isinstance(expr.args[1].value, list):
            allowed = set(expr.args[1].value)
            return np.array([(v in allowed) if m else False for v, m in zip(left, mask)], dtype=bool)
        return np.array([(a in b) if m else False for a, b, m in zip(left, right, mask)], dtype=bool)
    if op in {"eq", "ne"}:
        res = (left == right) if op == "eq" else (left != right)
        return np.asarray(res, dtype=bool)
    # Numeric ops and numeric comparisons
    if left.dtype == bool or right.dtype == bool or not (
        np.issubdtype(left.dtype, np.number) and np.issubdtype(right.dtype, np.number)
    ):
        raise ValueError(f"business rule requires finite numbers for {op}")
    lf, rf = left.astype(float), right.astype(float)
    if op == "gt":
        return lf > rf
    if op == "gte":
        return lf >= rf
    if op == "lt":
        return lf < rf
    if op == "lte":
        return lf <= rf
    if op == "add":
        out = np.where(mask, lf + rf, 0.0)
    elif op == "sub":
        out = np.where(mask, lf - rf, 0.0)
    elif op == "mul":
        out = np.where(mask, lf * rf, 0.0)
    elif op == "div":
        if bool(np.any(mask & (rf == 0.0))):
            raise ValueError("invalid business expression div: division by zero")
        safe_r = np.where(mask, rf, 1.0)
        out = np.where(mask, lf / safe_r, 0.0)
    else:
        raise ValueError(f"unsupported vectorized op: {op}")
    if bool(np.any(mask & (~np.isfinite(out)))):
        raise ValueError(f"business rule requires a finite number for {op}")
    return out


def evaluate_group_measure_vectorized(expr: Expression, candidates, coefficients, scope, sefi_stats=None) -> np.ndarray:
    """Evaluate one vectorizable ``group.*``/``sefi.*`` measure over ``candidates`` in NumPy."""
    n = len(candidates)
    if n == 0:
        return np.zeros(0, dtype=float)
    mask = np.array([in_scope(c.block_key, scope) for c in candidates], dtype=bool)
    if not bool(np.any(mask)):
        return np.zeros(n, dtype=float)
    arrays, missing = _build_group_arrays(candidates, coefficients, sefi_stats=sefi_stats)
    values = _eval_vec(expr, arrays, missing, mask)
    if values.dtype == bool or not np.issubdtype(values.dtype, np.number):
        raise ValueError("business rule measure must evaluate to a finite number")
    out = np.where(mask, values.astype(float), 0.0)
    if bool(np.any(~np.isfinite(out))):
        raise ValueError("business rule measure produced nonfinite values")
    return out


def coupled_measure_specs(config) -> list[tuple[str, object, Expression]]:
    """Return all coupled load rows in canonical order: SelectionBounds then UtilizationBalance buckets."""
    specs: list[tuple[str, object, Expression]] = []
    for rule in config.business_rules:
        if isinstance(rule, SelectionBound):
            specs.append((rule.constraint_id, rule.scope, rule.measure))
    for rule in config.business_rules:
        if isinstance(rule, UtilizationBalance):
            for bucket in rule.buckets:
                specs.append((f"{rule.constraint_id}::{bucket.label}", rule.scope, bucket.measure))
    return specs


def block_rule_loads(candidates, coefficients, members, config, *, sefi_stats=None) -> np.ndarray:
    """Compute ``(row_count, len(candidates))`` rule-load array for one block fast.

    Uses vectorized NumPy for ``group.*``/``sefi.*`` scalar expressions (avoiding duplicate
    ``strategy_figures`` and per-candidate dict allocation) and falls back to
    ``facts()`` only for expressions referencing ``member.*`` or list fields.
    """
    specs = coupled_measure_specs(config)
    n = len(candidates)
    if not specs or n == 0:
        return np.zeros((len(specs), n), dtype=float)

    if sefi_stats is None:
        sefi_stats = build_sefi_stats(members, config)

    loads = np.zeros((len(specs), n), dtype=float)
    vector_specs: list[tuple[int, object, Expression]] = []
    fallback_specs: list[tuple[int, object, Expression]] = []
    for row_idx, (_, scope, measure) in enumerate(specs):
        if is_vectorizable_group_expr(measure):
            vector_specs.append((row_idx, scope, measure))
        else:
            fallback_specs.append((row_idx, scope, measure))

    if vector_specs:
        arrays, missing = _build_group_arrays(candidates, coefficients, sefi_stats=sefi_stats)
        scope_masks: dict[tuple[str | None, str | None], np.ndarray] = {}
        for row_idx, scope, measure in vector_specs:
            s_key = (scope.plant, scope.sefi)
            if s_key not in scope_masks:
                scope_masks[s_key] = np.array([in_scope(c.block_key, scope) for c in candidates], dtype=bool)
            mask = scope_masks[s_key]
            if not bool(np.any(mask)):
                continue
            vals = _eval_vec(measure, arrays, missing, mask)
            if vals.dtype == bool or not np.issubdtype(vals.dtype, np.number):
                raise ValueError("business rule measure must evaluate to a finite number")
            out = np.where(mask, vals.astype(float), 0.0)
            if bool(np.any(~np.isfinite(out))):
                raise ValueError("business rule measure produced nonfinite values")
            loads[row_idx] = out

    if fallback_specs:
        by_key = {(*m.block_key, m.fini_id): m for m in members}
        ratios = runner_ratios(members, config)
        for col_idx, c in enumerate(candidates):
            scoped = [(row_idx, expr) for row_idx, scope, expr in fallback_specs if in_scope(c.block_key, scope)]
            if not scoped:
                continue
            data = facts(c, [by_key[(*c.block_key, fid)] for fid in c.member_ids], config, ratios, sefi_stats=sefi_stats)
            for row_idx, expr in scoped:
                loads[row_idx, col_idx] = float(number(evaluate(expr, data)))
    return loads


def linear_rows(candidates, members, config, *, coefficients=None, sefi_stats=None):
    """Compile scoped selection measures into numeric rows for the trusted master.

    Args:
        candidates: Candidate groups (including cycle stock strategy variants).
        members: Canonical FINIs the candidates are built from.
        config: Run configuration holding ``business_rules``.
        coefficients: Optional precomputed ``CandidateCoefficients`` aligned with
            ``candidates``; when provided, ``group.*`` measures use vectorized NumPy.
        sefi_stats: Optional ``{block_key: sefi_dict}`` catalog stats for ``sefi.*`` fields.

    Returns:
        One dict per ``SelectionBound`` rule, in rule order, with ``rule_id``,
        ``coefficients`` ({candidate_hash: measure value} for in-scope
        candidates), ``lower`` and ``upper``.
    """
    rules = [r for r in config.business_rules if isinstance(r, SelectionBound)]
    result = [{"rule_id": rule.constraint_id, "coefficients": {},
               "lower": rule.lower, "upper": rule.upper} for rule in rules]
    if not rules or not candidates:
        return result

    if sefi_stats is None:
        sefi_stats = build_sefi_stats(members, config)

    if coefficients is not None and all(is_vectorizable_group_expr(r.measure) for r in rules):
        arrays, missing = _build_group_arrays(candidates, coefficients, sefi_stats=sefi_stats)
        for row, rule in zip(result, rules):
            mask = np.array([in_scope(c.block_key, rule.scope) for c in candidates], dtype=bool)
            if not bool(np.any(mask)):
                continue
            vals = _eval_vec(rule.measure, arrays, missing, mask)
            if vals.dtype == bool or not np.issubdtype(vals.dtype, np.number):
                raise ValueError("business rule measure must evaluate to a finite number")
            for idx in np.flatnonzero(mask):
                row["coefficients"][candidates[idx].candidate_hash] = float(number(float(vals[idx])))
        return result

    by_key = {(*m.block_key, m.fini_id): m for m in members}
    ratios = runner_ratios(members, config)
    for c in candidates:
        scoped = [(row, rule) for row, rule in zip(result, rules) if in_scope(c.block_key, rule.scope)]
        if not scoped:
            continue
        data = facts(c, [by_key[(*c.block_key, fid)] for fid in c.member_ids], config, ratios, sefi_stats=sefi_stats)
        for row, rule in scoped:
            row["coefficients"][c.candidate_hash] = number(evaluate(rule.measure, data))
    return result


def selected_balance_diagnostics(selected, members, config, *, sefi_stats=None):
    """Independently compute utilization, spread, peak, and slack for every UtilizationBalance rule."""
    balance_rules = [r for r in config.business_rules if isinstance(r, UtilizationBalance)]
    if not balance_rules:
        return []
    by_key = {(*m.block_key, m.fini_id): m for m in members}
    ratios = runner_ratios(members, config)
    if sefi_stats is None:
        sefi_stats = build_sefi_stats(members, config, ratios)
    totals = {
        rule.constraint_id: [0.0 for _ in rule.buckets]
        for rule in balance_rules
    }
    for c in selected:
        data = facts(c, [by_key[(*c.block_key, fid)] for fid in c.member_ids], config, ratios, sefi_stats=sefi_stats)
        for rule in balance_rules:
            if not in_scope(c.block_key, rule.scope):
                continue
            for idx, bucket in enumerate(rule.buckets):
                totals[rule.constraint_id][idx] += float(number(evaluate(bucket.measure, data)))
    diagnostics = []
    for rule in balance_rules:
        bucket_rows = []
        utils = []
        for idx, bucket in enumerate(rule.buckets):
            load = totals[rule.constraint_id][idx]
            util = load / float(bucket.capacity)
            utils.append(util)
            bucket_rows.append({
                "label": bucket.label,
                "load": round(load, 4),
                "capacity": float(bucket.capacity),
                "utilization_pct": round(util * 100.0, 2),
            })
        u_min = min(utils)
        u_max = max(utils)
        spread = u_max - u_min
        spread_slack = max(0.0, spread - float(rule.max_spread)) if rule.max_spread is not None else 0.0
        peak_slack = max(0.0, u_max - float(rule.max_utilization)) if rule.max_utilization is not None else 0.0
        diagnostics.append({
            "constraint_id": rule.constraint_id,
            "enforcement": rule.enforcement,
            "max_spread": rule.max_spread,
            "max_utilization": rule.max_utilization,
            "achieved_spread": spread,
            "achieved_peak": u_max,
            "achieved_min": u_min,
            "spread_slack": spread_slack,
            "peak_slack": peak_slack,
            "total_slack": spread_slack + peak_slack,
            "buckets": bucket_rows,
        })
    return diagnostics


def selected_rule_failures(selected, members, config, *, sefi_stats=None):
    """Recheck selected group predicates, aggregate totals, and hard utilization balance rules."""
    by_key = {(*m.block_key, m.fini_id): m for m in members}
    ratios = runner_ratios(members, config)
    if sefi_stats is None:
        sefi_stats = build_sefi_stats(members, config, ratios)
    totals = {r.constraint_id: 0.0 for r in config.business_rules if isinstance(r, SelectionBound)}
    balance_totals = {
        r.constraint_id: [0.0 for _ in r.buckets]
        for r in config.business_rules
        if isinstance(r, UtilizationBalance)
    }
    failures = []
    for c in selected:
        data = facts(c, [by_key[(*c.block_key, fid)] for fid in c.member_ids], config, ratios, sefi_stats=sefi_stats)
        if config.assign_filling_lines and c.selected_line not in data["group"]["common_lines"]:
            failures.append(("SELECTED_LINE_ELIGIBLE", c.selected_line, data["group"]["common_lines"]))
        for rule in config.business_rules:
            if not in_scope(c.block_key, rule.scope):
                continue
            try:
                if isinstance(rule, GroupRule):
                    if boolean(evaluate(rule.when, data)) and not boolean(evaluate(rule.assertion, data)):
                        failures.append((rule.constraint_id, c.member_ids, "group assertion"))
                elif isinstance(rule, SelectionBound):
                    totals[rule.constraint_id] += number(evaluate(rule.measure, data))
                elif isinstance(rule, UtilizationBalance):
                    for idx, bucket in enumerate(rule.buckets):
                        balance_totals[rule.constraint_id][idx] += float(number(evaluate(bucket.measure, data)))
            except ValueError as exc:
                failures.append((rule.constraint_id, str(exc), "complete valid rule inputs"))
    for rule in config.business_rules:
        if isinstance(rule, SelectionBound):
            total = totals[rule.constraint_id]
            if (rule.lower is not None and total < rule.lower - 1e-7) or (rule.upper is not None and total > rule.upper + 1e-7):
                failures.append((rule.constraint_id, total, (rule.lower, rule.upper)))
        elif isinstance(rule, UtilizationBalance) and rule.enforcement == "hard":
            utils = [
                balance_totals[rule.constraint_id][idx] / float(bucket.capacity)
                for idx, bucket in enumerate(rule.buckets)
            ]
            spread = max(utils) - min(utils)
            peak = max(utils)
            if rule.max_spread is not None and spread > float(rule.max_spread) + 1e-6:
                failures.append((rule.constraint_id, {"spread": spread, "utilizations": utils}, {"max_spread": rule.max_spread}))
            if rule.max_utilization is not None and peak > float(rule.max_utilization) + 1e-6:
                failures.append((rule.constraint_id, {"peak": peak, "utilizations": utils}, {"max_utilization": rule.max_utilization}))
    return failures
