"""Export one persisted Pareto point in its uploaded production-wheel column layout.

All inputs come from HANA-backed repository rows/artifacts. No local workbook
path is read at runtime and no original workbook is overwritten.
"""

from __future__ import annotations

import io
import warnings

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from production_wheel.extraction.common import as_text, find_table
from production_wheel.extraction.line_format import format_lines

# Used for migrated snapshots with canonical rows but no retained upload artifact.
SOURCE_FIELDS = {
    "Production Frequency": "production_frequency",
    "SEFI": "sefi",
    "SEFI description": "sefi_description",
    "Lot size considered": "lot_size_considered_litres",
    "Material": "material",
    "Material Description": "material_description",
    "Pallet in litres": "pallet_litres_resolved",
    "MRPCn": "mrp_controller",
    "Can code": "can_code",
    "Can description": "can_description",
    "Total FINI forecast (litres)": "forecast_litres_12m",
    "Avg daily demand": "avg_daily_demand",
    "Recipe Combination": "recipe_combination_original",
    "RESET recipe combination": "reset_recipe_flag",
    "Volume": "package_volume",
    "PCK code": "pck_code",
    "Decoration type": "decoration_type",
    "Can Shape": "can_shape",
    "Filling line": "filling_line_raw",
    "FINI/P-site": "fini_plant_key",
    "SEFI/Plant": "sefi_plant_key",
    "Subgroup": "proposed_subgroup_code",
    "Selected PV": "selected_pv",
    "RoC selected PV": "fini_adjusted_coverage_days",
}
PROPOSAL_FIELDS = {
    "Subgroup": "proposed_subgroup_code",
    "New recipe subgroup": "proposed_subgroup_code",
    "Selected PV": "selected_pv",
    "RoC selected PV": "wheel_roc_days",
    "SEFI litres lot size of selected PV": "nominal_lot_litres",
    "Sefi qty as per recipe subgroup": "selected_pallet_allocation_litres",
    "Pallets as per subgroup": "pallets_per_batch",
    "Batches per week": "frequency_per_week",
}
# Runs made before the wheel RoC rule (production_wheel.wheel_roc) have no
# wheel_roc_days / pallets_per_batch: their exports keep the values they had.
LEGACY_PROPOSAL_FIELDS = {
    "wheel_roc_days": "fini_adjusted_coverage_days",
    "pallets_per_batch": "selected_pallet_count",
}
EXTRA_FIELDS = {
    "Plant": "plant",
    "Point": "point_index",
    "Proposal group ID": "group_id",
    "Proposal status": "model_status",
    "Exclusion reason": "exclusion_reason",
    "Coverage basis": "active_coverage_basis",
    "Group coverage days": "coverage_days",
    "Effective batch litres": "effective_batch_litres",
    "Nominal FINI allocation litres": "nominal_allocation_litres",
    "Changeover contribution": "j_ch_contribution",
    "Selected filling line": "selected_line",
    "Cycle stock strategy": "cycle_stock_strategy",
    "Runner multiple": "runner_multiple",
    "Inventory RoC with pallets (days)": "fini_inventory_roc_days",
    # Matrix class of the product's volume in nearest-reference profiles
    # (production_wheel.volume_classes); blank for exact matrices and older runs.
    "Volume class": "matrix_volume_class",
}
PRODUCT_WHEEL_ROC = "Product wheel RoC (days)"
# The customer's SAP settings template reads this column and uses it instead of
# "RoC selected PV" when it is filled. It carries the FINI's coverage under
# runner multiples (production_wheel.cycle_stock), so the template needs no change.
MANUAL_ROC = "Manual adjusted RoC"


def _present(value) -> bool:
    """Return whether a persisted member field holds a non-empty value."""
    return value not in (None, "")


def _product_wheel_roc(member: dict):
    """Return the final wheel RoC (days) assigned to a modeled FINI across strategies."""
    if _present(member.get("fini_wheel_roc_days")):
        return member["fini_wheel_roc_days"]
    if _present(member.get("strategy_coverage_days")):
        return member["strategy_coverage_days"]
    if _present(member.get("wheel_roc_days")):
        multiple = member.get("runner_multiple")
        return (
            float(member["wheel_roc_days"]) * float(multiple)
            if _present(multiple)
            else member["wheel_roc_days"]
        )
    return member.get("fini_adjusted_coverage_days")


def source_layout(service, dataset_id: str) -> tuple[list[str], dict]:
    """Read uploaded main-table headers and source rows by sheet/row identity.

    A migrated snapshot without uploaded source metadata uses canonical headers.
    A missing promised artifact raises an error instead of silently losing columns.
    """
    metadata = service.repo.get("datasets", dataset_id)["metadata"]
    files = metadata.get("source_files", [])
    if not files:
        return list(SOURCE_FIELDS), {}
    for filename in files:
        content = service.repo.artifact(dataset_id, filename)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            book = load_workbook(io.BytesIO(content), data_only=True)
        try:
            if not any("FINI_grouping_for_wheel" in sheet.tables for sheet in book):
                continue
            table = find_table(book, "FINI_grouping_for_wheel")
            header_cells = book[table.sheet][
                table.reference.split(":")[0] : table.reference.split(":")[1]
            ][0]
            headers = [str(cell.value) for cell in header_cells]
            return headers, {
                (table.sheet, row["_source_row"]): row for row in table.records
            }
        finally:
            book.close()
    raise ValueError("Retained sources contain no production-wheel main table")


def wheel_rows(
    headers: list[str], originals: dict, members: list[dict], config: dict
) -> list[dict]:
    """Join source lineage to selected-point rows; overwrite proposal-dependent columns.

    All source FINIs remain present, including excluded/unassigned rows whose
    proposal fields stay blank. Original Filling line stays verbatim; corrected
    eligibility and group-common alternatives are separate, explicitly named columns.
    """
    output = []
    for member in sorted(
        members,
        key=lambda row: (
            str(row.get("source_sheet", "")),
            float(row.get("source_row") or 0),
        ),
    ):
        original = originals.get(
            (member.get("source_sheet"), int(float(member.get("source_row") or 0)))
        )
        if originals and original is None:
            raise ValueError("Source lineage is missing for an exported member")
        if original and as_text(original.get("Material")) != as_text(
            member.get("material")
        ):
            raise ValueError("Source lineage does not match the exported material")
        row = {
            header: (original or {}).get(
                header, member.get(SOURCE_FIELDS.get(header, ""))
            )
            for header in headers
        }
        selected = bool(member.get("proposed_subgroup"))
        for header, field in PROPOSAL_FIELDS.items():
            if header in headers:
                if member.get(field) in (None, "") and field in LEGACY_PROPOSAL_FIELDS:
                    field = LEGACY_PROPOSAL_FIELDS[field]
                row[header] = member.get(field) if selected else None
        group_demand = member.get("group_demand_litres")
        if "% forecast within subgroup" in headers:
            row["% forecast within subgroup"] = (
                float(member.get("forecast_litres_12m") or 0) / float(group_demand)
                if selected and group_demand
                else None
            )
        if "Number of batches" in headers:
            row["Number of batches"] = (
                float(member.get("frequency_per_week") or 0)
                * config.get("productive_weeks", 50)
                if selected
                else None
            )
        if "SEFI/Plant/Recipe/Subgroup" in headers:
            row["SEFI/Plant/Recipe/Subgroup"] = (
                "/".join(
                    str(member.get(k) or "")
                    for k in (
                        "sefi",
                        "plant",
                        "effective_recipe_combination",
                        "proposed_subgroup_code",
                    )
                )
                if selected
                else None
            )
        row.update({label: member.get(field) for label, field in EXTRA_FIELDS.items()})
        row[PRODUCT_WHEEL_ROC] = _product_wheel_roc(member) if selected else None
        # Proposal-dependent: a source override belongs to the old wheel's subgroups.
        row[MANUAL_ROC] = (
            member.get("strategy_coverage_days")
            if selected and member.get("cycle_stock_strategy") == "runner_multiple"
            else None
        )
        if not selected:
            row["Proposal status"] = "No proposed assignment"
        raw = row.get("Filling line") or member.get("filling_line_raw")
        effective = member.get("filling_line_correction_raw") or raw
        row["Effective eligible lines"] = effective
        row["Common eligible lines"] = (
            format_lines(
                str(member.get("common_lines") or "").split("|")
                if member.get("common_lines")
                else [],
                effective,
            )
            if selected
            else None
        )
        output.append(row)
    return output


def write_sheet(book, name: str, headers: list[str], rows: list[dict]) -> None:
    """Write typed values with readable headers, filters and frozen identity columns."""
    sheet = book.create_sheet(name)
    sheet.append(headers)
    for row in rows:
        sheet.append([row.get(key) for key in headers])
    for cells in sheet:
        for cell in cells:
            if isinstance(cell.value, str):
                cell.data_type = (
                    "s"  # Workbook source/model strings must never become formulas.
                )
            elif isinstance(cell.value, float):
                cell.number_format = "0.0000"
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="007D8A")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    sheet.row_dimensions[1].height = 48
    for index, label in enumerate(headers, 1):
        sheet.column_dimensions[get_column_letter(index)].width = min(
            42, max(18, len(label) + 2)
        )
    sheet.freeze_panes = "C2"
    sheet.auto_filter.ref = sheet.dimensions


def _days_per_week(config: dict) -> float:
    """Return demand days per productive week from run config (default 5.0)."""
    demand_days = float(config.get("demand_days") or 250.0)
    productive_weeks = float(config.get("productive_weeks") or 50.0)
    return demand_days / productive_weeks if productive_weeks > 0 else 5.0


def _pv_kg_lookup(service, dataset_id: str) -> dict[tuple[str, str, str], float]:
    """Return unambiguous positive nominal PV lot mass in kg keyed by (plant, sefi, pv_id)."""
    try:
        rows = service.repo.rows(dataset_id, "production_version_masses")
    except Exception:
        return {}
    raw: dict[tuple[str, str, str], set[float]] = {}
    for row in rows:
        plant = str(row.get("plant") or "").strip()
        sefi = str(row.get("sefi") or "").strip()
        if (not plant or not sefi) and row.get("sefi_plant_key"):
            key_sefi, _, key_plant = str(row["sefi_plant_key"]).partition("/")
            sefi = sefi or key_sefi.strip()
            plant = plant or key_plant.strip()
        pv_id = str(row.get("production_version") or "").strip()
        kg = row.get("lot_size_kg")
        if plant and sefi and pv_id and kg not in (None, ""):
            val = float(kg)
            if val > 0:
                raw.setdefault((plant, sefi, pv_id), set()).add(val)
    return {key: next(iter(vals)) for key, vals in raw.items() if len(vals) == 1}


def _deduplicated_groups_from_members(members: list[dict]) -> list[dict]:
    """Fallback group rows derived from members when persisted group rows are absent."""
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for member in members:
        subgroup = member.get("proposed_subgroup")
        if not subgroup:
            continue
        key = (str(member.get("plant") or ""), str(member.get("sefi") or ""), str(subgroup))
        grouped.setdefault(key, []).append(member)
    rows = []
    for (plant, sefi, subgroup), items in sorted(grouped.items()):
        first = items[0]
        rows.append(
            {
                "plant": plant,
                "sefi": sefi,
                "proposed_subgroup": subgroup,
                "proposed_subgroup_code": first.get("proposed_subgroup_code") or subgroup,
                "selected_pv": first.get("selected_pv"),
                "nominal_lot_litres": first.get("nominal_lot_litres"),
                "effective_batch_litres": first.get("effective_batch_litres"),
                "group_size": len(items),
                "members": "|".join(str(m.get("material") or "") for m in items),
                "group_demand_litres": first.get("group_demand_litres"),
                "wheel_roc_days": first.get("wheel_roc_days"),
                "frequency_per_week": first.get("frequency_per_week"),
                "active_coverage_basis": first.get("active_coverage_basis"),
                "coverage_days": first.get("coverage_days"),
                "j_ch_contribution": first.get("j_ch_contribution"),
                "cycle_stock_strategy": first.get("cycle_stock_strategy") or "single",
                "selected_line": first.get("selected_line"),
                "common_lines": first.get("common_lines"),
            }
        )
    return rows


GROUPS_COLUMNS = [
    "Plant",
    "SEFI",
    "Subgroup",
    "Proposal group ID",
    "Selected PV",
    "SEFI litres lot size of selected PV",
    "SEFI kg lot size of selected PV",
    "Effective batch litres",
    "FINIs in group",
    "Members",
    "Group demand (L)",
    "Wheel RoC (days)",
    "Batches per week",
    "Batches per day",
    "Number of batches",
    "Coverage basis",
    "Group coverage days",
    "Changeover contribution",
    "Cycle stock strategy",
    "Selected filling line",
    "Common eligible lines",
]


def group_rows(
    groups: list[dict], members: list[dict], config: dict, pv_kg: dict[tuple[str, str, str], float]
) -> list[dict]:
    """Build one export row per unique production group, safe for summing batch frequencies."""
    dpw = _days_per_week(config)
    productive_weeks = float(config.get("productive_weeks") or 50.0)
    code_by_group: dict[tuple[str, str, str], str] = {}
    group_id_by_group: dict[tuple[str, str, str], str] = {}
    for member in members:
        subgroup = member.get("proposed_subgroup")
        if not subgroup:
            continue
        key = (str(member.get("plant") or ""), str(member.get("sefi") or ""), str(subgroup))
        if member.get("proposed_subgroup_code"):
            code_by_group.setdefault(key, str(member["proposed_subgroup_code"]))
        if member.get("group_id"):
            group_id_by_group.setdefault(key, str(member["group_id"]))
    source = groups if groups else _deduplicated_groups_from_members(members)
    output = []
    for group in sorted(
        source,
        key=lambda row: (
            str(row.get("plant") or ""),
            str(row.get("sefi") or ""),
            str(row.get("proposed_subgroup") or ""),
        ),
    ):
        plant = str(group.get("plant") or "")
        sefi = str(group.get("sefi") or "")
        subgroup = str(group.get("proposed_subgroup") or "")
        key = (plant, sefi, subgroup)
        pv = str(group.get("selected_pv") or "")
        freq = group.get("frequency_per_week")
        freq_val = float(freq) if freq not in (None, "") else None
        roc = group.get("wheel_roc_days")
        roc_val = float(roc) if roc not in (None, "") else None
        batches_day = (
            1.0 / roc_val
            if roc_val and roc_val > 0
            else (freq_val / dpw if freq_val is not None and dpw > 0 else None)
        )
        output.append(
            {
                "Plant": plant,
                "SEFI": sefi,
                "Subgroup": code_by_group.get(key) or group.get("proposed_subgroup_code") or subgroup,
                "Proposal group ID": group.get("group_id") or group_id_by_group.get(key) or subgroup,
                "Selected PV": pv or None,
                "SEFI litres lot size of selected PV": group.get("nominal_lot_litres"),
                "SEFI kg lot size of selected PV": pv_kg.get((plant, sefi, pv)),
                "Effective batch litres": group.get("effective_batch_litres"),
                "FINIs in group": group.get("group_size"),
                "Members": group.get("members"),
                "Group demand (L)": group.get("group_demand_litres"),
                "Wheel RoC (days)": group.get("wheel_roc_days"),
                "Batches per week": freq_val,
                "Batches per day": batches_day,
                "Number of batches": freq_val * productive_weeks if freq_val is not None else None,
                "Coverage basis": group.get("active_coverage_basis"),
                "Group coverage days": group.get("coverage_days"),
                "Changeover contribution": group.get("j_ch_contribution"),
                "Cycle stock strategy": group.get("cycle_stock_strategy"),
                "Selected filling line": group.get("selected_line"),
                "Common eligible lines": group.get("common_lines"),
            }
        )
    return output


CONSTRAINT_SUMMARY_COLUMNS = [
    "Constraint ID",
    "Description",
    "Scope",
    "Lower bound",
    "Upper bound",
    "Achieved value (unique groups)",
    "Status",
    "Notes",
]


def constraint_summary_rows(
    groups: list[dict], members: list[dict], config: dict, pv_kg: dict[tuple[str, str, str], float]
) -> list[dict]:
    """Evaluate active SelectionBound rules across unique groups for the exported point."""
    from production_wheel.business_rules import evaluate, in_scope, number
    from production_wheel.rule_models import SelectionBound

    raw_rules = config.get("business_rules") or []
    bounds = []
    for raw in raw_rules:
        if isinstance(raw, dict) and raw.get("kind") == "selection_bound":
            try:
                bounds.append(SelectionBound.model_validate(raw))
            except Exception:
                continue
    if not bounds:
        return []
    dpw = _days_per_week(config)
    members_by_group: dict[tuple[str, str, str], list[dict]] = {}
    for member in members:
        subgroup = member.get("proposed_subgroup")
        if not subgroup:
            continue
        key = (str(member.get("plant") or ""), str(member.get("sefi") or ""), str(subgroup))
        members_by_group.setdefault(key, []).append(member)
    source = groups if groups else _deduplicated_groups_from_members(members)
    block_lots: dict[tuple[str, str], list[float]] = {}
    block_kgs: dict[tuple[str, str], list[float]] = {}
    block_lines: dict[tuple[str, str], set[str]] = {}
    block_members_all: dict[tuple[str, str], list[dict]] = {}
    for (p, s, _pv), kg in pv_kg.items():
        if kg is not None:
            block_kgs.setdefault((p, s), []).append(float(kg))
    for group in source:
        bk = (str(group.get("plant") or ""), str(group.get("sefi") or ""))
        lot_v = group.get("nominal_lot_litres")
        if lot_v not in (None, ""):
            block_lots.setdefault(bk, []).append(float(lot_v))
        for line in str(group.get("common_lines") or "").split("|"):
            if line:
                block_lines.setdefault(bk, set()).add(line)
    for m in members:
        bk = (str(m.get("plant") or ""), str(m.get("sefi") or ""))
        block_members_all.setdefault(bk, []).append(m)
    group_facts = []
    for group in source:
        plant = str(group.get("plant") or "")
        sefi = str(group.get("sefi") or "")
        subgroup = str(group.get("proposed_subgroup") or "")
        pv = str(group.get("selected_pv") or "")
        lot = group.get("nominal_lot_litres")
        eff = group.get("effective_batch_litres")
        demand = group.get("group_demand_litres")
        freq = group.get("frequency_per_week")
        roc = group.get("wheel_roc_days")
        freq_val = float(freq) if freq not in (None, "") else None
        roc_val = float(roc) if roc not in (None, "") else None
        batches_day = (
            1.0 / roc_val
            if roc_val and roc_val > 0
            else (freq_val / dpw if freq_val is not None and dpw > 0 else None)
        )
        common_raw = group.get("common_lines") or ""
        common = [line for line in str(common_raw).split("|") if line]
        pck_raw = group.get("pck_codes") or ""
        pcks = [code for code in str(pck_raw).split("|") if code]
        member_records = []
        for m in members_by_group.get((plant, sefi, subgroup), []):
            member_records.append(
                {
                    "fini_id": str(m.get("material") or ""),
                    "volume": float(m["package_volume"]) if m.get("package_volume") not in (None, "") else None,
                    "pck": m.get("pck_code") or None,
                    "demand_litres": float(m["forecast_litres_12m"]) if m.get("forecast_litres_12m") not in (None, "") else None,
                    "runner": m.get("runner_class") or None,
                    "runner_multiple": int(m["runner_multiple"]) if m.get("runner_multiple") not in (None, "") else 1,
                    "sefi_ratio": None,
                    "reference_coverage_days": None,
                    "xyz_x_dc_count": None,
                    "xyz_y_dc_count": None,
                    "xyz_z_dc_count": None,
                    "primary_dc_count": None,
                    "secondary_dc_count": None,
                    "sales_scenario": None,
                    "sales_network_scenario": None,
                }
            )
        group_facts.append(
            (
                (plant, sefi),
                {
                    "group": {
                        "size": int(group.get("group_size") or len(member_records)),
                        "common_lines": common,
                        "selected_line": group.get("selected_line"),
                        "pv_id": pv or None,
                        "pv_lot_litres": float(lot) if lot not in (None, "") else None,
                        "pv_lot_kg": pv_kg.get((plant, sefi, pv)),
                        "batch_litres": float(eff) if eff not in (None, "") else None,
                        "batch_count": (
                            float(demand) / float(eff)
                            if demand not in (None, "") and eff not in (None, "") and float(eff) > 0
                            else None
                        ),
                        "demand_litres": float(demand) if demand not in (None, "") else None,
                        "coverage_days": float(group["coverage_days"]) if group.get("coverage_days") not in (None, "") else None,
                        "wheel_roc_days": int(roc_val) if roc_val is not None else None,
                        "batches_per_week": freq_val,
                        "batches_per_day": batches_day,
                        "j_ch": float(group["j_ch_contribution"]) if group.get("j_ch_contribution") not in (None, "") else None,
                        "cycle_stock_strategy": group.get("cycle_stock_strategy") or "single",
                        "equal_pck": bool(group.get("equal_pck_diagnostic")) if group.get("equal_pck_diagnostic") is not None else len(set(pcks)) == 1,
                    },
                    "sefi": {
                        "max_pv_lot_litres": max(block_lots.get((plant, sefi), []), default=None),
                        "min_pv_lot_litres": min(block_lots.get((plant, sefi), []), default=None),
                        "max_pv_lot_kg": max(block_kgs.get((plant, sefi), []), default=None),
                        "pv_count": len(set(block_lots.get((plant, sefi), []))),
                        "fini_count": len(block_members_all.get((plant, sefi), [])),
                        "total_demand_litres": sum(
                            float(m["forecast_litres_12m"])
                            for m in block_members_all.get((plant, sefi), [])
                            if m.get("forecast_litres_12m") not in (None, "")
                        ),
                        "has_high_runner": any(
                            str(m.get("runner_class") or "").lower() == "high"
                            for m in block_members_all.get((plant, sefi), [])
                        ),
                        "available_lines": sorted(block_lines.get((plant, sefi), set())),
                        "line_count": len(block_lines.get((plant, sefi), set())),
                        "frequency_code": (
                            next(iter(freqs))
                            if len(freqs := {
                                str(m.get("production_frequency_code")).strip()
                                for m in block_members_all.get((plant, sefi), [])
                                if m.get("production_frequency_code") not in (None, "")
                            }) == 1
                            else None
                        ),
                    },
                    "members": member_records,
                },
            )
        )
    rows = []
    for rule in bounds:
        scope_label = (
            f"{rule.scope.plant} / SEFI {rule.scope.sefi}"
            if rule.scope.plant and rule.scope.sefi
            else rule.scope.plant or (f"SEFI {rule.scope.sefi}" if rule.scope.sefi else "All plants")
        )
        try:
            total = 0.0
            for block_key, data in group_facts:
                if in_scope(block_key, rule.scope):
                    total += number(evaluate(rule.measure, data))
            within = (rule.lower is None or total >= rule.lower - 1e-7) and (
                rule.upper is None or total <= rule.upper + 1e-7
            )
            rows.append(
                {
                    "Constraint ID": rule.constraint_id,
                    "Description": rule.description or rule.source_text or "",
                    "Scope": scope_label,
                    "Lower bound": rule.lower,
                    "Upper bound": rule.upper,
                    "Achieved value (unique groups)": total,
                    "Status": "Within bounds" if within else "Exceeded",
                    "Notes": "Evaluated across unique production groups (never summed over repeated FINI rows).",
                }
            )
        except ValueError as exc:
            rows.append(
                {
                    "Constraint ID": rule.constraint_id,
                    "Description": rule.description or rule.source_text or "",
                    "Scope": scope_label,
                    "Lower bound": rule.lower,
                    "Upper bound": rule.upper,
                    "Achieved value (unique groups)": None,
                    "Status": "Not evaluated",
                    "Notes": f"Could not evaluate from persisted group summary: {exc}",
                }
            )
    return rows


def export_wheel(service, run_id: str, point_index: int) -> bytes:
    """Return an XLSX for a completed run's explicit point, preserving source layout."""
    result = service.results(run_id)
    if not any(int(p["point_index"]) == point_index for p in result["points"]):
        raise ValueError("Unknown frontier point")
    members = service.repo.rows(run_id, "members", {"point_index": point_index})
    if not members:
        raise ValueError("No persisted members for this point")
    groups = service.repo.rows(run_id, "groups", {"point_index": point_index})
    config = result["run"].get("request", {}).get("config", {})
    pv_kg = _pv_kg_lookup(service, result["run"]["dataset_id"])
    headers, originals = source_layout(service, result["run"]["dataset_id"])
    columns = list(
        dict.fromkeys(
            [
                *headers,
                PRODUCT_WHEEL_ROC,
                MANUAL_ROC,
                *EXTRA_FIELDS,
                "Effective eligible lines",
                "Common eligible lines",
            ]
        )
    )
    rows = wheel_rows(headers, originals, members, config)
    group_sheet_rows = group_rows(groups, members, config, pv_kg)
    constraint_rows = constraint_summary_rows(groups, members, config, pv_kg)
    book = Workbook()
    book.remove(book.active)
    write_sheet(book, "Production wheel", columns, rows)
    write_sheet(book, "Groups", GROUPS_COLUMNS, group_sheet_rows)
    if constraint_rows:
        write_sheet(book, "Plant constraints", CONSTRAINT_SUMMARY_COLUMNS, constraint_rows)
    notes = [
        {"Field": "Run / point", "Meaning": f"{run_id} / {point_index}"},
        {
            "Field": "Groups sheet",
            "Meaning": "One row per unique production group. Sum Batches per week, Batches per day, Number of batches and Changeover contribution on this sheet—never on the FINI-level Production wheel sheet, where subgroup values repeat on every member row.",
        },
        *(
            [
                {
                    "Field": "Plant constraints sheet",
                    "Meaning": "Shows each plant-wide selection bound (e.g. tank or zone batch caps) with its configured limit and the achieved total evaluated across unique production groups.",
                }
            ]
            if constraint_rows
            else []
        ),
        {
            "Field": "Source columns",
            "Meaning": "Original headers and source row order. Unchanged source columns retain uploaded cached values; original formulas, macros and pivot tables are not copied.",
        },
        {
            "Field": "Proposal columns",
            "Meaning": "Subgroup, selected PV, subgroup forecast share, selected-PV coverage, batch frequency/count, subgroup allocation and pallets are replaced by selected-point values. Unassigned FINIs have blank proposal fields.",
        },
        {
            "Field": "RoC selected PV / Batches per week",
            "Meaning": "Wheel RoC of the subgroup in whole days: the batch coverage rounded like the workbook (Excel ROUND, at least 1 day). Identical for all members of the subgroup; see Product wheel RoC (days) for each FINI's final wheel RoC. Batches per week = days per week / this RoC. Pallets do not change it. On the Production wheel sheet, Batches per week and Number of batches repeat for every FINI of the subgroup and must NOT be summed across rows; sum them on the Groups sheet instead.",
        },
        {
            "Field": PRODUCT_WHEEL_ROC,
            "Meaning": "Final wheel RoC in days assigned to each modeled FINI across both Single RoC and Runner multiple subgroups (RoC selected PV x Runner multiple). Equals RoC selected PV for Single RoC subgroups and Manual adjusted RoC for Runner multiple subgroups; blank for unassigned FINIs.",
        },
        {
            "Field": MANUAL_ROC,
            "Meaning": "Filled only for subgroups using runner multiples: the FINI's wheel RoC in days = RoC selected PV x its runner multiple (1 = filled every batch, 2 = every 2nd batch). Kept for SAP settings template compatibility; blank for Single RoC subgroups. Use Product wheel RoC (days) to read the final RoC for all modeled products.",
        },
        {
            "Field": "Pallets as per subgroup",
            "Meaning": "Pallets one batch fills for the FINI: nominal lot x FINI share of subgroup demand / litres per pallet, rounded to 1 decimal, as in the workbook.",
        },
        {
            "Field": "Inventory RoC with pallets (days)",
            "Meaning": "The FINI's wheel RoC raised to cover at least one full pallet (workbook fxAdjustedRoC: below 0.9 pallets per batch the RoC becomes floor(RoC / pallets)). Used only for inventory and DC lot sizes, never for batches per week or changeovers.",
        },
        {
            "Field": "Volume class",
            "Meaning": "Profiles with nearest reference volume matching: the row of the volume compatibility matrix this product uses. Below the smallest reference volume the <n class, above the largest the >n class, otherwise the nearest reference volume (on a tie the smaller one). Blank when the profile lists every volume exactly.",
        },
        {
            "Field": "Filling line",
            "Meaning": "Original source text. Effective eligible lines includes any FixedLine correction. Common eligible lines uses that notation for alternatives shared by group members; it is not a scheduled line assignment.",
        },
        {
            "Field": "Changeover",
            "Meaning": "Recurring within-group FINI changes per productive week. Initial/between-group setups and cleaning time are excluded. Group contributions repeat per member and must not be summed across this sheet.",
        },
        {
            "Field": "Evidence",
            "Meaning": "Structural validity does not establish business acceptance or a complete globally optimal frontier. Review the run metadata and audit views.",
        },
    ]
    write_sheet(book, "Export notes", ["Field", "Meaning"], notes)
    book["Export notes"].column_dimensions["B"].width = 110
    for cells in book["Export notes"].iter_rows(min_row=2):
        cells[1].alignment = Alignment(wrap_text=True, vertical="top")
        book["Export notes"].row_dimensions[cells[1].row].height = 64
    out = io.BytesIO()
    book.save(out)
    book.close()
    return out.getvalue()
