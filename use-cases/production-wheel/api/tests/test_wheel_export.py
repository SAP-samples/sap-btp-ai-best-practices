"""Source-style line and production-wheel export contracts."""

import io

import pytest
from app.workspace.repository import MemoryRepository
from app.workspace.service import WorkspaceService
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.table import Table
from production_wheel.extraction.dataset_tables import parse_string_lines


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("- 2  3   -   -   -", ("2", "3")),
        ("11 / 12 / 18 / 23", ("11", "12", "18", "23")),
        ("L1 / L2", ("L1", "L2")),
        (None, None),
        ("- - -", ()),
    ],
)
def test_lines_are_exact_string_identifiers(raw, expected):
    """Numeric alternatives, positional slots and named lines remain distinct."""
    assert parse_string_lines(raw) == expected


def test_subset_format_keeps_source_convention():
    """Group-common lines retain original spacing, positional slots and named tokens."""
    from production_wheel.extraction.line_format import format_lines

    assert format_lines(("2", "3"), "- 2  3   -   -   -") == "- 2  3   -   -   -"
    assert format_lines(("3",), "- 2  3   -   -   -") == "- -  3   -   -   -"
    assert format_lines(("12", "23"), "11 / 12 / 18 / 23") == "12 / 23"
    assert format_lines(("L2",), "L1 / L2") == "L2"


def test_wheel_export_uses_source_columns_and_selected_solution():
    """Original line text survives while proposed PV/group values replace historical ones."""
    from app.workspace.wheel_export import export_wheel

    book = Workbook()
    sheet = book.active
    sheet.title = "Source"
    headers = [
        "Material",
        "SEFI",
        "Filling line",
        "Subgroup",
        "Selected PV",
        "RoC selected PV",
    ]
    sheet.append(headers)
    sheet.append(["100", "s", "- 2  3   -   -   -", "old", "old-pv", 99])
    sheet.add_table(Table(displayName="FINI_grouping_for_wheel", ref="A1:F2"))
    source = io.BytesIO()
    book.save(source)
    repo = MemoryRepository()
    service = WorkspaceService(repo)
    repo.insert(
        "datasets",
        "d",
        {"dataset_id": "d", "metadata": {"source_files": ["source.xlsx"]}},
    )
    repo.put_artifact("d", "source.xlsx", source.getvalue())
    repo.insert(
        "runs",
        "r",
        {
            "run_id": "r",
            "dataset_id": "d",
            "results_ready": True,
            "metadata": {},
            "request": {"config": {"productive_weeks": 50}},
        },
    )
    repo.replace_tables(
        "r",
        {
            "solutions": [{"point_index": 1}],
            "members": [
                {
                    "point_index": 1,
                    "plant": "p",
                    "sefi": "s",
                    "material": "100",
                    "source_row": 2,
                    "source_sheet": "Source",
                    "proposed_subgroup": "g",
                    "proposed_subgroup_code": "G001",
                    "selected_pv": "new-pv",
                    "fini_adjusted_coverage_days": 12,
                    "common_lines": "3",
                    "selected_line": "3",
                    "model_status": "modeled",
                }
            ],
        },
    )
    output = load_workbook(io.BytesIO(export_wheel(service, "r", 1)), data_only=True)
    sheet = output["Production wheel"]
    values = list(sheet.values)
    assert list(values[0][:6]) == headers
    assert values[0][6:8] == ("Product wheel RoC (days)", "Manual adjusted RoC")
    row = dict(zip(values[0], values[1]))
    assert row["Filling line"] == "- 2  3   -   -   -"
    assert row["Subgroup"] == "G001"
    assert row["Selected PV"] == "new-pv"
    assert row["RoC selected PV"] == 12
    assert row["Product wheel RoC (days)"] == 12
    assert row["Common eligible lines"] == "- -  3   -   -   -"
    assert row["Point"] == 1
    assert row["Selected filling line"] == "3"
    assert row["Manual adjusted RoC"] is None
    with pytest.raises(ValueError, match="point"):
        export_wheel(service, "r", 2)

    # A subgroup using runner multiples fills both the unified column and the template's override column.
    member = repo.rows("r", "members")[0]
    repo.replace_tables("r", {"solutions": [{"point_index": 1}], "members": [{
        **member, "cycle_stock_strategy": "runner_multiple", "runner_multiple": 2, "strategy_coverage_days": 24}]})
    book = load_workbook(io.BytesIO(export_wheel(service, "r", 1)), data_only=True)
    row = dict(zip(*list(book["Production wheel"].values)[:2]))
    assert (row["Product wheel RoC (days)"], row["Manual adjusted RoC"], row["Runner multiple"], row["Cycle stock strategy"]) == (24, 24, 2, "runner_multiple")
    assert row["RoC selected PV"] == 12
    notes = " ".join(str(v) for line in book["Export notes"].values for v in line if v)
    assert "Product wheel RoC (days)" in notes


def test_export_values_keep_unassigned_rows_blank_and_source_strings_literal():
    """Never carry old group assignments into excluded rows or execute source formulas."""
    from app.workspace.wheel_export import write_sheet, wheel_rows

    rows = wheel_rows(
        ["Material", "Subgroup", "Selected PV", "Filling line"],
        {},
        [
            {
                "material": "=UNTRUSTED()",
                "model_status": "excluded",
                "fixed_pv": "old",
                "filling_line_raw": "L1 / L2",
            }
        ],
        {},
    )
    assert rows[0]["Subgroup"] is None
    assert rows[0]["Selected PV"] is None
    assert rows[0]["Product wheel RoC (days)"] is None
    assert rows[0]["Manual adjusted RoC"] is None
    assert rows[0]["Proposal status"] == "No proposed assignment"
    book = Workbook()
    write_sheet(book, "Safe", list(rows[0]), rows)
    assert book["Safe"]["A2"].data_type == "s"


def test_source_layout_finds_primary_after_enrichment_for_migrated_snapshots():
    """Legacy artifact order must not make an enrichment workbook the output template."""
    from app.workspace.wheel_export import source_layout

    repo = MemoryRepository()
    service = WorkspaceService(repo)
    repo.insert(
        "datasets",
        "d",
        {"metadata": {"source_files": ["enrichment.xlsx", "source.xlsx"]}},
    )
    book = Workbook()
    stream = io.BytesIO()
    book.save(stream)
    repo.put_artifact("d", "enrichment.xlsx", stream.getvalue())
    book.active.append(["Material", "Filling line"])
    book.active.append(["001", "L1 / L2"])
    book.active.add_table(Table(displayName="FINI_grouping_for_wheel", ref="A1:B2"))
    stream = io.BytesIO()
    book.save(stream)
    repo.put_artifact("d", "source.xlsx", stream.getvalue())
    headers, rows = source_layout(service, "d")
    assert headers == ["Material", "Filling line"]
    assert len(rows) == 1


def test_wheel_export_includes_unique_groups_and_plant_constraints_sheets():
    """Groups sheet avoids member-row double-counting and Plant constraints reports achieved totals."""
    from app.workspace.wheel_export import export_wheel

    repo = MemoryRepository()
    service = WorkspaceService(repo)
    repo.insert("datasets", "d", {"dataset_id": "d", "metadata": {"source_files": []}})
    repo.replace_tables(
        "d",
        {
            "production_version_masses": [
                {"plant": "PL02", "sefi": "S1", "sefi_plant_key": "S1/PL02", "production_version": "PV1", "lot_size_kg": 1500.0, "lot_size_litres": 1000.0}
            ]
        },
    )
    tank_rule = {
        "kind": "selection_bound",
        "constraint_id": "PL02_TANK_1000_MAX_LOTS_DAY",
        "description": "Max 1 lot/day on <=1000 L tank",
        "approval_status": "approved",
        "enforcement": "hard",
        "scope": {"plant": "PL02", "sefi": None},
        "lower": None,
        "upper": 1.0,
        "measure": {
            "op": "if",
            "args": [
                {"op": "lte", "args": [{"op": "field", "field": "group.pv_lot_litres"}, {"op": "literal", "value": 1000}]},
                {"op": "field", "field": "group.batches_per_day"},
                {"op": "literal", "value": 0},
            ],
        },
    }
    repo.insert(
        "runs",
        "r",
        {
            "run_id": "r",
            "dataset_id": "d",
            "results_ready": True,
            "metadata": {},
            "request": {
                "config": {
                    "demand_days": 80,
                    "productive_weeks": 16,
                    "business_rules": [tank_rule],
                }
            },
        },
    )
    repo.replace_tables(
        "r",
        {
            "solutions": [{"point_index": 1}],
            "groups": [
                {
                    "point_index": 1,
                    "plant": "PL02",
                    "sefi": "S1",
                    "proposed_subgroup": "G1",
                    "group_id": "gid-1",
                    "selected_pv": "PV1",
                    "nominal_lot_litres": 1000.0,
                    "effective_batch_litres": 900.0,
                    "group_size": 2,
                    "members": "M1|M2",
                    "group_demand_litres": 36000.0,
                    "wheel_roc_days": 2,
                    "frequency_per_week": 2.5,
                    "active_coverage_basis": "ADJUSTED_GROUP",
                    "coverage_days": 2.0,
                    "j_ch_contribution": 2.5,
                    "cycle_stock_strategy": "single",
                    "common_lines": "L1",
                }
            ],
            "members": [
                {
                    "point_index": 1,
                    "plant": "PL02",
                    "sefi": "S1",
                    "material": "M1",
                    "source_row": 2,
                    "source_sheet": "S",
                    "proposed_subgroup": "G1",
                    "proposed_subgroup_code": "G001",
                    "group_id": "gid-1",
                    "selected_pv": "PV1",
                    "nominal_lot_litres": 1000.0,
                    "wheel_roc_days": 2,
                    "frequency_per_week": 2.5,
                    "model_status": "modeled",
                },
                {
                    "point_index": 1,
                    "plant": "PL02",
                    "sefi": "S1",
                    "material": "M2",
                    "source_row": 3,
                    "source_sheet": "S",
                    "proposed_subgroup": "G1",
                    "proposed_subgroup_code": "G001",
                    "group_id": "gid-1",
                    "selected_pv": "PV1",
                    "nominal_lot_litres": 1000.0,
                    "wheel_roc_days": 2,
                    "frequency_per_week": 2.5,
                    "model_status": "modeled",
                },
            ],
        },
    )
    book = load_workbook(io.BytesIO(export_wheel(service, "r", 1)), data_only=True)
    assert book.sheetnames == ["Production wheel", "Groups", "Plant constraints", "Export notes"]

    groups_values = list(book["Groups"].values)
    assert len(groups_values) == 2  # header + 1 unique group (not 2 FINI rows)
    g = dict(zip(groups_values[0], groups_values[1]))
    assert g["Subgroup"] == "G001"
    assert g["FINIs in group"] == 2
    assert g["SEFI kg lot size of selected PV"] == 1500.0
    assert g["Batches per week"] == pytest.approx(2.5)
    assert g["Batches per day"] == pytest.approx(0.5)
    assert g["Number of batches"] == pytest.approx(40.0)

    cons_values = list(book["Plant constraints"].values)
    assert len(cons_values) == 2
    c = dict(zip(cons_values[0], cons_values[1]))
    assert c["Constraint ID"] == "PL02_TANK_1000_MAX_LOTS_DAY"
    assert c["Upper bound"] == pytest.approx(1.0)
    assert c["Achieved value (unique groups)"] == pytest.approx(0.5)
    assert c["Status"] == "Within bounds"

    notes_text = " ".join(str(v) for row in book["Export notes"].values for v in row if v)
    assert "must NOT be summed" in notes_text and "Groups sheet" in notes_text
