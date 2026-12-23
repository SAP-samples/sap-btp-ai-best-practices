"""Allowlist checks for governance columns of the DPP data-model workbook.

The uploaded contract workbook defines, per field, its obligation, cardinality
and access rights. These columns drive readiness and export behaviour, so an
unexpected value (a typo, or an edited workbook) should not be accepted
silently (finding #35). Each value outside the allowlist becomes a WARNING
validation finding on the import: the import still runs, and the finding is
visible in the import diagnostics. Approval of contract changes (diff against
the active contract, sign-off) is a separate workflow and not covered here.

Allowed values match the shipped data model (Textiles_DPP_DataModel_v2).
"""

from __future__ import annotations

from typing import Iterable

from app.kg.domain import FieldContract, FindingSeverity, ValidationFinding

# Obligation codes of the data model: mandatory, conditional, voluntary,
# mandatory for the PoC.
ALLOWED_OBLIGATIONS = frozenset({"M", "C", "V", "MP"})
ALLOWED_CARDINALITIES = frozenset({"0..1", "1..1", "0..n", "1..n"})
ALLOWED_ACCESS_RIGHTS = frozenset(
    {
        "Public",
        "Legitimate Interest",
        "Authority Only",
        "Consumer-controlled",
        "Public / Authority",
        "Public / Legitimate Interest",
    }
)

_CHECKS = (
    ("Obligation", "obligation", ALLOWED_OBLIGATIONS),
    ("Cardinality", "cardinality", ALLOWED_CARDINALITIES),
    ("Access Rights", "access_rights", ALLOWED_ACCESS_RIGHTS),
)


def contract_enum_findings(
    import_id: str, contracts: Iterable[FieldContract]
) -> list[ValidationFinding]:
    """Return one WARNING finding per unknown governance-column value.

    Empty cells are allowed (the shipped model has unassigned rows).

    Args:
        import_id: Import the findings belong to.
        contracts: Field contracts parsed from the workbook.

    Returns:
        Findings with code ``CONTRACT_UNKNOWN_<COLUMN>``.
    """

    findings: list[ValidationFinding] = []
    for contract in contracts:
        for column, attribute, allowed in _CHECKS:
            value = getattr(contract, attribute)
            if value is None or str(value).strip() in allowed:
                continue
            code = "CONTRACT_UNKNOWN_" + column.upper().replace(" ", "_")
            findings.append(
                ValidationFinding.create(
                    import_id,
                    FindingSeverity.WARNING,
                    code,
                    f"Contract field {contract.field_id} has an unknown {column} "
                    f"value {str(value)[:40]!r}; allowed: {', '.join(sorted(allowed))}.",
                )
            )
    return findings
