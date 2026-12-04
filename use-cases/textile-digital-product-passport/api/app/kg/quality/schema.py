"""Structured-output schema for Quality Report extraction.

Canonical location: this module is the single source of truth for the
``QualityReport`` contract. The production extraction service
(``app.kg.quality.extraction``) and the standalone comparison harness
(``scripts/quality_extraction/run.py``) both import ``QualityReport`` from here,
so there is exactly one definition to maintain.

This module defines ``QualityReport`` — the single Pydantic contract that BOTH
extraction paths (the direct configurable Responses call and every ``consensus_llm``
variant) must return. Using one schema for all runs is what makes their outputs
directly comparable.

Design decisions:

* **Hybrid structured shape.** Single-valued report facts are modelled as typed
  scalar sub-objects (metadata, product, assessment, ...). The heterogeneous,
  differently-shaped per-test tables in the PDF are modelled as *typed lists*
  (one entry per substance / per fibre / per interval / per component). This is
  the specific fix for the SAP Document AI failure, where a flat invoice-style
  line-item model exploded the varying test matrices into dozens of near-empty
  rows.
* **Raw string values.** Result cells are kept as strings so lab notations
  survive verbatim: ``n.d.``, ``< 4.0``, ``4-5`` (half-grade), ``(42 +/- 2) W/m2``.
  We never coerce these to numbers here; downstream standardization is a
  separate concern.
* **All fields Optional / nullable.** A field that is genuinely absent from a
  report becomes ``None`` instead of a hallucinated value. This also keeps the
  schema compatible with OpenAI Responses strict structured output (every field
  is declared) and with provider-native JSON-schema formatting.
* **Provider-portable.** Shallow nesting, only scalars / enums / arrays of
  simple objects, no recursion, no exotic constraints. This keeps the schema
  usable across OpenAI Responses ``responses.parse``, Gemini ``response_schema``,
  and Bedrock Converse ``outputConfig.textFormat`` (per the consensus-llm skill).

The QR identifiers referenced in field descriptions map to the workbook
DPP data model workbook (``20260721_Textiles_DPP_DataModel_v2_July2026_*.xlsx``), sheet
``Quality Report Data Model``. The six yellow QR fields (QR64, QR65, QR72, QR73,
QR82, QR83) are intentionally NOT represented here.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Enumerations
#
# Enums are kept as closed string sets where the report vocabulary is stable
# (verdicts, test types). Where the report may use wording we cannot fully
# enumerate, we keep a plain string field instead of an enum to avoid rejecting
# valid but unforeseen values.
# ---------------------------------------------------------------------------


class Verdict(str, Enum):
    """Pass/fail style verdict used across tests and the overall assessment.

    Mirrors the dropdown vocabulary in the data model (QR36, QR90-QR99). Kept
    permissive with an ``unknown`` escape hatch so a model never has to invent a
    value when the report is ambiguous.
    """

    passed = "passed"
    failed = "failed"
    not_applicable = "not_applicable"
    not_tested = "not_tested"
    not_assessed = "not_assessed"
    unknown = "unknown"


class ChemicalTestFamily(str, Enum):
    """Chemical safety test groupings (QR39-QR55).

    Each family corresponds to a section of the report whose result table lists
    many substances as rows and component/composite-sample IDs as columns.
    """

    apeo = "apeo"  # QR39-QR42 Alkylphenols / ethoxylates
    azo_arylamines = "azo_arylamines"  # QR43-QR45 Banned azo dyes / arylamines / aniline
    heavy_metals = "heavy_metals"  # QR46-QR50 Cd, Pb, As, Hg
    pah = "pah"  # QR51-QR52 Polycyclic aromatic hydrocarbons
    phthalates = "phthalates"  # QR53-QR55 Phthalate substances / sums


class ColourFastnessType(str, Enum):
    """Colour-fastness test types (QR56-QR75, excluding yellow QR64/65/72/73)."""

    water = "water"  # QR56-QR57
    perspiration_alkaline = "perspiration_alkaline"  # QR59
    perspiration_acid = "perspiration_acid"  # QR60
    laundering = "laundering"  # QR62-QR63
    dry_cleaning = "dry_cleaning"  # QR66
    rubbing_dry = "rubbing_dry"  # QR68
    rubbing_wet = "rubbing_wet"  # QR69
    light = "light"  # QR71 (Xenon arc, Blue Wool Scale)
    phenolic_yellowing = "phenolic_yellowing"  # QR74


class PhysicalTestType(str, Enum):
    """Physical performance test types (QR76-QR89, excluding yellow QR82/83)."""

    pilling = "pilling"  # QR76 (grade per rub interval)
    fuzzing = "fuzzing"  # QR77 (grade per rub interval)
    matting = "matting"  # QR78 (grade per rub interval)
    abrasion_rubs = "abrasion_rubs"  # QR80 (rubs before breakdown)
    abrasion_colour_change = "abrasion_colour_change"  # QR81 (colour change grade)
    tensile_max_force = "tensile_max_force"  # QR84 (grab method, N)
    tear_force = "tear_force"  # QR86 (Elmendorf, N)
    seam_slippage = "seam_slippage"  # QR88 (mm or N)
    # Not in the QR sheet; feeds DPP F067 (shrinkage after wash, ISO 6330 /
    # EN 25077). One entry per direction/wash cycle, value e.g. '-3.0'.
    dimensional_stability = "dimensional_stability"


# ---------------------------------------------------------------------------
# Header-level sub-objects (single value per report)
# ---------------------------------------------------------------------------


class ReportMetadata(BaseModel):
    """Report identification, laboratory, and contact fields (QR1-QR13)."""

    model_config = ConfigDict(extra="forbid")

    report_number: Optional[str] = Field(
        None, description="QR1 Report Number, e.g. 'QR-2026-0001'."
    )
    report_date: Optional[str] = Field(
        None, description="QR2 Report Date, ISO 8601 'YYYY-MM-DD' if determinable."
    )
    order_date: Optional[str] = Field(None, description="QR3 Order Date (YYYY-MM-DD).")
    testing_start_date: Optional[str] = Field(
        None, description="QR4 Start Date of Testing (YYYY-MM-DD)."
    )
    testing_end_date: Optional[str] = Field(
        None, description="QR5 End Date of Testing (YYYY-MM-DD)."
    )
    material_receipt_date: Optional[str] = Field(
        None, description="QR6 Material Receipt Date (YYYY-MM-DD)."
    )
    laboratory_name: Optional[str] = Field(
        None, description="QR7 Laboratory Name, e.g. 'Northwind Textile Testing Laboratory'."
    )
    laboratory_location: Optional[str] = Field(
        None, description="QR8 Laboratory Location / address."
    )
    aim_of_test: Optional[str] = Field(
        None,
        description="QR9 Aim of Test / Standard Reference, e.g. 'Client Quality "
        "Standards 05/2025'.",
    )
    client_contact_person: Optional[str] = Field(
        None, description="QR10 Client Contact Person."
    )
    laboratory_contact_person: Optional[str] = Field(
        None, description="QR11 Laboratory Contact Person."
    )
    approvers: list[str] = Field(
        default_factory=list,
        description="QR12/QR13 Report Approver(s); one string per approver, "
        "including role if given. Empty list if none stated.",
    )


class ProductIdentification(BaseModel):
    """Article, colour, brand, supplier and origin fields (QR14-QR22)."""

    model_config = ConfigDict(extra="forbid")

    material_id: Optional[str] = Field(
        None,
        description="QR14 Material ID: the product/material code(s). Identify each by "
        "DIGIT COUNT, which is 8 (base article), 13 (article + colour), or 16 (article "
        "+ colour + size). In '3252815300420 (3500804177)' this is '3252815300420' "
        "(13 digits). If the report covers MORE THAN ONE material, list ALL such codes "
        "here separated by a SINGLE SPACE, in printed order, e.g. "
        "'34912535 34433603'. Copy verbatim without surrounding parentheses.",
    )
    purchase_order_id: Optional[str] = Field(
        None,
        description="QR14 Purchase Order (PO) ID: the OTHER code accompanying the "
        "material ID (often shown in parentheses, but not reliably). It is whichever "
        "code is NOT an 8/13/16-digit material ID. In '3252815300420 (3500804177)' "
        "this is '3500804177'. Copy verbatim without surrounding parentheses.",
    )
    article_number: Optional[str] = Field(
        None, description="QR15 Article Number / Style, e.g. 'Ulole-W, 15957830'."
    )
    colour_id: Optional[str] = Field(None, description="QR16 Colour Number / Colour ID.")
    brand: Optional[str] = Field(None, description="QR17 Brand as printed on the report.")
    season: Optional[str] = Field(None, description="QR18 Season, e.g. '26.4'.")
    product_group: Optional[str] = Field(None, description="QR19 Product Group.")
    supplier_name: Optional[str] = Field(None, description="QR20 Supplier Name.")
    supplier_address: Optional[str] = Field(
        None, description="QR21 Supplier Address / Country."
    )
    country_of_destination: Optional[str] = Field(
        None, description="QR22 Country of Destination."
    )


class SampleDescription(BaseModel):
    """Sample identification and textile labelling fields (QR23-QR27)."""

    model_config = ConfigDict(extra="forbid")

    sample_description: Optional[str] = Field(
        None, description="QR23 Sample Description, e.g. '1 Shirt'."
    )
    type_of_test: Optional[str] = Field(
        None, description="QR24 Type of Test, e.g. 'Chemical / Physical'."
    )
    declared_fibre_composition: Optional[str] = Field(
        None,
        description="QR25 Declared Fibre Composition from the label, e.g. "
        "'51% Lyocell 49% Cotton'.",
    )
    care_symbols: Optional[str] = Field(
        None, description="QR26 Care Symbols (declared), ISO 3758."
    )
    care_instructions: Optional[str] = Field(
        None, description="QR27 Care Instructions (free text)."
    )


class Component(BaseModel):
    """One entry of the component structure (QR28-QR33), repeatable.

    Components use hierarchical IDs such as '1.1' (woven fabric), '1.1.1' (yarn),
    '1.2' (tape), '1.3' (button). Emit one entry per component listed in the
    'Testing Material' section.
    """

    model_config = ConfigDict(extra="forbid")

    component_id: Optional[str] = Field(
        None, description="QR28 Component ID / hierarchical ID, e.g. '1.1'."
    )
    description: Optional[str] = Field(
        None, description="QR29 Component Description, e.g. 'Woven fabric'."
    )
    processing_area: Optional[str] = Field(
        None, description="QR30 Component Processing Area, e.g. 'Body'."
    )
    finishing: Optional[str] = Field(
        None, description="QR31 Component Finishing, e.g. 'Yarn dyed'."
    )
    colour: Optional[str] = Field(None, description="QR32 Component Colour.")
    material_composition: Optional[str] = Field(
        None, description="QR33 Component Material Composition, e.g. '51 % CLY, 49 % CO'."
    )


class FibreComposition(BaseModel):
    """Fibre composition analysis results (QR34-QR38)."""

    model_config = ConfigDict(extra="forbid")

    determined_composition: Optional[str] = Field(
        None,
        description="QR34 Determined Fibre Composition, e.g. '61% Lyocell, 39% Cotton'.",
    )
    test_method: Optional[str] = Field(
        None, description="QR35 Fibre Composition Test Method / standard reference."
    )
    verdict: Optional[Verdict] = Field(
        None, description="QR36 Fibre Composition Pass/Fail."
    )
    deviation: Optional[str] = Field(
        None,
        description="QR37 Fibre Composition Deviation from the declared value, e.g. "
        "'+10% Lyocell, -10% Cotton'.",
    )
    regulatory_tolerance: Optional[str] = Field(
        None, description="QR38 Regulatory Tolerance, e.g. '+/-3%'."
    )


# ---------------------------------------------------------------------------
# Line-item-level list entries (the heterogeneous per-test tables)
# ---------------------------------------------------------------------------


class ChemicalObservation(BaseModel):
    """One chemical-safety measurement (QR39-QR55).

    Emit one entry per (substance x component/composite-sample) cell of a
    chemical result table. Values are kept as raw strings ('n.d.', '< 4.0').
    """

    model_config = ConfigDict(extra="forbid")

    test_family: Optional[ChemicalTestFamily] = Field(
        None, description="Which chemical test section this row belongs to."
    )
    substance: Optional[str] = Field(
        None,
        description="Substance / analyte name, e.g. 'Nonylphenol (NP)', or a sum row "
        "label such as 'Sum APEO'.",
    )
    component_id: Optional[str] = Field(
        None,
        description="Component or composite-sample column this value came from, e.g. "
        "'1.1', '1.2 C1'. Null if the table has a single unlabelled column.",
    )
    value: Optional[str] = Field(
        None, description="Raw result cell verbatim, e.g. 'n.d.' or a numeric string."
    )
    reporting_limit: Optional[str] = Field(
        None, description="Reporting limit (RL) column value, e.g. '< 4.0'."
    )
    unit: Optional[str] = Field(None, description="Unit, typically 'mg/kg'.")
    method: Optional[str] = Field(
        None, description="Test method / standard reference for this family."
    )
    verdict: Optional[Verdict] = Field(
        None, description="Verdict for this substance/family if the report states one."
    )


class ColourFastnessResult(BaseModel):
    """One colour-fastness measurement (QR56-QR75, excluding yellow fields).

    Emit one entry per reported grade. Colour-fastness tests are NOT uniform:

    * water / perspiration / laundering / dry cleaning report a set of
      per-adjacent-fibre STAINING grades plus one CHANGE-OF-COLOUR grade of the
      specimen itself.
    * rubbing reports directional staining grades only (Longitudinal / Cross,
      each dry and wet); there is NO change-of-colour row -> use ``direction``,
      leave ``attribute`` null.
    * light (Xenon arc) reports a single Blue-Wool colour-fastness rating; there
      is neither staining nor change-of-colour axis -> leave ``attribute`` and
      ``adjacent_fibre`` null and put the rating in ``grade``.
    * phenolic yellowing reports a single fastness grade.

    Grades are kept as raw strings to preserve half-grades ('4-5').
    """

    model_config = ConfigDict(extra="forbid")

    test_type: Optional[ColourFastnessType] = Field(
        None, description="Colour-fastness test type."
    )
    component_id: Optional[str] = Field(
        None, description="Component column this grade belongs to, e.g. '1.1'."
    )
    attribute: Optional[str] = Field(
        None,
        description="Fastness dimension this grade reports. Use 'staining' for a "
        "grade against an adjacent fibre, or 'change_of_colour' for the change of "
        "the specimen's own colour. Leave null when the test has neither axis "
        "(e.g. rubbing directional grades, single light rating).",
    )
    direction: Optional[str] = Field(
        None,
        description="Specimen mounting direction for rubbing fastness, verbatim, "
        "e.g. 'Direction 1 - dry', 'Direction 2 - wet', or 'Longitudinal', 'Cross'. "
        "Null for non-rubbing tests.",
    )
    adjacent_fibre: Optional[str] = Field(
        None,
        description="For staining rows, the adjacent fibre, e.g. 'Cotton', 'Wool'. "
        "Null for change-of-colour, rubbing, and light rows.",
    )
    grade: Optional[str] = Field(
        None,
        description="Grade verbatim, e.g. '4-5' (half-grade), '4', or a Blue Wool "
        "Scale grade for light fastness.",
    )
    method: Optional[str] = Field(
        None, description="Test method / standard reference for this test type."
    )
    verdict: Optional[Verdict] = Field(
        None, description="Verdict if the report states one for this test."
    )


class PhysicalTestResult(BaseModel):
    """One physical-performance measurement (QR76-QR89, excluding yellow fields).

    Emit one entry per reported value. For interval-based grades (pilling,
    fuzzing, matting) emit one entry per rub interval. Values stay as raw strings
    to preserve notations such as '> 20000' and grades such as '3-4'.
    """

    model_config = ConfigDict(extra="forbid")

    test_type: Optional[PhysicalTestType] = Field(
        None, description="Physical test type."
    )
    component_id: Optional[str] = Field(
        None, description="Component / specimen column, e.g. '1.1'."
    )
    interval: Optional[str] = Field(
        None,
        description="Rub interval for pilling/fuzzing/matting, e.g. '2000 rubs'. Null "
        "for tests without intervals.",
    )
    value: Optional[str] = Field(
        None,
        description="Result verbatim: a grade ('4-5'), a rub count ('> 20000'), or a "
        "force value string.",
    )
    unit: Optional[str] = Field(
        None, description="Unit where applicable, e.g. 'N', 'mm', 'rubs'."
    )
    method: Optional[str] = Field(
        None, description="Test method / standard reference for this test type."
    )
    verdict: Optional[Verdict] = Field(
        None, description="Verdict if the report states one for this test."
    )


# ---------------------------------------------------------------------------
# Assessment and catalogue header-level sub-objects
# ---------------------------------------------------------------------------


class OverallAssessment(BaseModel):
    """Overall verdicts, regional compliance, and testing limitations (QR90-QR101)."""

    model_config = ConfigDict(extra="forbid")

    total_assessment: Optional[Verdict] = Field(
        None, description="QR90 Total Assessment (report level)."
    )
    physical_tests_verdict: Optional[Verdict] = Field(
        None, description="QR91 Physical Tests overall verdict."
    )
    fibre_composition_verdict: Optional[Verdict] = Field(
        None, description="QR92 Fibre Composition overall verdict."
    )
    chemical_tests_verdict: Optional[Verdict] = Field(
        None, description="QR93 Chemical Tests overall verdict."
    )
    gots_verdict: Optional[Verdict] = Field(None, description="QR94 GOTS overall verdict.")
    eu_reach_pop_verdict: Optional[Verdict] = Field(
        None, description="QR95 EU (REACH, POP) compliance verdict."
    )
    eu_svhc_verdict: Optional[Verdict] = Field(
        None, description="QR96 EU (SVHC) compliance verdict."
    )
    switzerland_verdict: Optional[Verdict] = Field(
        None, description="QR97 Switzerland compliance verdict."
    )
    middle_east_verdict: Optional[Verdict] = Field(
        None, description="QR98 Middle East compliance verdict."
    )
    north_america_verdict: Optional[Verdict] = Field(
        None, description="QR99 North America compliance verdict."
    )
    tests_not_performed: list[str] = Field(
        default_factory=list,
        description="QR100 Tests not performed (e.g. due to material shortage); one "
        "test name per entry.",
    )
    reason_for_non_performance: Optional[str] = Field(
        None, description="QR101 Reason for non-performance."
    )


class LimitValueCatalogues(BaseModel):
    """Applied standards and product-type classification (QR102-QR106)."""

    model_config = ConfigDict(extra="forbid")

    client_quality_standard_version: Optional[str] = Field(
        None, description="QR102 Client (brand owner) quality standard version."
    )
    client_rsl_version: Optional[str] = Field(
        None, description="QR103 Client restricted substances list (RSL) version."
    )
    gots_version: Optional[str] = Field(None, description="QR104 GOTS version.")
    reach_reference: Optional[str] = Field(
        None, description="QR105 REACH regulation reference."
    )
    applicable_product_type: Optional[str] = Field(
        None, description="QR106 Applicable product type for limit values."
    )


# ---------------------------------------------------------------------------
# Top-level contract
# ---------------------------------------------------------------------------


class QualityReport(BaseModel):
    """Full extraction contract for a textile laboratory quality test report.

    This is the ``output_model`` passed to both the direct Responses call and
    every consensus variant. Every top-level section is required to be present
    (so strict structured output is satisfied), but all leaf fields inside are
    optional / nullable and lists may be empty.
    """

    model_config = ConfigDict(extra="forbid")

    report_metadata: ReportMetadata = Field(
        default_factory=ReportMetadata, description="Report identification (QR1-QR13)."
    )
    product_identification: ProductIdentification = Field(
        default_factory=ProductIdentification,
        description="Article and supplier identification (QR14-QR22).",
    )
    sample_description: SampleDescription = Field(
        default_factory=SampleDescription,
        description="Sample and labelling (QR23-QR27).",
    )
    components: list[Component] = Field(
        default_factory=list,
        description="Component structure (QR28-QR33); one entry per component.",
    )
    fibre_composition: FibreComposition = Field(
        default_factory=FibreComposition,
        description="Fibre composition results (QR34-QR38).",
    )
    chemical_tests: list[ChemicalObservation] = Field(
        default_factory=list,
        description="Chemical safety observations (QR39-QR55); one entry per "
        "substance x component cell.",
    )
    colour_fastness: list[ColourFastnessResult] = Field(
        default_factory=list,
        description="Colour-fastness results (QR56-QR75 minus yellow); one entry per "
        "reported grade.",
    )
    physical_tests: list[PhysicalTestResult] = Field(
        default_factory=list,
        description="Physical performance results (QR76-QR89 minus yellow); one entry "
        "per reported value.",
    )
    overall_assessment: OverallAssessment = Field(
        default_factory=OverallAssessment,
        description="Overall verdicts and limitations (QR90-QR101).",
    )
    limit_value_catalogues: LimitValueCatalogues = Field(
        default_factory=LimitValueCatalogues,
        description="Applied standards and product type (QR102-QR106).",
    )
