"""Regression tests for how diagram analysis merges and verifies model evidence.

Covers three security-scan findings in
``app/services/metal_composition/workflow/diagrams.py``:

- Batch merge must take the metal share, certainty, basis and composition
  together from one winning batch (no max-share / any-exact mixing).
- Zoom refinement must be merged page by page into the base answer instead of
  replacing it, so evidence from pages that were not zoomed survives.
- Evidence citing files/pages that were never sent to the model must not
  become matched evidence, and stated value + unit beats a conflicting
  model-supplied gram value.

Run:
    cd api && python3 -m pytest tests/test_diagram_evidence.py -q -p no:cacheprovider
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Callable, Dict, List

from app.services.metal_composition.config import MetalCompositionSettings
from app.services.metal_composition.workflow.types import (
    DiagramPayload,
    RenderedDiagramPage,
    ZoomedDiagramCrop,
)

ROOT = Path(__file__).resolve().parents[2]
DIAGRAMS_MODULE = "app.services.metal_composition.workflow.diagrams"


def _settings(**overrides) -> MetalCompositionSettings:
    """Build test settings with page routing disabled.

    Args:
        **overrides: Settings fields to override.

    Returns:
        A MetalCompositionSettings instance.
    """
    return MetalCompositionSettings(
        workbook_path=ROOT / "data" / "Material Master.xlsb",
        api_env_path=ROOT / "api" / ".env",
        diagram_page_routing_enabled=False,
        **overrides,
    )


def _page(page_ref: str, source_filename: str, page_number: int, sequence_index: int) -> RenderedDiagramPage:
    """Build one fake rendered PDF page.

    Args:
        page_ref: Stable page token (e.g. "P1").
        source_filename: Original PDF name.
        page_number: 1-based page number in that PDF.
        sequence_index: Order of the page across all documents.

    Returns:
        A RenderedDiagramPage with tiny placeholder image bytes.
    """
    return RenderedDiagramPage(
        page_ref=page_ref,
        source_document_index=0,
        filename=f"{Path(source_filename).stem}_page_{page_number}.png",
        content_type="image/png",
        data=b"png",
        sequence_index=sequence_index,
        source_filename=source_filename,
        page_number=page_number,
        rendered_width=32,
        rendered_height=32,
    )


def _llm_returning(responder: Callable[[Dict[str, Any]], Dict[str, Any]], calls: List[Dict[str, Any]]):
    """Build a fake LLM client whose answer is computed from the request.

    Args:
        responder: Function mapping the request kwargs to the JSON answer.
        calls: List that receives the kwargs of every call.

    Returns:
        An object exposing ``invoke_native_chat_completion`` like LLMClient.
    """

    def invoke(**kwargs):
        calls.append(kwargs)
        content = json.dumps(responder(kwargs))
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))]
        )

    return types.SimpleNamespace(invoke_native_chat_completion=invoke)


def _source_labels(kwargs: Dict[str, Any]) -> str:
    """Join all text blocks of one LLM request (prompt and source labels).

    Args:
        kwargs: The request kwargs captured by the fake LLM.

    Returns:
        All text blocks concatenated with newlines.
    """
    return "\n".join(
        block["text"] for block in kwargs["messages"][-1]["content"] if block.get("type") == "text"
    )


def _steel_composition(total_grams: float, steel_grams: float) -> Dict[str, Any]:
    """Build a model composition payload with only steel.

    Args:
        total_grams: Total item weight in grams.
        steel_grams: Steel grams (also the total metal grams).

    Returns:
        A composition dict in the model output schema.
    """
    return {
        "is_metal_item": True,
        "total_weight_grams": total_grams,
        "estimated_total_metal_grams": steel_grams,
        "top_level_grams": {"steel": steel_grams, "aluminum": 0.0, "copper": 0.0, "cast_iron": 0.0},
        "steel_subtype_grams": {},
        "confidence": 0.6,
        "reasoning": "Steel body of the assembly.",
    }


def test_batch_merge_takes_share_certainty_and_composition_from_one_batch(monkeypatch):
    """A 1000 g assembly: the assembly page says 10 % metal (100 g steel); a shaft
    detail page alone says 1.0 and "exact". The merged answer must keep the
    assembly-page decision as one unit instead of max share + any exact."""
    from app.services.metal_composition.workflow.diagrams import analyze_diagrams

    pages = [
        _page("P1", "assembly.pdf", 1, 0),
        _page("P2", "shaft_detail.pdf", 1, 1),
    ]
    monkeypatch.setattr(f"{DIAGRAMS_MODULE}.render_diagram_pages", lambda _p, _s: (pages, [{}, {}]))

    def responder(kwargs):
        if "assembly.pdf" in _source_labels(kwargs):
            return {
                "is_likely_metal_item": True,
                "estimated_metal_share": 0.1,
                "metal_share_certainty": "estimated",
                "metal_share_basis": "explicit_partial_non_metal",
                "metal_share_reasoning": "Assembly is mostly polymer housing.",
                "non_metal_evidence": ["Polymer housing"],
                "material_evidence": [
                    {
                        "applies_to_current_item": True,
                        "raw_material": "steel",
                        "normalized_metal": "steel",
                        "source_filename": "assembly.pdf",
                        "page_number": 1,
                        "is_explicit": True,
                        "match_confidence": 0.9,
                    }
                ],
                "composition": _steel_composition(1000.0, 100.0),
            }
        return {
            "is_likely_metal_item": True,
            "estimated_metal_share": 1.0,
            "metal_share_certainty": "exact",
            "metal_share_basis": "explicit_full_metal",
            "metal_share_reasoning": "The shaft is solid steel.",
            "material_evidence": [
                {
                    "applies_to_current_item": True,
                    "raw_material": "steel shaft",
                    "normalized_metal": "steel",
                    "source_filename": "shaft_detail.pdf",
                    "page_number": 1,
                    "is_explicit": True,
                    "match_confidence": 0.95,
                }
            ],
        }

    calls: List[Dict[str, Any]] = []
    result = analyze_diagrams(
        [DiagramPayload(filename="assembly.pdf", content_type="application/pdf", data=b"%PDF")],
        _settings(max_diagram_images=1, diagram_batch_max_concurrency=1),
        _llm_returning(responder, calls),
        source_summary={"total_weight_gram": 1000.0},
    )

    assert len(calls) == 2  # one call per batch
    assert result["estimated_metal_share"] == 0.1
    assert result["metal_share_certainty"] == "estimated"
    assert result["metal_share_basis"] == "explicit_partial_non_metal"
    assert result["metal_share_reasoning"] == "Assembly is mostly polymer housing."
    assert result["composition"]["top_level_grams"]["steel"] == 100.0
    # List evidence is still merged from both batches.
    cited_files = {item["source_filename"] for item in result["material_evidence"]}
    assert cited_files == {"assembly.pdf", "shaft_detail.pdf"}


def test_zoom_refinement_keeps_evidence_from_pages_that_were_not_zoomed(monkeypatch):
    """Base pass: weight on file B page 1, material on file A page 2. Zoom only
    on A page 2; the refinement returns no weight evidence. The weight from
    B page 1 must survive and the material must come from the refinement."""
    from app.services.metal_composition.workflow.diagrams import analyze_diagrams

    pages = [
        _page("P1", "drawing_a.pdf", 1, 0),
        _page("P2", "drawing_a.pdf", 2, 1),
        _page("P3", "drawing_b.pdf", 1, 2),
    ]
    monkeypatch.setattr(f"{DIAGRAMS_MODULE}.render_diagram_pages", lambda _p, _s: (pages, [{}, {}, {}]))

    def fake_render_zoom_crops(_rendered_pages, *, zoom_requests, settings):  # noqa: ARG001
        crop = ZoomedDiagramCrop(
            crop_ref="Z1",
            page_ref="P2",
            filename="drawing_a_zoom.png",
            content_type="image/png",
            data=b"png",
            normalized_box={"x0": 0.1, "y0": 0.1, "x1": 0.4, "y1": 0.3},
            source_filename="drawing_a.pdf",
            page_number=2,
        )
        return [crop], [{"crop_ref": "Z1", "page_ref": "P2", "source_filename": "drawing_a.pdf", "page_number": 2}], []

    monkeypatch.setattr(f"{DIAGRAMS_MODULE}.render_zoom_crops", fake_render_zoom_crops)

    base_answer = {
        "is_likely_metal_item": True,
        "estimated_metal_share": 1.0,
        "metal_share_certainty": "estimated",
        "metal_share_basis": "explicit_full_metal",
        "weight_evidence": [
            {
                "applies_to_current_item": True,
                "raw_weight": "2.6 kg",
                "numeric_value": 2.6,
                "unit": "kg",
                "source_excerpt": "Calculated weight 2.6 kg",
                "source_filename": "drawing_b.pdf",
                "page_number": 1,
                "is_explicit": True,
                "match_confidence": 0.95,
            }
        ],
        "material_evidence": [
            {
                "applies_to_current_item": True,
                "raw_material": "unreadable grade",
                "normalized_metal": None,
                "source_filename": "drawing_a.pdf",
                "page_number": 2,
                "is_explicit": True,
                "match_confidence": 0.3,
            }
        ],
        "uncertainty_notes": ["Material grade on drawing A page 2 is unreadable."],
        "zoom_requests": [
            {"page_ref": "P2", "reason": "Unreadable grade.", "normalized_box": [0.1, 0.1, 0.4, 0.3]}
        ],
    }
    refinement_answer = {
        "is_likely_metal_item": True,
        "estimated_metal_share": 1.0,
        "metal_share_certainty": "estimated",
        "metal_share_basis": "explicit_full_metal",
        "weight_evidence": [],
        "material_evidence": [
            {
                "applies_to_current_item": True,
                "raw_material": "EN-GJL-250 cast iron",
                "normalized_metal": "cast_iron",
                "source_filename": "drawing_a.pdf",
                "page_number": 2,
                "is_explicit": True,
                "match_confidence": 0.97,
            }
        ],
        "uncertainty_notes": [],
        "zoom_requests": [],
    }

    calls: List[Dict[str, Any]] = []
    result = analyze_diagrams(
        [DiagramPayload(filename="drawing_a.pdf", content_type="application/pdf", data=b"%PDF")],
        _settings(),
        _llm_returning(lambda _kwargs: base_answer if not calls[1:] else refinement_answer, calls),
        source_summary={"total_weight_gram": 2600.0},
    )

    assert len(calls) == 2
    assert result["zoom_diagnostics"]["refinement_applied"] is True
    assert result["matched_weight_grams"] == 2600.0
    assert result["matched_weight_evidence"]["source_filename"] == "drawing_b.pdf"
    assert result["matched_metal_type"] == "cast_iron"
    # The superseded base item from the zoomed page is gone.
    assert [item["raw_material"] for item in result["material_evidence"]] == ["EN-GJL-250 cast iron"]
    assert result["uncertainty_notes"] == []


def test_unsent_citations_are_rejected_and_unit_beats_normalized_grams(monkeypatch):
    """Only drawing.pdf page 1 is sent. Evidence citing another file or another
    page is not explicit and cannot become matched evidence; "2.4 kg" with
    normalized_grams 2.4 must give 2400 g."""
    from app.services.metal_composition.workflow.diagrams import analyze_diagrams

    pages = [_page("P1", "drawing.pdf", 1, 0)]
    monkeypatch.setattr(f"{DIAGRAMS_MODULE}.render_diagram_pages", lambda _p, _s: (pages, [{}]))

    def weight(value: float, filename: str, page_number: int, confidence: float) -> Dict[str, Any]:
        """Build one weight-evidence item claiming ``value`` kg."""
        return {
            "applies_to_current_item": True,
            "raw_weight": f"{value} kg",
            "numeric_value": value,
            "unit": "kg",
            "normalized_grams": value,  # wrong on purpose: kg value passed as grams
            "source_excerpt": f"Calculated weight {value} kg",
            "source_filename": filename,
            "page_number": page_number,
            "is_explicit": True,
            "match_confidence": confidence,
        }

    answer = {
        "is_likely_metal_item": True,
        "estimated_metal_share": 1.0,
        "metal_share_basis": "explicit_full_metal",
        "weight_evidence": [
            weight(9.9, "never_uploaded.pdf", 1, 0.99),
            weight(7.7, "drawing.pdf", 5, 0.99),
        ],
        "material_evidence": [
            {
                "applies_to_current_item": True,
                "raw_material": "copper",
                "normalized_metal": "copper",
                "source_filename": "never_uploaded.pdf",
                "page_number": 1,
                "is_explicit": True,
                "match_confidence": 0.99,
            }
        ],
    }

    result = analyze_diagrams(
        [DiagramPayload(filename="drawing.pdf", content_type="application/pdf", data=b"%PDF")],
        _settings(),
        _llm_returning(lambda _kwargs: answer, []),
        source_summary={"total_weight_gram": 2400.0},
    )

    assert result["matched_weight_grams"] is None
    assert result["matched_weight_evidence"] == {}
    assert result["matched_material_evidence"] == {}
    assert all(item["citation_verified"] is False for item in result["weight_evidence"])
    assert all(item["is_explicit"] is False for item in result["weight_evidence"])
    # The fallback composition does not pick up the fabricated copper evidence.
    assert result["composition"]["top_level_grams"]["copper"] == 0.0

    # Same value cited on the page that was actually sent: accepted, and the
    # stated "2.4 kg" wins over the conflicting normalized_grams of 2.4.
    answer["weight_evidence"] = [weight(2.4, "drawing.pdf", 1, 0.99)]
    answer["material_evidence"] = []
    result = analyze_diagrams(
        [DiagramPayload(filename="drawing.pdf", content_type="application/pdf", data=b"%PDF")],
        _settings(),
        _llm_returning(lambda _kwargs: answer, []),
        source_summary={"total_weight_gram": 2400.0},
    )

    assert result["matched_weight_grams"] == 2400.0
    assert result["matched_weight_evidence"]["citation_verified"] is True


def test_certainty_is_not_inferred_exact_from_an_unverified_weight():
    """The "exact" inference for responses without certainty requires a matched
    weight whose citation was verified."""
    from app.services.metal_composition.workflow.diagrams import _normalize_metal_share_certainty

    weight = {"numeric_value": 2.4, "unit": "kg"}
    assert (
        _normalize_metal_share_certainty(
            None,
            metal_share_basis="explicit_full_metal",
            matched_weight_evidence={**weight, "citation_verified": False},
        )
        == "estimated"
    )
    assert (
        _normalize_metal_share_certainty(
            None,
            metal_share_basis="explicit_full_metal",
            matched_weight_evidence={**weight, "citation_verified": True},
        )
        == "exact"
    )
