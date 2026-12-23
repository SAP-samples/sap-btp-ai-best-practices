"""Regression tests for weight validation in the Section 232 15% exemption.

Covers finding #37: negative, non-finite or over-100% metal weights must not
lower the affected-metal share below the exemption threshold.

Run:
    pytest tests/test_section_232_weight_validation.py -v
"""

from __future__ import annotations

import math
import unittest

from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.services.metal_composition.service import get_metal_composition_service
from app.main import app
from app.models.metal_composition import Section232DirectClassificationRequest
from app.services.metal_composition.section_232_rules_engine import (
    apply_section_232_weight_override,
)


def _request(**overrides):
    """Build a direct classification payload with optional field overrides."""
    payload = {
        "hts_code": "7308.90.95",
        "total_weight_grams": 1000.0,
        "top_level_grams": {"steel": 100.0, "aluminum": 0.0, "copper": 0.0},
    }
    payload.update(overrides)
    return payload


class DirectClassificationRequestValidationTests(unittest.TestCase):
    """Request-level checks that turn impossible weights into 422 errors."""

    def test_accepts_consistent_weights(self) -> None:
        request = Section232DirectClassificationRequest.model_validate(_request())
        self.assertEqual(request.top_level_grams.affected_metal_grams(), 100.0)

    def test_rejects_negative_metal_grams(self) -> None:
        with self.assertRaises(ValidationError):
            Section232DirectClassificationRequest.model_validate(
                _request(top_level_grams={"steel": 900.0, "aluminum": -850.0})
            )

    def test_rejects_non_finite_values(self) -> None:
        for bad in (math.inf, math.nan):
            with self.subTest(value=bad), self.assertRaises(ValidationError):
                Section232DirectClassificationRequest.model_validate(
                    _request(top_level_grams={"steel": bad})
                )
        with self.assertRaises(ValidationError):
            Section232DirectClassificationRequest.model_validate(
                _request(total_weight_grams=math.inf)
            )

    def test_rejects_zero_or_negative_total(self) -> None:
        for bad in (0.0, -5.0):
            with self.subTest(total=bad), self.assertRaises(ValidationError):
                Section232DirectClassificationRequest.model_validate(
                    _request(total_weight_grams=bad)
                )

    def test_rejects_metal_sum_above_total(self) -> None:
        with self.assertRaises(ValidationError):
            Section232DirectClassificationRequest.model_validate(
                _request(top_level_grams={"steel": 800.0, "copper": 300.0})
            )

    def test_route_answers_422_for_negative_grams(self) -> None:
        # The service is never reached: validation fails first. A stand-in
        # avoids building the real service, which needs a HANA binding.
        app.dependency_overrides[get_metal_composition_service] = lambda: object()
        try:
            response = TestClient(app).post(
                "/api/metal-composition/section-232/classify",
                json=_request(top_level_grams={"steel": 900.0, "aluminum": -850.0}),
            )
        finally:
            app.dependency_overrides.clear()
        self.assertEqual(response.status_code, 422)


class WeightOverrideGuardTests(unittest.TestCase):
    """Defensive checks inside the override for workflow-produced weights."""

    def _apply(self, total, grams):
        """Run the override on a ``subject`` assessment with the given weights."""
        return apply_section_232_weight_override(
            final_composition={"total_weight_grams": total, "top_level_grams": grams},
            diagram_output={"metal_share_certainty": "exact"},
            section_payload={"decision": "subject", "confidence": 0.8},
        )

    def test_negative_metal_weight_does_not_trigger_exemption(self) -> None:
        updated, diagnostics = self._apply(1000.0, {"steel": 900.0, "aluminum": -850.0})
        self.assertEqual(updated["decision"], "subject")
        self.assertFalse(diagnostics["override_applied"])
        self.assertEqual(diagnostics["reason"], "invalid_weight_data")
        self.assertTrue(updated["needs_human_review"])

    def test_non_finite_weight_does_not_trigger_exemption(self) -> None:
        updated, diagnostics = self._apply(math.inf, {"steel": 100.0})
        self.assertEqual(updated["decision"], "subject")
        self.assertEqual(diagnostics["reason"], "invalid_weight_data")
        self.assertIsNone(diagnostics["affected_metal_weight_grams"])

    def test_metal_above_total_is_invalid(self) -> None:
        updated, diagnostics = self._apply(100.0, {"steel": 500.0})
        self.assertEqual(updated["decision"], "subject")
        self.assertEqual(diagnostics["reason"], "invalid_weight_data")

    def test_valid_low_share_still_applies_exemption(self) -> None:
        updated, diagnostics = self._apply(1000.0, {"steel": 100.0})
        self.assertEqual(updated["decision"], "not_subject")
        self.assertEqual(diagnostics["reason"], "exact_below_threshold")


if __name__ == "__main__":
    unittest.main()
