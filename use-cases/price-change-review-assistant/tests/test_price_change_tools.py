from __future__ import annotations

import unittest
from datetime import datetime, timezone
from decimal import Decimal

from api.app.price_changes.models import AgentProposal
from api.app.price_changes.tools import (
    PriceChangeTools,
    calculate_new_price,
    resolve_effective_date,
    validate_price_change_proposal,
)


class PriceChangeToolsTests(unittest.TestCase):
    def test_lookup_methods_delegate_to_s4_lookup_repository(self) -> None:
        class PersistenceRepository:
            pass

        class LookupRepository:
            def __init__(self) -> None:
                self.calls: list[tuple[str, tuple[object, ...]]] = []

            def find_supplier_by_email(self, email: str) -> dict:
                self.calls.append(("find_supplier_by_email", (email,)))
                return {"status": "found", "supplier": {"supplier_id": "SUP001"}}

            def find_supplier_by_id(self, supplier_id: str) -> dict:
                self.calls.append(("find_supplier_by_id", (supplier_id,)))
                return {"status": "found", "supplier": {"supplier_id": "SUP001"}}

            def find_supplier_by_name(self, name_or_company: str) -> dict:
                self.calls.append(("find_supplier_by_name", (name_or_company,)))
                return {"status": "found", "candidates": [{"supplier_id": "SUP001"}]}

            def find_material_by_number(self, material_number: str) -> dict:
                self.calls.append(("find_material_by_number", (material_number,)))
                return {"status": "found", "candidates": [{"material_code": "A8510032"}]}

            def search_materials_by_description(self, query: str, supplier_id: str | None = None) -> dict:
                self.calls.append(("search_materials_by_description", (query, supplier_id)))
                return {"status": "found", "candidates": [{"material_code": "A8510032"}]}

            def get_current_supplier_material_price(self, supplier_id: str, material_number: str) -> dict:
                self.calls.append(("get_current_supplier_material_price", (supplier_id, material_number)))
                return {"status": "found", "price": {"current_price": "180.00"}}

            def find_supplier_material_price_candidates(
                self,
                supplier_candidates: list[dict],
                material_candidates: list[dict],
                purchasing_organizations: list[str] | None = None,
                info_record_categories: list[str] | None = None,
                plants: list[str] | None = None,
            ) -> dict:
                """Record price-candidate lookup calls and return a fake response.

                Args:
                    supplier_candidates: Supplier candidates passed by the facade.
                    material_candidates: Material candidates passed by the facade.
                    purchasing_organizations: Optional purchasing organizations.
                    info_record_categories: Optional info-record categories.
                    plants: Optional plants.

                Returns:
                    Fake ambiguous lookup response.
                """
                self.calls.append(
                    (
                        "find_supplier_material_price_candidates",
                        (
                            supplier_candidates,
                            material_candidates,
                            purchasing_organizations,
                            info_record_categories,
                            plants,
                        ),
                    )
                )
                return {"status": "ambiguous", "candidates": []}

        lookup = LookupRepository()
        tools = PriceChangeTools(PersistenceRepository(), lookup)

        self.assertEqual(tools.find_supplier_by_email("supplier@example.com")["status"], "found")
        self.assertEqual(tools.find_supplier_by_id("SUP001")["status"], "found")
        self.assertEqual(tools.find_supplier_by_name("Tech")["status"], "found")
        self.assertEqual(tools.find_material_by_number("A8510032")["status"], "found")
        self.assertEqual(tools.search_materials_by_description("helmet", supplier_id="SUP001")["status"], "found")
        self.assertEqual(tools.get_current_supplier_material_price("SUP001", "A8510032")["status"], "found")
        self.assertEqual(
            tools.find_supplier_material_price_candidates(
                [{"supplier": "1009001"}],
                [{"material_code": "A8510032"}],
                purchasing_organizations=["1010"],
            )["status"],
            "ambiguous",
        )
        self.assertEqual(
            [name for name, _args in lookup.calls],
            [
                "find_supplier_by_email",
                "find_supplier_by_id",
                "find_supplier_by_name",
                "find_material_by_number",
                "search_materials_by_description",
                "get_current_supplier_material_price",
                "find_supplier_material_price_candidates",
            ],
        )

    def test_calculate_absolute_price(self) -> None:
        self.assertEqual(calculate_new_price(Decimal("10.00"), "absolute", "14.99"), "14.99")

    def test_calculate_relative_percent_price(self) -> None:
        self.assertEqual(calculate_new_price(Decimal("100.00"), "relative_percent", "4.5"), "104.50")

    def test_calculate_relative_percent_accepts_percent_suffix(self) -> None:
        self.assertEqual(calculate_new_price(Decimal("89.00"), "relative_percent", "4.5%"), "93.01")

    def test_calculate_relative_amount_price(self) -> None:
        self.assertEqual(calculate_new_price(Decimal("32.00"), "relative_amount", "2.00"), "34.00")

    def test_resolve_effective_date_uses_email_date(self) -> None:
        email_date = datetime(2026, 4, 27, 10, 0, tzinfo=timezone.utc)

        self.assertEqual(resolve_effective_date("today", email_date), "2026-04-27")

    def test_validate_ready_proposal_requires_core_fields(self) -> None:
        proposal = AgentProposal(
            status="ready_for_review",
            gmail_message_id="m1",
            email_date="2026-04-27T10:00:00Z",
            confidence=0.9,
            explanation="Resolved",
            supplier_id="SUP001",
            material_number="8510031",
            original_price="2150.00",
            requested_new_price="2450.00",
            currency="EUR",
            uom="EA",
            effective_from="2026-05-01",
        )

        self.assertEqual(validate_price_change_proposal(proposal), [])

    def test_validate_missing_date_returns_error(self) -> None:
        proposal = AgentProposal(
            status="ready_for_review",
            gmail_message_id="m1",
            email_date="2026-04-27T10:00:00Z",
            confidence=0.9,
            explanation="Resolved",
            supplier_id="SUP001",
            material_number="8510031",
            original_price="2150.00",
            requested_new_price="2450.00",
            currency="EUR",
        )

        self.assertIn("effective_from is required", validate_price_change_proposal(proposal))

    def test_validate_ready_proposal_requires_uom_for_s4_approval(self) -> None:
        proposal = AgentProposal(
            status="ready_for_review",
            gmail_message_id="m1",
            email_date="2026-04-27T10:00:00Z",
            confidence=0.9,
            explanation="Resolved",
            supplier_id="SUP001",
            material_number="8510031",
            original_price="2150.00",
            requested_new_price="2450.00",
            currency="EUR",
            effective_from="2026-05-01",
        )

        self.assertIn("uom is required", validate_price_change_proposal(proposal))


if __name__ == "__main__":
    unittest.main()
