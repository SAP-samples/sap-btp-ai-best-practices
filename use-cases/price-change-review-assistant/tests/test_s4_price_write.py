from __future__ import annotations

import unittest
from collections import defaultdict
from typing import Any

from api.app.price_changes.s4_lookup import S4HTTPError
from api.app.price_changes.s4_price_write import (
    INFORECORD_SERVICE_NAME,
    PURCHASING_CONDITION_RECORD_SERVICE_NAME,
    PriceChangeRequest,
    PriceConditionConfig,
    SupplierPriceContext,
    build_condition_create_payload,
    set_supplier_material_price,
)


def odata_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a minimal OData V2 collection response.

    Args:
        rows: OData entity rows.

    Returns:
        Payload shaped like an S/4 JSON collection.
    """
    return {"d": {"results": rows}}


def odata_entity(row: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal OData V2 entity response.

    Args:
        row: OData entity fields.

    Returns:
        Payload shaped like an S/4 JSON entity.
    """
    return {"d": row}


def make_request(**overrides: str) -> PriceChangeRequest:
    """Create a default reviewed price-change request for tests.

    Args:
        overrides: Field overrides.

    Returns:
        PriceChangeRequest with valid defaults.
    """
    values = {
        "supplier_id": "SUP001",
        "material_code": "A8510032",
        "new_price": "181.23",
        "currency": "EUR",
        "uom": "EA",
        "effective_from": "2026-06-01",
        "effective_to": "9999-12-31",
    }
    values.update(overrides)
    return PriceChangeRequest(**values)


def make_context(**overrides: str) -> SupplierPriceContext:
    """Create a default supplier pricing context for tests.

    Args:
        overrides: Field overrides.

    Returns:
        SupplierPriceContext with valid defaults.
    """
    values = {
        "supplier_id": "SUP001",
        "supplier": "1009001",
        "purchasing_organization": "1010",
        "plant": "",
        "info_record_category": "0",
    }
    values.update(overrides)
    return SupplierPriceContext(**values)


class FakeS4WriteClient:
    """Queue-backed fake S/4 client for price-write tests."""

    def __init__(self) -> None:
        """Create an empty fake client.

        Returns:
            None.
        """
        self.get_responses: dict[tuple[str, str], list[dict[str, Any] | Exception]] = defaultdict(list)
        self.post_responses: list[tuple[dict[str, Any], int, dict[str, str]] | Exception] = []
        self.batch_responses: list[tuple[str, int, dict[str, str]] | Exception] = []
        self.get_calls: list[tuple[str, str, dict[str, Any]]] = []
        self.post_calls: list[tuple[str, str, dict[str, Any]]] = []
        self.batch_calls: list[tuple[str, str, str]] = []

    def add_get(self, service_name: str, path: str, payload: dict[str, Any] | Exception) -> None:
        """Queue one GET response.

        Args:
            service_name: S/4 service name.
            path: Entity path.
            payload: Payload or exception.

        Returns:
            None.
        """
        self.get_responses[(service_name, path)].append(payload)

    def get_json(
        self,
        service_name: str,
        path: str = "",
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Return the next queued GET response.

        Args:
            service_name: S/4 service name.
            path: Entity path.
            params: Query parameters.
            headers: Optional headers, ignored.

        Returns:
            Payload and headers.
        """
        self.get_calls.append((service_name, path, params or {}))
        queue = self.get_responses[(service_name, path)]
        if not queue:
            raise AssertionError(f"Unexpected GET {service_name} {path}")
        payload = queue.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return payload, {}

    def post_json(
        self,
        service_name: str,
        path: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], int, dict[str, str]]:
        """Return the next queued POST response.

        Args:
            service_name: S/4 service name.
            path: Entity path.
            payload: Request payload.
            headers: Optional headers.

        Returns:
            Payload, status code, and headers.
        """
        self.post_calls.append((service_name, path, payload))
        if not self.post_responses:
            raise AssertionError("Unexpected POST")
        response = self.post_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def post_batch(self, service_name: str, body: str, content_type: str) -> tuple[str, int, dict[str, str]]:
        """Return the next queued batch response.

        Args:
            service_name: S/4 service name.
            body: Multipart request body.
            content_type: Multipart content type.

        Returns:
            Response body, status code, and headers.
        """
        self.batch_calls.append((service_name, body, content_type))
        if not self.batch_responses:
            raise AssertionError("Unexpected batch POST")
        response = self.batch_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class S4PriceWriteTests(unittest.TestCase):
    def test_build_condition_create_payload_uses_ppr0_general_table_and_validity_window(self) -> None:
        payload = build_condition_create_payload(make_request(), make_context(), PriceConditionConfig())

        self.assertEqual(payload["ConditionTable"], "018")
        self.assertEqual(payload["ConditionType"], "PPR0")
        self.assertEqual(payload["ConditionRateValue"], "181.23")
        self.assertEqual(payload["ConditionRateValueUnit"], "EUR")
        self.assertEqual(payload["ConditionQuantityUnit"], "EA")
        validity = payload["to_PurgPrcgCndnRecdValidity"][0]
        self.assertEqual(validity["Supplier"], "1009001")
        self.assertEqual(validity["Material"], "A8510032")
        self.assertEqual(validity["ConditionValidityStartDate"], "2026-06-01T00:00:00")
        self.assertEqual(validity["ConditionValidityEndDate"], "9999-12-31T00:00:00")

    def test_set_price_maps_missing_condition_record_service_to_sap_com_0294_message(self) -> None:
        client = FakeS4WriteClient()
        client.add_get(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results([{"PurchasingInfoRecord": "5300000633"}]),
        )
        client.add_get(INFORECORD_SERVICE_NAME, "/A_PurInfoRecdPrcgCndnValidity", odata_results([]))
        client.post_responses.append(
            S4HTTPError(
                "POST",
                "https://s4.example/sap/opu/odata/sap/API_PURGPRCGCONDITIONRECORD_SRV/A_PurgPrcgConditionRecord",
                403,
                "Forbidden",
                "No service found",
            )
        )

        result = set_supplier_material_price(client, make_request(), make_context(), PriceConditionConfig(), post=True)

        self.assertEqual(result["status"], "service_unavailable")
        self.assertEqual(result["service"], PURCHASING_CONDITION_RECORD_SERVICE_NAME)
        self.assertIn("SAP_COM_0294", result["message"])

    def test_set_price_delimits_open_ended_overlap_and_verifies_readback(self) -> None:
        client = FakeS4WriteClient()
        overlap = {
            "ConditionRecord": "0000013935",
            "ConditionType": "PPR0",
            "ConditionValidityStartDate": "2026-01-01T00:00:00",
            "ConditionValidityEndDate": "9999-12-31T00:00:00",
        }
        new_validity = {
            "ConditionRecord": "0000014000",
            "ConditionType": "PPR0",
            "Supplier": "1009001",
            "Material": "A8510032",
            "PurchasingOrganization": "1010",
            "PurchasingInfoRecordCategory": "0",
            "ConditionValidityStartDate": "2026-06-01T00:00:00",
            "ConditionValidityEndDate": "9999-12-31T00:00:00",
        }
        client.add_get(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results([{"PurchasingInfoRecord": "5300000633"}]),
        )
        client.add_get(INFORECORD_SERVICE_NAME, "/A_PurInfoRecdPrcgCndnValidity", odata_results([overlap]))
        client.batch_responses.append(("", 202, {}))
        client.add_get(INFORECORD_SERVICE_NAME, "/A_PurInfoRecdPrcgCndnValidity", odata_results([new_validity]))
        client.add_get(
            INFORECORD_SERVICE_NAME,
            "/A_PurInfoRecdPrcgCndn('0000014000')",
            odata_entity(
                {
                    "ConditionRecord": "0000014000",
                    "ConditionRateValue": "181.23",
                    "ConditionRateValueUnit": "EUR",
                }
            ),
        )

        result = set_supplier_material_price(client, make_request(), make_context(), PriceConditionConfig(), post=True)

        self.assertEqual(result["status"], "delimited_and_created")
        self.assertEqual(result["delimit_to"], "2026-05-31")
        self.assertEqual(client.batch_calls[0][0], PURCHASING_CONDITION_RECORD_SERVICE_NAME)
        self.assertIn("PATCH A_PurgPrcgCndnRecdValidity", client.batch_calls[0][1])
        self.assertIn("POST A_PurgPrcgConditionRecord", client.batch_calls[0][1])

    def test_set_price_reports_readback_mismatch_after_create(self) -> None:
        client = FakeS4WriteClient()
        client.add_get(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results([{"PurchasingInfoRecord": "5300000633"}]),
        )
        client.add_get(INFORECORD_SERVICE_NAME, "/A_PurInfoRecdPrcgCndnValidity", odata_results([]))
        client.post_responses.append((odata_entity({"ConditionRecord": "0000014000"}), 201, {}))
        client.add_get(
            INFORECORD_SERVICE_NAME,
            "/A_PurInfoRecdPrcgCndn('0000014000')",
            odata_entity(
                {
                    "ConditionRecord": "0000014000",
                    "ConditionRateValue": "180.00",
                    "ConditionRateValueUnit": "EUR",
                }
            ),
        )
        client.add_get(
            INFORECORD_SERVICE_NAME,
            "/A_PurInfoRecdPrcgCndnValidity",
            odata_results(
                [
                    {
                        "ConditionRecord": "0000014000",
                        "ConditionType": "PPR0",
                        "Supplier": "1009001",
                        "Material": "A8510032",
                        "PurchasingOrganization": "1010",
                        "PurchasingInfoRecordCategory": "0",
                        "ConditionValidityStartDate": "2026-06-01T00:00:00",
                        "ConditionValidityEndDate": "9999-12-31T00:00:00",
                    }
                ]
            ),
        )

        result = set_supplier_material_price(client, make_request(), make_context(), PriceConditionConfig(), post=True)

        self.assertEqual(result["status"], "readback_mismatch")
        self.assertIn("ConditionRateValue", result["mismatches"])


if __name__ == "__main__":
    unittest.main()
