from __future__ import annotations

import unittest
from collections import defaultdict
from typing import Any

from api.app.price_changes.s4_lookup import (
    S4ConfigError,
    BUSINESS_PARTNER_SERVICE_NAME,
    INFORECORD_SERVICE_NAME,
    PRODUCT_SERVICE_NAME,
    S4HTTPError,
    S4LookupConfig,
    S4LookupRepository,
    load_s4_config,
)
from tests.test_s4_btp_connectivity import complete_btp_env


def odata_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a minimal OData V2 collection response for tests.

    Args:
        rows: Entity rows to return under `d.results`.

    Returns:
        OData-shaped response payload.
    """
    return {"d": {"results": rows}}


def odata_entity(row: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal OData V2 entity response for tests.

    Args:
        row: Entity row to return under `d`.

    Returns:
        OData-shaped response payload.
    """
    return {"d": row}


class FakeS4Client:
    """Queue-backed fake S/4 client for lookup repository tests."""

    def __init__(self) -> None:
        """Create an empty fake client.

        Returns:
            None.
        """
        self.responses: dict[tuple[str, str], list[dict[str, Any] | Exception]] = defaultdict(list)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def add(self, service_name: str, path: str, payload: dict[str, Any] | Exception) -> None:
        """Queue one response for a service/path pair.

        Args:
            service_name: S/4 OData service name.
            path: Entity path requested by the repository.
            payload: Payload or exception to return.

        Returns:
            None.
        """
        self.responses[(service_name, path)].append(payload)

    def get_json(
        self,
        service_name: str,
        path: str = "",
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Return the next queued response for a repository GET call.

        Args:
            service_name: S/4 OData service name.
            path: Entity path.
            params: OData query parameters.
            headers: Optional headers, ignored.

        Returns:
            Payload and empty response headers.
        """
        self.calls.append((service_name, path, params or {}))
        queue = self.responses[(service_name, path)]
        if not queue:
            raise AssertionError(f"Unexpected GET {service_name} {path} params={params}")
        payload = queue.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return payload, {}


class S4LookupRepositoryTests(unittest.TestCase):
    def test_load_s4_config_selects_btp_destination_mode_when_only_btp_is_complete(self) -> None:
        """Verify S/4 lookup config can use destination mode without direct settings."""
        from unittest.mock import patch

        with (
            patch.dict("os.environ", complete_btp_env(), clear=True),
            patch("api.app.price_changes.s4_lookup.load_dotenv", return_value=False),
        ):
            config = load_s4_config()

        self.assertEqual(config.client, "550")
        self.assertIsNone(config.username)
        self.assertIsNone(config.password)
        self.assertIsNotNone(config.runtime_context_provider)

    def test_load_s4_config_prefers_direct_mode_locally_when_both_modes_are_configured(self) -> None:
        """Verify local auto mode avoids the CF-only Connectivity proxy."""
        from unittest.mock import patch

        env = {
            **complete_btp_env(),
            "S4_BASE_URL": "https://10.47.32.49:44301",
            "S4_USERNAME": "s4-user",
            "S4_PASSWORD": "s4-password",
        }

        with (
            patch.dict("os.environ", env, clear=True),
            patch("api.app.price_changes.s4_lookup.load_dotenv", return_value=False),
        ):
            config = load_s4_config()

        self.assertEqual(config.base_url, "https://10.47.32.49:44301")
        self.assertEqual(config.username, "s4-user")
        self.assertEqual(config.password, "s4-password")
        self.assertIsNone(config.runtime_context_provider)

    def test_load_s4_config_uses_btp_destination_mode_in_cloud_foundry_auto_mode(self) -> None:
        """Verify deployed auto mode uses BTP Destination and Connectivity."""
        from unittest.mock import patch

        env = {
            **complete_btp_env(),
            "S4_BASE_URL": "https://10.47.32.49:44301",
            "S4_USERNAME": "s4-user",
            "S4_PASSWORD": "s4-password",
            "VCAP_APPLICATION": "{}",
        }

        with (
            patch.dict("os.environ", env, clear=True),
            patch("api.app.price_changes.s4_lookup.load_dotenv", return_value=False),
        ):
            config = load_s4_config()

        self.assertEqual(config.client, "550")
        self.assertIsNone(config.username)
        self.assertIsNone(config.password)
        self.assertIsNotNone(config.runtime_context_provider)

    def test_load_s4_config_honors_explicit_btp_mode_locally(self) -> None:
        """Verify S4_CONNECTIVITY_MODE=btp can force destination mode locally."""
        from unittest.mock import patch

        env = {
            **complete_btp_env(),
            "S4_BASE_URL": "https://10.47.32.49:44301",
            "S4_USERNAME": "s4-user",
            "S4_PASSWORD": "s4-password",
            "S4_CONNECTIVITY_MODE": "btp",
        }

        with (
            patch.dict("os.environ", env, clear=True),
            patch("api.app.price_changes.s4_lookup.load_dotenv", return_value=False),
        ):
            config = load_s4_config()

        self.assertIsNotNone(config.runtime_context_provider)

    def test_load_s4_config_refuses_direct_credentials_in_production(self) -> None:
        """Verify deployed apps never use S/4 user/password from env vars."""
        from unittest.mock import patch

        direct_env = {
            "S4_BASE_URL": "https://10.47.32.49:44301",
            "S4_USERNAME": "s4-user",
            "S4_PASSWORD": "s4-password",
            "APP_ENV": "production",
        }
        for mode in ("direct", "auto"):
            with self.subTest(mode=mode), (
                patch.dict("os.environ", {**direct_env, "S4_CONNECTIVITY_MODE": mode}, clear=True)
            ), patch("api.app.price_changes.s4_lookup.load_dotenv", return_value=False):
                with self.assertRaises(S4ConfigError):
                    load_s4_config()

        with (
            patch.dict("os.environ", {**direct_env, **complete_btp_env()}, clear=True),
            patch("api.app.price_changes.s4_lookup.load_dotenv", return_value=False),
        ):
            config = load_s4_config()
        self.assertIsNone(config.password)
        self.assertIsNotNone(config.runtime_context_provider)

    def test_find_supplier_by_email_resolves_business_partner_and_purchase_org(self) -> None:
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_AddressEmailAddress",
            odata_results(
                [
                    {
                        "AddressID": "26217",
                        "Person": "",
                        "OrdinalNumber": "1",
                        "EmailAddress": "dupont.lucas@tech-solutions.fr",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartnerAddress",
            odata_results([{"BusinessPartner": "1000100", "AddressID": "26217"}]),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner('1000100')",
            odata_entity(
                {
                    "BusinessPartner": "1000100",
                    "Supplier": "1009001",
                    "OrganizationBPName1": "Tech Solutions",
                }
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "1009001",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP001",
                        "PurchaseOrderCurrency": "EUR",
                        "SupplierRespSalesPersonName": "Lucas Dupont",
                    }
                ]
            ),
        )

        result = S4LookupRepository(client).find_supplier_by_email("tech-solutions.fr")

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["supplier"]["supplier_id"], "SUP001")
        self.assertEqual(result["supplier"]["supplier"], "1009001")
        self.assertEqual(result["supplier"]["business_partner"], "1000100")
        self.assertEqual(result["supplier"]["company"], "Tech Solutions")
        self.assertEqual(result["supplier"]["email"], "dupont.lucas@tech-solutions.fr")
        self.assertEqual(result["supplier"]["purchase_order_currency"], "EUR")
        self.assertIn("substringof('tech-solutions.fr',EmailAddress)", client.calls[0][2]["$filter"])

    def test_find_supplier_by_id_searches_supplier_identifiers_containing_source_id(self) -> None:
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "1009001",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP001",
                        "PurchaseOrderCurrency": "EUR",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results(
                [
                    {
                        "BusinessPartner": "1000100",
                        "Supplier": "1009001",
                        "OrganizationBPName1": "Tech Solutions",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results([]),
        )

        result = S4LookupRepository(client).find_supplier_by_id("SUP001")

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["supplier"]["supplier_id"], "SUP001")
        self.assertEqual(result["supplier"]["supplier"], "1009001")
        filters = [
            params["$filter"]
            for service_name, path, params in client.calls
            if service_name == BUSINESS_PARTNER_SERVICE_NAME and path in {"/A_SupplierPurchasingOrg", "/A_BusinessPartner"}
        ]
        self.assertTrue(any("substringof('SUP001',SupplierAccountNumber)" in value for value in filters))
        self.assertTrue(any("substringof('SUP001',Supplier)" in value for value in filters))

    def test_find_supplier_by_id_caps_merged_contains_candidates_to_configured_top(self) -> None:
        """Verify merged supplier-id contains searches do not return more than top."""
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "1009001",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP001",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results(
                [
                    {
                        "BusinessPartner": "1000100",
                        "Supplier": "1009001",
                        "OrganizationBPName1": "Tech Solutions",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results(
                [
                    {
                        "BusinessPartner": "1000101",
                        "Supplier": "10090010",
                        "OrganizationBPName1": "Tech Solutions Extended",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "10090010",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP0010",
                    }
                ]
            ),
        )

        result = S4LookupRepository(client, S4LookupConfig(top=1)).find_supplier_by_id("SUP001")

        self.assertEqual(result["status"], "found")
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["supplier"]["supplier"], "1009001")

    def test_find_supplier_by_email_caps_fanout_candidates_to_configured_top(self) -> None:
        """Verify supplier email fanout is capped after supplier dedupe."""
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_AddressEmailAddress",
            odata_results(
                [
                    {"AddressID": "26217", "EmailAddress": "a@tech-solutions.fr"},
                    {"AddressID": "26218", "EmailAddress": "b@tech-solutions.fr"},
                ]
            ),
        )
        for business_partner, address_id, supplier in [
            ("1000100", "26217", "1009001"),
            ("1000101", "26218", "1009002"),
        ]:
            client.add(
                BUSINESS_PARTNER_SERVICE_NAME,
                "/A_BusinessPartnerAddress",
                odata_results([{"BusinessPartner": business_partner, "AddressID": address_id}]),
            )
            client.add(
                BUSINESS_PARTNER_SERVICE_NAME,
                f"/A_BusinessPartner('{business_partner}')",
                odata_entity(
                    {
                        "BusinessPartner": business_partner,
                        "Supplier": supplier,
                        "OrganizationBPName1": "Tech Solutions",
                    }
                ),
            )
            client.add(
                BUSINESS_PARTNER_SERVICE_NAME,
                "/A_SupplierPurchasingOrg",
                odata_results(
                    [
                        {
                            "Supplier": supplier,
                            "PurchasingOrganization": "1010",
                            "SupplierAccountNumber": f"SUP{supplier[-3:]}",
                        }
                    ]
                ),
            )

        result = S4LookupRepository(client, S4LookupConfig(top=1)).find_supplier_by_email("tech-solutions.fr")

        self.assertEqual(result["status"], "found")
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["supplier"]["supplier"], "1009001")

    def test_find_supplier_by_name_returns_supplier_candidates(self) -> None:
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results(
                [
                    {
                        "BusinessPartner": "1000100",
                        "Supplier": "1009001",
                        "OrganizationBPName1": "Tech Solutions",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "1009001",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP001",
                        "PurchaseOrderCurrency": "EUR",
                    }
                ]
            ),
        )

        result = S4LookupRepository(client).find_supplier_by_name("Tech")

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["candidates"][0]["supplier_id"], "SUP001")

    def test_find_material_by_number_searches_materials_containing_source_number(self) -> None:
        client = FakeS4Client()
        client.add(
            PRODUCT_SERVICE_NAME,
            "/A_Product",
            odata_results(
                [
                    {
                        "Product": "A8622040",
                        "BaseUnit": "EA",
                        "to_Description": {
                            "results": [
                                {
                                    "Language": "EN",
                                    "ProductDescription": "Vortex Aerodynamic Helmet",
                                }
                            ]
                        },
                    }
                ]
            ),
        )

        result = S4LookupRepository(client).find_material_by_number("86220")

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["candidates"][0]["material_code"], "A8622040")
        self.assertEqual(result["candidates"][0]["material_description"], "Vortex Aerodynamic Helmet")
        self.assertEqual(result["candidates"][0]["uom"], "EA")
        self.assertEqual(client.calls[0][1], "/A_Product")
        self.assertEqual(client.calls[0][2]["$expand"], "to_Description")
        self.assertIn("substringof('86220',Product)", client.calls[0][2]["$filter"])

    def test_search_materials_by_description_can_scope_candidates_to_supplier(self) -> None:
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "1009001",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP001",
                        "PurchaseOrderCurrency": "EUR",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results(
                [
                    {
                        "BusinessPartner": "1000100",
                        "Supplier": "1009001",
                        "OrganizationBPName1": "Tech Solutions",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results([]),
        )
        client.add(
            PRODUCT_SERVICE_NAME,
            "/A_ProductDescription",
            odata_results(
                [
                    {"Product": "A8510032", "Language": "EN", "ProductDescription": "Vortex Helmet"},
                    {"Product": "A8300331", "Language": "EN", "ProductDescription": "Ice Helmet"},
                ]
            ),
        )
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results([{"Material": "A8510032", "Supplier": "1009001"}]),
        )
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results([]),
        )

        result = S4LookupRepository(client).search_materials_by_description("helmet", supplier_id="SUP001")

        self.assertEqual(result["status"], "found")
        self.assertEqual([row["material_code"] for row in result["candidates"]], ["A8510032"])

    def test_get_current_supplier_material_price_returns_ppr0_price_in_hana_compatible_shape(self) -> None:
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "1009001",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP001",
                        "PurchaseOrderCurrency": "EUR",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results(
                [
                    {
                        "BusinessPartner": "1000100",
                        "Supplier": "1009001",
                        "OrganizationBPName1": "Tech Solutions",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results([]),
        )
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results(
                [
                    {
                        "PurchasingInfoRecord": "5300000633",
                        "NetPriceAmount": "180.00",
                        "Currency": "EUR",
                        "PurgDocOrderQuantityUnit": "EA",
                    }
                ]
            ),
        )
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurInfoRecdPrcgCndnValidity",
            odata_results(
                [
                    {
                        "ConditionRecord": "0000013935",
                        "ConditionType": "PPR0",
                    }
                ]
            ),
        )
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurInfoRecdPrcgCndn('0000013935')",
            odata_entity(
                {
                    "ConditionRecord": "0000013935",
                    "ConditionRateValue": "180.00",
                    "ConditionRateValueUnit": "EUR",
                    "ConditionQuantity": "1",
                    "ConditionQuantityUnit": "EA",
                }
            ),
        )

        result = S4LookupRepository(client).get_current_supplier_material_price("SUP001", "A8510032")

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["price"]["current_price"], "180.00")
        self.assertEqual(result["price"]["currency"], "EUR")
        self.assertEqual(result["price"]["uom"], "EA")
        self.assertEqual(result["source"], "ppr0")

    def test_get_current_supplier_material_price_prefers_exact_supplier_account_number(self) -> None:
        """Verify exact price lookup does not use ambiguous contains supplier search."""
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "1009001",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP001",
                        "PurchaseOrderCurrency": "EUR",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results(
                [
                    {
                        "BusinessPartner": "1000100",
                        "Supplier": "1009001",
                        "OrganizationBPName1": "Tech Solutions",
                    }
                ]
            ),
        )
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results(
                [
                    {
                        "PurchasingInfoRecord": "5300000633",
                        "NetPriceAmount": "180.00",
                        "Currency": "EUR",
                        "PurgDocOrderQuantityUnit": "EA",
                    }
                ]
            ),
        )
        client.add(INFORECORD_SERVICE_NAME, "/A_PurInfoRecdPrcgCndnValidity", odata_results([]))

        result = S4LookupRepository(client).get_current_supplier_material_price("SUP001", "A8510032")

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["price"]["supplier"], "1009001")
        supplier_filters = [
            params["$filter"]
            for service_name, path, params in client.calls
            if service_name == BUSINESS_PARTNER_SERVICE_NAME and path == "/A_SupplierPurchasingOrg"
        ]
        self.assertTrue(any("SupplierAccountNumber eq 'SUP001'" in value for value in supplier_filters))
        self.assertFalse(any("substringof('SUP001',SupplierAccountNumber)" in value for value in supplier_filters))

    def test_get_current_supplier_material_price_prefers_exact_s4_supplier_number(self) -> None:
        """Verify exact price lookup does not use supplier-number contains search."""
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results(
                [
                    {
                        "BusinessPartner": "1000100",
                        "Supplier": "1009001",
                        "OrganizationBPName1": "Tech Solutions",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "1009001",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP001",
                        "PurchaseOrderCurrency": "EUR",
                    }
                ]
            ),
        )
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results(
                [
                    {
                        "PurchasingInfoRecord": "5300000633",
                        "NetPriceAmount": "180.00",
                        "Currency": "EUR",
                        "PurgDocOrderQuantityUnit": "EA",
                    }
                ]
            ),
        )
        client.add(INFORECORD_SERVICE_NAME, "/A_PurInfoRecdPrcgCndnValidity", odata_results([]))

        result = S4LookupRepository(client).get_current_supplier_material_price("1009001", "A8510032")

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["price"]["supplier"], "1009001")
        supplier_filters = [
            params["$filter"]
            for service_name, path, params in client.calls
            if service_name == BUSINESS_PARTNER_SERVICE_NAME and path == "/A_BusinessPartner"
        ]
        self.assertTrue(any("Supplier eq '1009001'" in value for value in supplier_filters))
        self.assertFalse(any("substringof('1009001',Supplier)" in value for value in supplier_filters))

    def test_get_current_supplier_material_price_returns_price_missing_for_zero_net_without_ppr0(self) -> None:
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_SupplierPurchasingOrg",
            odata_results(
                [
                    {
                        "Supplier": "1009001",
                        "PurchasingOrganization": "1010",
                        "SupplierAccountNumber": "SUP001",
                        "PurchaseOrderCurrency": "EUR",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results(
                [
                    {
                        "BusinessPartner": "1000100",
                        "Supplier": "1009001",
                        "OrganizationBPName1": "Tech Solutions",
                    }
                ]
            ),
        )
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_BusinessPartner",
            odata_results([]),
        )
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results(
                [
                    {
                        "PurchasingInfoRecord": "5300000630",
                        "NetPriceAmount": "0.00",
                        "Currency": "EUR",
                        "PurgDocOrderQuantityUnit": "EA",
                    }
                ]
            ),
        )
        client.add(INFORECORD_SERVICE_NAME, "/A_PurInfoRecdPrcgCndnValidity", odata_results([]))

        result = S4LookupRepository(client).get_current_supplier_material_price("SUP001", "A8510031")

        self.assertEqual(result["status"], "price_missing")
        self.assertIsNone(result["price"])

    def test_find_supplier_material_price_candidates_returns_possible_context_rows(self) -> None:
        """Verify candidate price lookup returns normalized ambiguous context rows."""
        client = FakeS4Client()
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results(
                [
                    {
                        "PurchasingInfoRecord": "5300000633",
                        "PurchasingInfoRecordCategory": "0",
                        "PurchasingOrganization": "1010",
                        "Plant": "",
                        "Supplier": "1009001",
                        "Material": "A8510032",
                        "NetPriceAmount": "180.00",
                        "Currency": "EUR",
                        "MaterialPriceUnitQty": "1",
                        "PurgDocOrderQuantityUnit": "EA",
                    },
                    {
                        "PurchasingInfoRecord": "5300000634",
                        "PurchasingInfoRecordCategory": "0",
                        "PurchasingOrganization": "1010",
                        "Plant": "",
                        "Supplier": "1009002",
                        "Material": "A8510033",
                        "NetPriceAmount": "190.00",
                        "Currency": "EUR",
                        "MaterialPriceUnitQty": "1",
                        "PurgDocOrderQuantityUnit": "EA",
                    },
                ]
            ),
        )

        result = S4LookupRepository(client).find_supplier_material_price_candidates(
            supplier_candidates=[
                {"supplier": "1009001", "supplier_id": "SUP001", "company": "Tech Solutions"},
                {"supplier": "1009002", "supplier_id": "SUP002", "company": "Cycle Parts"},
            ],
            material_candidates=[
                {"material_code": "A8510032", "material_description": "Helmet"},
                {"material_code": "A8510033", "material_description": "Gloves"},
            ],
        )

        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(result["candidates"][0]["supplier"], "1009001")
        self.assertEqual(result["candidates"][0]["material_code"], "A8510032")
        self.assertEqual(result["candidates"][0]["purchasing_info_record"], "5300000633")
        self.assertEqual(result["candidates"][0]["current_price"], "180.00")
        self.assertEqual(result["candidates"][0]["currency"], "EUR")
        self.assertEqual(result["candidates"][0]["quantity"], "1")
        self.assertEqual(result["candidates"][0]["uom"], "EA")
        self.assertEqual(result["candidates"][0]["source"], "net_price_amount")

    def test_find_supplier_material_price_candidates_evaluates_supplier_material_cartesian_product(self) -> None:
        """Verify price candidate lookup evaluates every supplier/material pair."""
        client = FakeS4Client()
        client.add(
            INFORECORD_SERVICE_NAME,
            "/A_PurgInfoRecdOrgPlantData",
            odata_results(
                [
                    {"PurchasingInfoRecord": "1", "Supplier": "S1", "Material": "M1"},
                    {"PurchasingInfoRecord": "2", "Supplier": "S1", "Material": "M2"},
                    {"PurchasingInfoRecord": "3", "Supplier": "S2", "Material": "M1"},
                    {"PurchasingInfoRecord": "4", "Supplier": "S2", "Material": "M2"},
                ]
            ),
        )

        result = S4LookupRepository(client).find_supplier_material_price_candidates(
            supplier_candidates=[{"supplier": "S1"}, {"supplier": "S2"}],
            material_candidates=[{"material_code": "M1"}, {"material_code": "M2"}],
        )

        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(
            [(row["supplier"], row["material_code"]) for row in result["candidates"]],
            [("S1", "M1"), ("S1", "M2"), ("S2", "M1"), ("S2", "M2")],
        )
        generated_filter = client.calls[0][2]["$filter"]
        for value in ["S1", "S2", "M1", "M2"]:
            self.assertIn(value, generated_filter)

    def test_find_supplier_material_price_candidates_chunks_pair_filters_and_caps_returned_rows(self) -> None:
        """Verify pair filter chunking preserves the full bounded Cartesian product."""
        client = FakeS4Client()
        for chunk_start in [0, 3, 6]:
            client.add(
                INFORECORD_SERVICE_NAME,
                "/A_PurgInfoRecdOrgPlantData",
                odata_results(
                    [
                        {
                            "PurchasingInfoRecord": str(index),
                            "Supplier": f"S{index // 3}",
                            "Material": f"M{index % 3}",
                        }
                        for index in range(chunk_start, chunk_start + 3)
                    ]
                ),
            )
        repository = S4LookupRepository(client, S4LookupConfig(top=3))

        result = repository.find_supplier_material_price_candidates(
            supplier_candidates=[{"supplier": f"S{index}"} for index in range(3)],
            material_candidates=[{"material_code": f"M{index}"} for index in range(3)],
        )

        generated_filters = [
            params["$filter"]
            for service_name, path, params in client.calls
            if service_name == INFORECORD_SERVICE_NAME and path == "/A_PurgInfoRecdOrgPlantData"
        ]
        self.assertEqual(len(generated_filters), 3)
        self.assertTrue(all(generated_filter.count("Supplier eq ") <= 3 for generated_filter in generated_filters))
        combined_filters = "\n".join(generated_filters)
        for supplier_index in range(3):
            for material_index in range(3):
                self.assertIn(
                    f"Supplier eq 'S{supplier_index}' and Material eq 'M{material_index}'",
                    combined_filters,
                )
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(len(result["candidates"]), 3)

    def test_lookup_api_failures_return_failed_api_status(self) -> None:
        client = FakeS4Client()
        client.add(
            BUSINESS_PARTNER_SERVICE_NAME,
            "/A_AddressEmailAddress",
            S4HTTPError("GET", "https://example.invalid", 403, "Forbidden", "No service found"),
        )

        result = S4LookupRepository(client).find_supplier_by_email("dupont.lucas@tech-solutions.fr")

        self.assertEqual(result["status"], "failed_api")
        self.assertEqual(result["http_status"], 403)


if __name__ == "__main__":
    unittest.main()
