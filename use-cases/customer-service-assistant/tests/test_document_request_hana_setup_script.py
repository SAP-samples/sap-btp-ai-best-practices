from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from api.scripts.setup_hana_document_request_data import (
    clear_seed_data,
    document_id_for_path,
    get_scenario_from_path,
    infer_document_type,
    is_safe_source_file,
    iter_scenario_files,
    normalize_line_identifier,
    parse_args,
    parse_scenario_email,
    SCENARIO_MAPPING,
)


class DocumentRequestHanaSetupScriptTests(unittest.TestCase):
    """Validate deterministic document metadata inference for scenario files."""

    def test_infer_document_type_from_file_names(self) -> None:
        """File names map to the normalized document type vocabulary."""
        cases = {
            "Billing Document - 9087400156.pdf": "billing_document",
            "DeliveryNote90000785.pdf": "delivery_note",
            "PackingList_ODO0090000785_HU00987500364128609231.pdf": "packing_list",
            "Invoice_8800147_RI_77001234_2026_04_03_12_07_44.PDF": "billing_document",
            "BROKER FILE GBP.xlsx": "broker_file",
            "preview - 2026-01-15T101500.000.pdf": "transportation_order",
            "Pallet Certificate export.pdf": "certificate",
            "Outbound_Delivery_Status_90000785.pdf": "outbound_delivery_status",
        }
        for file_name, expected in cases.items():
            with self.subTest(file_name=file_name):
                self.assertEqual(infer_document_type(Path(file_name)), expected)

    def test_document_id_is_stable_and_readable(self) -> None:
        """Document ids are deterministic so reseeding upserts the same row."""
        path = Path("scenario1/DeliveryNote90000785.pdf")

        result = document_id_for_path(path)

        self.assertEqual(result, "doc-scenario1-deliverynote90000785-pdf")

    def test_get_scenario_from_path(self) -> None:
        """Scenario detection finds the scenario folder in a path."""
        self.assertEqual(get_scenario_from_path(Path("data/scenarios/scenario1/foo.pdf")), "scenario1")
        self.assertEqual(get_scenario_from_path(Path("scenario2/bar.pdf")), "scenario2")
        self.assertIsNone(get_scenario_from_path(Path("other/bar.pdf")))

    def test_scenario_mapping_has_expected_sales_orders(self) -> None:
        """Scenario mapping connects scenarios to correct sales order IDs."""
        self.assertEqual(SCENARIO_MAPPING["scenario1"]["sales_order_id"], "6090004185")
        self.assertEqual(SCENARIO_MAPPING["scenario2"]["sales_order_id"], "6090004185")
        self.assertEqual(SCENARIO_MAPPING["scenario3"]["sales_order_id"], "6090005272")

    def test_parse_args_defaults_to_anonymized_source_and_seed_clear(self) -> None:
        """Default setup reloads anonymized seed data instead of appending scenarios."""
        with patch("sys.argv", ["setup_hana_document_request_data.py"]):
            args = parse_args()

        self.assertEqual(args.source_dir, Path("../data/anonymized"))
        self.assertFalse(args.keep_existing_seed_data)

    def test_iter_scenario_files_finds_pdfs(self) -> None:
        """Only PDF files under known scenario directories are selected."""
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp_dir:
            source_dir = Path(tmp_dir)
            scenario1_dir = source_dir / "scenario1"
            scenario1_dir.mkdir()
            pdf = scenario1_dir / "DeliveryNote90000785.pdf"
            pdf.write_bytes(b"fake-pdf")
            eml = scenario1_dir / "test.eml"
            eml.write_bytes(b"email")
            other_dir = source_dir / "other"
            other_dir.mkdir()
            other_pdf = other_dir / "random.pdf"
            other_pdf.write_bytes(b"nope")

            paths = iter_scenario_files(source_dir)

        self.assertEqual(paths, [pdf])

    def test_parse_scenario_email_extracts_status_and_item_tables(self) -> None:
        """Scenario 1/2 emails expose status lines and item detail rows."""
        parsed = parse_scenario_email(
            Path("data/anonymized/scenario2/Re_ AI4U - Scenario 2 - Direct Business sales order fully picked, packed and shipped - specific line request.eml")
        )

        self.assertEqual(parsed.scenario_id, "scenario2")
        self.assertEqual(parsed.source_email.subject, "Re: AI4U - Scenario 2 - Direct Business sales order fully picked, packed and shipped - specific line request")
        self.assertEqual(len(parsed.status_lines), 2)
        self.assertEqual(len(parsed.item_details), 2)
        self.assertEqual(parsed.status_lines[1]["line_number"], "0020")
        self.assertEqual(parsed.status_lines[1]["product_id"], "A100248-DE")
        self.assertEqual(parsed.item_details[1]["invoice_id"], "9087400156")
        self.assertEqual(parsed.item_details[1]["country_of_origin"], "DE")

    def test_parse_scenario_three_email_extracts_all_status_rows(self) -> None:
        """Scenario 3 contains the full HANA status context for anonymized SO 6090005272."""
        parsed = parse_scenario_email(
            Path("data/anonymized/scenario3/AI4U - Scenario 3 - Direct Business sales order multiple OBD and GI not started.eml")
        )

        matching_product = [row for row in parsed.status_lines if row["product_id"] == "P510258"]

        self.assertEqual(len(parsed.status_lines), 41)
        self.assertEqual(parsed.status_lines[0]["client_country"], "PL")
        self.assertEqual(parsed.status_lines[0]["sales_order_id"], "6090005272")
        self.assertEqual(matching_product[0]["line_number"], "0030")
        self.assertEqual(matching_product[0]["batch_number"], "L674161")

    def test_clear_seed_data_removes_only_seeded_order_and_document_tables(self) -> None:
        """Seed clearing removes old scenario/anonymized rows while preserving draft history tables."""
        class FakeConnection:
            """Capture SQL statements executed by clear_seed_data."""

            def __init__(self) -> None:
                """Initialize an empty executed SQL list."""
                self.statements: list[str] = []

            def execute(self, statement: object) -> None:
                """Record a SQLAlchemy text statement as plain SQL."""
                self.statements.append(str(statement))

        connection = FakeConnection()

        clear_seed_data(connection)  # type: ignore[arg-type]

        joined = "\n".join(connection.statements)
        self.assertIn("DELETE FROM shipment_documents", joined)
        self.assertIn("DELETE FROM sales_order_status_lines", joined)
        self.assertIn("DELETE FROM sales_order_item_details", joined)
        self.assertIn("DELETE FROM scenario_source_emails", joined)
        self.assertIn("DELETE FROM order_status", joined)
        self.assertNotIn("document_email_drafts", joined)
        self.assertNotIn("document_request_emails", joined)

    def test_normalize_line_identifier_matches_email_line_to_hana_line(self) -> None:
        """Customer-facing line 20 should match HANA line 0020."""
        self.assertEqual(normalize_line_identifier("20"), "0020")
        self.assertEqual(normalize_line_identifier("0020"), "0020")


class SourceFileSafetyTests(unittest.TestCase):
    """F22-04887 / F22-04875: symlinks, files outside the folder and huge files are skipped."""

    def test_symlinks_outside_files_and_large_files_are_refused(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            (root / "scenario1").mkdir(parents=True)
            outside = Path(directory) / "secret.pdf"
            outside.write_bytes(b"%PDF outside")
            good = root / "scenario1" / "invoice.pdf"
            good.write_bytes(b"%PDF ok")
            link = root / "scenario1" / "link.pdf"
            link.symlink_to(outside)
            big = root / "scenario1" / "big.pdf"
            big.write_bytes(b"x" * 2048)

            self.assertTrue(is_safe_source_file(good, root))
            self.assertFalse(is_safe_source_file(link, root))
            self.assertFalse(is_safe_source_file(outside, root))
            self.assertFalse(is_safe_source_file(big, root, max_bytes=1024))
            self.assertEqual([path.name for path in iter_scenario_files(root)], ["big.pdf", "invoice.pdf"])


if __name__ == "__main__":
    unittest.main()
