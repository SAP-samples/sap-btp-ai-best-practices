from __future__ import annotations

import json
import unittest
from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace

from api.app.price_changes.batch_resolution import (
    BatchPriceChangeProcessingError,
    BatchPriceChangeProcessor,
    CanonicalPriceChangeItem,
    build_completion_payload,
    build_s4_context_packets,
    normalize_extraction_to_canonical_items,
)
from api.app.price_changes.completion_model import CompletionDecision, CompletionResponse
from api.app.price_changes.models import AgentProposal, GmailEmail, RawExtraction, RawExtractionItem, RequestedPrice


def canonical_item(
    item_index: int = 0,
    supplier_id: str | None = "SUP001",
    supplier_name: str | None = None,
    supplier_email: str | None = None,
    material_number: str | None = "A8510032",
    material_description: str | None = None,
) -> CanonicalPriceChangeItem:
    """Build a minimal canonical price-change row for S/4 planning tests.

    Args:
        item_index: Zero-based source item index.
        supplier_id: Optional extracted supplier id.
        supplier_name: Optional extracted supplier name.
        supplier_email: Optional extracted supplier email.
        material_number: Optional extracted material number.
        material_description: Optional extracted material description.

    Returns:
        CanonicalPriceChangeItem with price fields set to stable test defaults.
    """
    return CanonicalPriceChangeItem(
        item_index=item_index,
        supplier_id=supplier_id,
        supplier_name=supplier_name,
        supplier_email=supplier_email,
        material_number=material_number,
        material_description=material_description,
        original_price=None,
        requested_price="10.00",
        currency="EUR",
        uom="EA",
        effective_from=None,
        effective_to=None,
        notes=None,
        confidence=0.9,
        price_change_mode="absolute",
        price_change_value="10.00",
    )


class RecordingLookupRepository:
    """Record S/4 lookup calls and return deterministic fixture responses.

    Args:
        config: Optional lookup config exposed to S/4 context planning.
        supplier_results: Optional responses keyed by lookup method and value.
        material_results: Optional responses keyed by lookup method and value.
        current_price_results: Optional responses keyed by supplier/material pair.
        price_candidate_result: Response returned by ambiguous price-context lookup.

    Attributes:
        calls: Ordered lookup calls as method name and positional arguments.
    """

    def __init__(
        self,
        config: object | None = None,
        supplier_results: dict[tuple[str, str], dict[str, object]] | None = None,
        material_results: dict[tuple[str, str, str | None], dict[str, object]] | None = None,
        current_price_results: dict[tuple[str, str], dict[str, object]] | None = None,
        price_candidate_result: dict[str, object] | None = None,
    ) -> None:
        """Create the recording test double.

        Args:
            config: Optional S/4 lookup config object.
            supplier_results: Supplier lookup fixtures keyed by method/value.
            material_results: Material lookup fixtures keyed by method/value/scope.
            current_price_results: Exact current-price fixtures keyed by supplier/material.
            price_candidate_result: Price-context candidate fixture response.

        Returns:
            None.
        """
        self.config = config
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.supplier_results = supplier_results or {}
        self.material_results = material_results or {}
        self.current_price_results = current_price_results or {}
        self.price_candidate_result = price_candidate_result or {
            "status": "found",
            "candidates": [
                {
                    "supplier_id": "SUP001",
                    "material_code": "A8510032",
                    "current_price": "9.00",
                    "currency": "EUR",
                }
            ],
        }

    def count_calls(self, method_name: str) -> int:
        """Count recorded calls for a lookup method.

        Args:
            method_name: Lookup method name to count.

        Returns:
            Number of calls recorded for the method.
        """
        return sum(1 for name, _args in self.calls if name == method_name)

    def find_supplier_by_email(self, email: str) -> dict[str, object]:
        """Return a supplier lookup fixture for an email address.

        Args:
            email: Supplier email or sender email.

        Returns:
            Supplier lookup response.
        """
        self.calls.append(("find_supplier_by_email", (email,)))
        return self.supplier_results.get(
            ("find_supplier_by_email", email),
            {"status": "found", "supplier": {"supplier_id": "SUP001", "supplier": "1009001"}},
        )

    def find_supplier_by_id(self, supplier_id: str) -> dict[str, object]:
        """Return a supplier lookup fixture for a supplier id.

        Args:
            supplier_id: Extracted supplier id.

        Returns:
            Supplier lookup response.
        """
        self.calls.append(("find_supplier_by_id", (supplier_id,)))
        return self.supplier_results.get(
            ("find_supplier_by_id", supplier_id),
            {"status": "found", "supplier": {"supplier_id": supplier_id, "supplier": "1009001"}},
        )

    def find_supplier_by_name(self, name_or_company: str) -> dict[str, object]:
        """Return a supplier lookup fixture for a supplier name.

        Args:
            name_or_company: Extracted supplier name.

        Returns:
            Supplier lookup response.
        """
        self.calls.append(("find_supplier_by_name", (name_or_company,)))
        return self.supplier_results.get(
            ("find_supplier_by_name", name_or_company),
            {"status": "found", "candidates": [{"supplier_id": "SUP001", "supplier": "1009001"}]},
        )

    def find_material_by_number(self, material_number: str) -> dict[str, object]:
        """Return a material lookup fixture for a material number.

        Args:
            material_number: Extracted material number.

        Returns:
            Material lookup response.
        """
        self.calls.append(("find_material_by_number", (material_number,)))
        return self.material_results.get(
            ("find_material_by_number", material_number, None),
            {"status": "found", "material": {"material_code": material_number}},
        )

    def search_materials_by_description(self, query: str, supplier_id: str | None = None) -> dict[str, object]:
        """Return a material lookup fixture for a description query.

        Args:
            query: Extracted material description.
            supplier_id: Optional selected supplier scope.

        Returns:
            Material lookup response.
        """
        self.calls.append(("search_materials_by_description", (query, supplier_id)))
        return self.material_results.get(
            ("search_materials_by_description", query, supplier_id),
            {"status": "found", "candidates": [{"material_code": "A8510032"}]},
        )

    def get_current_supplier_material_price(self, supplier_id: str, material_number: str) -> dict[str, object]:
        """Return an exact current-price fixture.

        Args:
            supplier_id: Selected supplier id.
            material_number: Selected material number.

        Returns:
            Exact current-price lookup response.
        """
        self.calls.append(("get_current_supplier_material_price", (supplier_id, material_number)))
        return self.current_price_results.get(
            (supplier_id, material_number),
            {"status": "found", "price": {"current_price": "9.00", "currency": "EUR"}},
        )

    def find_supplier_material_price_candidates(
        self,
        supplier_candidates: list[dict[str, object]],
        material_candidates: list[dict[str, object]],
        purchasing_organizations: list[str] | None = None,
        info_record_categories: list[str] | None = None,
        plants: list[str] | None = None,
    ) -> dict[str, object]:
        """Return price-context candidates for ambiguous or non-singular contexts.

        Args:
            supplier_candidates: Supplier rows available for context planning.
            material_candidates: Material rows available for context planning.
            purchasing_organizations: Optional purchasing organizations for price context.
            info_record_categories: Optional info-record categories for price context.
            plants: Optional plants for price context.

        Returns:
            Price-context candidate lookup response.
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
        return self.price_candidate_result


class RecordingDraftTools(RecordingLookupRepository):
    """Record persisted drafts while reusing deterministic S/4 lookup fixtures.

    Args:
        config: Optional lookup config exposed to S/4 context planning.
        supplier_results: Optional responses keyed by lookup method and value.
        material_results: Optional responses keyed by lookup method and value.
        current_price_results: Optional responses keyed by supplier/material pair.
        price_candidate_result: Response returned by ambiguous price-context lookup.

    Attributes:
        persisted: Persisted draft call payloads in call order.
    """

    def __init__(
        self,
        config: object | None = None,
        supplier_results: dict[tuple[str, str], dict[str, object]] | None = None,
        material_results: dict[tuple[str, str, str | None], dict[str, object]] | None = None,
        current_price_results: dict[tuple[str, str], dict[str, object]] | None = None,
        price_candidate_result: dict[str, object] | None = None,
    ) -> None:
        """Create the draft-recording test double.

        Args:
            config: Optional S/4 lookup config object.
            supplier_results: Supplier lookup fixtures keyed by method/value.
            material_results: Material lookup fixtures keyed by method/value/scope.
            current_price_results: Exact current-price fixtures keyed by supplier/material.
            price_candidate_result: Price-context candidate fixture response.

        Returns:
            None.
        """
        super().__init__(
            config=config,
            supplier_results=supplier_results,
            material_results=material_results,
            current_price_results=current_price_results,
            price_candidate_result=price_candidate_result,
        )
        self.persisted: list[dict[str, object]] = []

    def persist_price_change_draft(
        self,
        proposal: AgentProposal,
        extraction_id: str,
        item_index: int,
        raw_agent_output: dict[str, object],
    ) -> str:
        """Record a draft persistence call and return a stable draft id.

        Args:
            proposal: Proposal being persisted.
            extraction_id: Extraction id passed by the processor.
            item_index: Canonical item index being persisted.
            raw_agent_output: Audit payload from the batch processor.

        Returns:
            Deterministic draft id for assertions.
        """
        draft_id = f"draft-{len(self.persisted) + 1}"
        self.persisted.append(
            {
                "draft_id": draft_id,
                "proposal": proposal,
                "extraction_id": extraction_id,
                "item_index": item_index,
                "raw_agent_output": raw_agent_output,
            }
        )
        return draft_id


class FakeCompletionClient:
    """Completion client fake that records payloads and returns queued responses.

    Args:
        responses: Completion responses or exceptions to return per complete call.

    Attributes:
        calls: Recorded completion call metadata in call order.
    """

    def __init__(self, responses: list[CompletionResponse | Exception]) -> None:
        """Create a fake completion client.

        Args:
            responses: CompletionResponse values returned or exceptions raised one per call.

        Returns:
            None.
        """
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        payload: dict[str, object],
        token_usage_tracker: object | None = None,
        gmail_message_id: str | None = None,
        extraction_id: str | None = None,
        llm_usage_context: object | None = None,
    ) -> CompletionResponse:
        """Record one completion request and return or raise the next queued response.

        Args:
            payload: Completion payload under test.
            token_usage_tracker: Optional tracker passed through by the processor.
            gmail_message_id: Gmail message id passed through by the processor.
            extraction_id: Extraction id passed through by the processor.
            llm_usage_context: Optional Cloud Logging context passed through by the processor.

        Returns:
            Next queued CompletionResponse.

        Raises:
            Exception: Next queued value when it is an exception.
        """
        self.calls.append(
            {
                "payload": payload,
                "token_usage_tracker": token_usage_tracker,
                "gmail_message_id": gmail_message_id,
                "extraction_id": extraction_id,
                "llm_usage_context": llm_usage_context,
            }
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class RecordingProgressReporter:
    """Record progress reporter events emitted by the batch processor.

    Attributes:
        events: Ordered event dictionaries containing stage, message, and metadata.
    """

    def __init__(self) -> None:
        """Create an empty progress event recorder.

        Returns:
            None.
        """
        self.events: list[dict[str, object]] = []

    def event(
        self,
        stage: str,
        message: str,
        metadata: dict[str, object] | None = None,
    ) -> None:
        """Record one progress event call.

        Args:
            stage: Sanitized runtime stage name.
            message: Human-readable progress message.
            metadata: Optional stage metadata.

        Returns:
            None.
        """
        self.events.append(
            {
                "stage": stage,
                "message": message,
                "metadata": metadata or {},
            }
        )


def email_fixture() -> GmailEmail:
    """Build a stable Gmail email fixture for batch processor tests.

    Returns:
        GmailEmail with sender, subject, body, and email date populated.
    """
    return GmailEmail(
        gmail_message_id="gmail-1",
        thread_id="thread-1",
        sender_name="Supplier Sender",
        sender_email="supplier@example.com",
        subject="Price update",
        body="Please set A8510032 to 10.00 EUR per EA from 2026-07-01.",
        email_date=datetime(2026, 6, 5, 9, 30),
    )


def extraction_fixture(item_count: int = 1, uom: str | None = "EA") -> RawExtraction:
    """Build a stable raw extraction fixture with configurable item count.

    Args:
        item_count: Number of line items to include.
        uom: Unit of measure to place on each item, or None.

    Returns:
        RawExtraction containing the requested number of items.
    """
    return RawExtraction(
        is_price_request=True,
        reason="Supplier asks for a price change.",
        confidence=0.9,
        supplier_id="SUP001",
        supplier_name="Supplier One",
        supplier_email="supplier@example.com",
        items=[
            RawExtractionItem(
                material_number=f"A851003{index + 2}",
                material_description=f"Product {index + 1}",
                requested_price=RequestedPrice(mode="absolute", value=f"{10 + index}.00"),
                currency="EUR",
                valid_from_raw="2026-07-01",
                uom=uom,
                confidence=0.8,
            )
            for index in range(item_count)
        ],
    )


class CanonicalNormalizationTests(unittest.TestCase):
    def test_normalization_preserves_existing_extractor_output_and_expands_nulls(self) -> None:
        extraction = RawExtraction(
            is_price_request=True,
            reason="Supplier asks for a price change.",
            confidence=0.9,
            supplier_id="SUP002",
            supplier_name="Green Energy",
            supplier_email=None,
            items=[
                RawExtractionItem(
                    material_number="A8622040",
                    material_description="Terra-Flex Trail Runners",
                    requested_price=RequestedPrice(mode="absolute", value="11.236"),
                    currency=None,
                    valid_from_raw=None,
                    valid_to_raw=None,
                    uom=None,
                    notes="2026 price column selected by extractor.",
                    confidence=0.8,
                )
            ],
        )

        items = normalize_extraction_to_canonical_items(extraction)

        self.assertEqual(len(items), 1)
        row = items[0]
        self.assertEqual(row.item_index, 0)
        self.assertEqual(row.supplier_id, "SUP002")
        self.assertEqual(row.supplier_name, "Green Energy")
        self.assertIsNone(row.supplier_email)
        self.assertEqual(row.material_number, "A8622040")
        self.assertEqual(row.material_description, "Terra-Flex Trail Runners")
        self.assertIsNone(row.original_price)
        self.assertEqual(row.requested_price, "11.236")
        self.assertEqual(row.price_change_mode, "absolute")
        self.assertEqual(row.price_change_value, "11.236")
        self.assertIsNone(row.currency)
        self.assertIsNone(row.uom)
        self.assertIsNone(row.effective_from)
        self.assertIsNone(row.effective_to)
        self.assertEqual(row.notes, "2026 price column selected by extractor.")

    def test_normalization_keeps_one_item_when_extractor_returns_empty_items(self) -> None:
        extraction = RawExtraction(
            is_price_request=True,
            reason="Price request with missing line details.",
            confidence=0.3,
            supplier_email="supplier@example.com",
            items=[],
        )

        items = normalize_extraction_to_canonical_items(extraction)

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].item_index, 0)
        self.assertEqual(items[0].supplier_email, "supplier@example.com")
        self.assertIsNone(items[0].material_number)

    def test_normalization_lifts_item_supplier_identity_from_sheet_notes(self) -> None:
        """Item-level supplier sheet notes override email sender names for S/4 lookup."""
        extraction = RawExtraction(
            is_price_request=True,
            reason="Supplier attached a multi-sheet price list.",
            confidence=0.9,
            supplier_name="Hannah Schmidt",
            supplier_email="supplier.contact@example.com",
            items=[
                RawExtractionItem(
                    material_number="A8622040",
                    requested_price=RequestedPrice(mode="absolute", value="11,236"),
                    valid_from_raw="2026",
                    notes="Sheet Green Energy; supplier entity SUP002; Version CBD V13.",
                    confidence=0.95,
                )
            ],
        )

        items = normalize_extraction_to_canonical_items(extraction)

        self.assertEqual(items[0].supplier_id, "SUP002")
        self.assertEqual(items[0].supplier_name, "Green Energy")
        self.assertEqual(items[0].supplier_email, "supplier.contact@example.com")

    def test_normalization_maps_sheet_names_to_supplier_ids_from_extraction_reason(self) -> None:
        """Extractor reason supplier mappings are applied to sheet-scoped rows."""
        extraction = RawExtraction(
            is_price_request=True,
            reason=(
                "Supplier email provides 2026 price lists for two supplier entities "
                "(SUP002 Green Energy and SUP003 Viva Logistics)."
            ),
            confidence=0.94,
            supplier_name="Hannah Schmidt",
            supplier_email="supplier.contact@example.com",
            items=[
                RawExtractionItem(
                    material_number="A8622040",
                    requested_price=RequestedPrice(mode="absolute", value="11,236"),
                    valid_from_raw="2026",
                    notes="Sheet: Green Energy; Part Price 2026=11,236; Version CBD V13.",
                    confidence=0.95,
                ),
                RawExtractionItem(
                    material_number="A8733051",
                    requested_price=RequestedPrice(mode="absolute", value="11.846"),
                    valid_from_raw="2026",
                    notes="Sheet: Viva Logistics; Part Price 2026=11.846; Version CBD V6.",
                    confidence=0.95,
                ),
            ],
        )

        items = normalize_extraction_to_canonical_items(extraction)

        self.assertEqual(items[0].supplier_id, "SUP002")
        self.assertEqual(items[0].supplier_name, "Green Energy")
        self.assertEqual(items[1].supplier_id, "SUP003")
        self.assertEqual(items[1].supplier_name, "Viva Logistics")


class S4ContextPlanningTests(unittest.TestCase):
    def test_deduplicates_repeated_s4_lookups_across_rows(self) -> None:
        """Repeated canonical rows reuse supplier, material, and price lookups."""
        repository = RecordingLookupRepository()
        items = [canonical_item(item_index=0), canonical_item(item_index=1)]

        packets = build_s4_context_packets(SimpleNamespace(sender_email="sender@example.com"), items, repository)

        self.assertEqual(len(packets), 2)
        self.assertEqual(repository.count_calls("find_supplier_by_id"), 1)
        self.assertEqual(repository.count_calls("find_material_by_number"), 1)
        self.assertEqual(repository.count_calls("get_current_supplier_material_price"), 1)
        self.assertEqual(packets[0].current_price, {"current_price": "9.00", "currency": "EUR"})
        self.assertEqual(packets[1].current_price, {"current_price": "9.00", "currency": "EUR"})

    def test_auto_selects_exact_and_single_supplier_material_candidates(self) -> None:
        """Exact objects and one-row candidate lists become selected context."""
        repository = RecordingLookupRepository(
            supplier_results={
                ("find_supplier_by_name", "Green Energy"): {
                    "status": "found",
                    "candidates": [{"supplier_id": "SUP777", "supplier": "1009777"}],
                }
            },
            material_results={
                ("search_materials_by_description", "trail shoe", "SUP777"): {
                    "status": "found",
                    "candidates": [{"material_code": "A7777777", "description": "Trail Shoe"}],
                }
            },
        )
        items = [
            canonical_item(
                supplier_id=None,
                supplier_name="Green Energy",
                material_number=None,
                material_description="trail shoe",
            )
        ]

        packets = build_s4_context_packets(SimpleNamespace(sender_email="sender@example.com"), items, repository)

        self.assertEqual(packets[0].selected_supplier, {"supplier_id": "SUP777", "supplier": "1009777"})
        self.assertEqual(packets[0].selected_material, {"material_code": "A7777777", "description": "Trail Shoe"})
        self.assertIn(("search_materials_by_description", ("trail shoe", "SUP777")), repository.calls)

    def test_exact_price_lookup_only_runs_for_singular_supplier_material_and_purchasing_context(self) -> None:
        """Exact current price is called after supplier, material, and config are singular."""
        repository = RecordingLookupRepository(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": "8.50", "currency": "EUR", "uom": "EA"},
                }
            }
        )

        packets = build_s4_context_packets(
            SimpleNamespace(sender_email="sender@example.com"),
            [canonical_item()],
            repository,
        )

        call_order = [method for method, _args in repository.calls]
        self.assertEqual(repository.count_calls("get_current_supplier_material_price"), 1)
        self.assertEqual(repository.count_calls("find_supplier_material_price_candidates"), 0)
        self.assertLess(
            call_order.index("find_supplier_by_id"),
            call_order.index("get_current_supplier_material_price"),
        )
        self.assertLess(
            call_order.index("find_material_by_number"),
            call_order.index("get_current_supplier_material_price"),
        )
        self.assertEqual(packets[0].current_price, {"current_price": "8.50", "currency": "EUR", "uom": "EA"})

    def test_multiple_material_candidates_stay_unselected_and_produce_price_context_candidates(self) -> None:
        """Ambiguous materials remain candidates and trigger price-context planning."""
        repository = RecordingLookupRepository(
            material_results={
                ("find_material_by_number", "A8510032", None): {
                    "status": "ambiguous",
                    "candidates": [
                        {"material_code": "A8510032", "description": "Trail Shoe"},
                        {"material_code": "A8510033", "description": "Road Shoe"},
                    ],
                }
            },
            price_candidate_result={
                "status": "ambiguous",
                "candidates": [
                    {"supplier_id": "SUP001", "material_code": "A8510032", "current_price": "9.00"},
                    {"supplier_id": "SUP001", "material_code": "A8510033", "current_price": "11.00"},
                ],
            },
        )

        packets = build_s4_context_packets(
            SimpleNamespace(sender_email="sender@example.com"),
            [canonical_item()],
            repository,
        )

        self.assertIsNone(packets[0].selected_material)
        self.assertEqual(len(packets[0].material_candidates), 2)
        self.assertEqual(repository.count_calls("get_current_supplier_material_price"), 0)
        self.assertEqual(repository.count_calls("find_supplier_material_price_candidates"), 1)
        self.assertEqual(len(packets[0].price_context_candidates), 2)

    def test_non_singular_purchasing_context_uses_price_context_candidates(self) -> None:
        """List-valued purchasing config is passed to price-context fallback."""
        repository = RecordingLookupRepository(
            config=SimpleNamespace(
                purchasing_organization=("1010", "1020"),
                info_record_category=["0", "2"],
                plant={"", "1000"},
            )
        )

        packets = build_s4_context_packets(
            SimpleNamespace(sender_email="sender@example.com"),
            [canonical_item()],
            repository,
        )

        self.assertEqual(repository.count_calls("get_current_supplier_material_price"), 0)
        self.assertEqual(repository.count_calls("find_supplier_material_price_candidates"), 1)
        self.assertEqual(len(packets[0].price_context_candidates), 1)
        price_candidate_call = [
            args for method, args in repository.calls if method == "find_supplier_material_price_candidates"
        ][0]
        self.assertEqual(price_candidate_call[2], ["1010", "1020"])
        self.assertEqual(price_candidate_call[3], ["0", "2"])
        self.assertEqual(price_candidate_call[4], ["", "1000"])

    def test_cache_supports_hashable_keys_for_list_and_dict_price_candidate_args(self) -> None:
        """Price-context candidate lookups with list/dict args are cacheable."""
        repository = RecordingLookupRepository(
            config=SimpleNamespace(
                purchasing_organization=("1010", "1020"),
                info_record_category="0",
                plant="",
            )
        )
        items = [canonical_item(item_index=0), canonical_item(item_index=1)]

        packets = build_s4_context_packets(SimpleNamespace(sender_email="sender@example.com"), items, repository)

        self.assertEqual(len(packets), 2)
        self.assertEqual(repository.count_calls("find_supplier_material_price_candidates"), 1)
        self.assertEqual(packets[0].price_context_candidates, packets[1].price_context_candidates)

    def test_model_context_is_json_safe_and_packets_do_not_share_lookup_rows(self) -> None:
        """Decimal lookup payloads become JSON-safe copies per packet."""
        exact_repository = RecordingLookupRepository(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {
                        "current_price": Decimal("9.00"),
                        "currency": "EUR",
                        "tiers": [{"minimum_quantity": Decimal("1")}],
                    },
                }
            }
        )
        exact_packets = build_s4_context_packets(
            SimpleNamespace(sender_email="sender@example.com"),
            [canonical_item(item_index=0), canonical_item(item_index=1)],
            exact_repository,
        )

        json.dumps(exact_packets[0].model_context())
        self.assertEqual(exact_packets[0].model_context()["current_price"]["current_price"], "9.00")
        self.assertIsNot(exact_packets[0].current_price, exact_packets[1].current_price)
        self.assertIsNot(exact_packets[0].current_price["tiers"][0], exact_packets[1].current_price["tiers"][0])

        candidate_repository = RecordingLookupRepository(
            config=SimpleNamespace(
                purchasing_organization=("1010", "1020"),
                info_record_category="0",
                plant="",
            ),
            price_candidate_result={
                "status": "found",
                "candidates": [
                    {
                        "supplier_id": "SUP001",
                        "material_code": "A8510032",
                        "current_price": Decimal("9.00"),
                    }
                ],
            },
        )
        candidate_packets = build_s4_context_packets(
            SimpleNamespace(sender_email="sender@example.com"),
            [canonical_item(item_index=0), canonical_item(item_index=1)],
            candidate_repository,
        )

        json.dumps(candidate_packets[0].model_context())
        self.assertEqual(candidate_packets[0].model_context()["price_context_candidates"][0]["current_price"], "9.00")
        self.assertIsNot(
            candidate_packets[0].price_context_candidates[0],
            candidate_packets[1].price_context_candidates[0],
        )


class CompletionPayloadTests(unittest.TestCase):
    def test_payload_contains_email_extraction_item_indexes_and_s4_current_price(self) -> None:
        """Completion payload includes JSON-safe source, canonical, and S/4 context."""
        email = email_fixture()
        extraction = extraction_fixture()
        repository = RecordingLookupRepository(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": Decimal("9.00"), "currency": "EUR", "uom": "EA"},
                }
            }
        )
        packets = build_s4_context_packets(
            email,
            normalize_extraction_to_canonical_items(extraction),
            repository,
        )

        payload = build_completion_payload(email, extraction, packets)

        json.dumps(payload)
        self.assertEqual(payload["task"], "complete_price_change_draft_rows")
        self.assertEqual(payload["email"]["gmail_message_id"], "gmail-1")
        self.assertEqual(payload["extraction"]["supplier_id"], "SUP001")
        self.assertEqual([item["item_index"] for item in payload["items"]], [0])
        item_payload = payload["items"][0]
        self.assertEqual(item_payload["canonical_item"]["material_number"], "A8510032")
        self.assertEqual(item_payload["s4_context"]["current_price"]["current_price"], "9.00")


class BatchPriceChangeProcessorTests(unittest.TestCase):
    def test_persists_ready_draft_per_completion_item_when_mandatory_fields_resolve(self) -> None:
        """Processor stores one ready draft per completed canonical item."""
        email = email_fixture()
        extraction = extraction_fixture(item_count=2)
        tools = RecordingDraftTools(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": "9.00", "currency": "EUR", "uom": "EA"},
                },
                ("SUP001", "A8510033"): {
                    "status": "found",
                    "price": {"current_price": "10.00", "currency": "EUR", "uom": "EA"},
                },
            }
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            material_number="A8510032",
                            original_price="9.00",
                            requested_new_price="10.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Resolved.",
                        )
                    ]
                ),
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=1,
                            supplier_id="SUP001",
                            material_number="A8510033",
                            original_price="10.00",
                            requested_new_price="11.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Resolved.",
                        )
                    ]
                ),
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=1)

        results = processor.process_email(email, extraction, extraction_id="extraction-1")

        self.assertEqual([result.draft_id for result in results], ["draft-1", "draft-2"])
        self.assertEqual(len(tools.persisted), 2)
        self.assertEqual(len(completion_client.calls), 2)
        self.assertTrue(all(result.proposal.status == "ready_for_review" for result in results))
        self.assertTrue(all(not result.proposal.validation_errors for result in results))
        self.assertEqual(tools.persisted[0]["extraction_id"], "extraction-1")
        self.assertEqual(tools.persisted[0]["item_index"], 0)
        raw_output = tools.persisted[0]["raw_agent_output"]
        self.assertEqual(raw_output["canonical_item"]["item_index"], 0)
        self.assertEqual(raw_output["completion_decision"]["item_index"], 0)

    def test_absolute_decimal_comma_price_is_normalized_before_draft_persistence(self) -> None:
        """Localized comma-decimal price text is stored as decimal-dot proposal text."""
        email = email_fixture()
        extraction = extraction_fixture()
        extraction.items[0].requested_price = RequestedPrice(mode="absolute", value="11,236")
        tools = RecordingDraftTools(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": "9,000", "currency": "EUR", "uom": "EA"},
                }
            }
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            material_number="A8510032",
                            original_price="9,000",
                            requested_new_price="11,236",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Resolved localized decimal text.",
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-comma")

        self.assertEqual(results[0].proposal.original_price, "9.000")
        self.assertEqual(results[0].proposal.requested_new_price, "11.236")
        self.assertEqual(results[0].proposal.status, "ready_for_review")
        self.assertEqual(tools.persisted[0]["proposal"].requested_new_price, "11.236")

    def test_item_supplier_notes_enable_s4_price_completion_for_supplier_sheet_rows(self) -> None:
        """Supplier ids in sheet notes drive exact S/4 price and currency lookup."""
        email = email_fixture()
        email.sender_email = "supplier.contact@example.com"
        email.body = (
            "Attached is our consolidated price list for 2026, covering two supplier entities:\n"
            "- Green Energy (SUP002): 5 product lines.\n"
            "- Viva Logistics (SUP003): 5 product lines."
        )
        extraction = RawExtraction(
            is_price_request=True,
            reason="Workbook with item-level supplier sheets.",
            confidence=0.94,
            supplier_name="Hannah Schmidt",
            supplier_email="supplier.contact@example.com",
            items=[
                RawExtractionItem(
                    material_number="A8622040",
                    material_description="Terra-Flex Trail Runners",
                    requested_price=RequestedPrice(mode="absolute", value="11,236"),
                    valid_from_raw="2026",
                    notes="Sheet: Green Energy; Part Price 2026=11,236; Version CBD V13.",
                    confidence=0.95,
                )
            ],
        )
        tools = RecordingDraftTools(
            supplier_results={
                ("find_supplier_by_id", "SUP002"): {
                    "status": "found",
                    "supplier": {
                        "supplier_id": "SUP002",
                        "supplier": "1009002",
                        "company": "Green Energy",
                        "email": None,
                    },
                }
            },
            current_price_results={
                ("SUP002", "A8622040"): {
                    "status": "found",
                    "price": {
                        "supplier_id": "SUP002",
                        "supplier": "1009002",
                        "material_code": "A8622040",
                        "current_price": "110.00",
                        "currency": "EUR",
                        "uom": "EA",
                    },
                }
            },
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP002",
                            supplier_name="Green Energy",
                            supplier_email=None,
                            material_number="A8622040",
                            original_price=None,
                            requested_new_price="11,236",
                            currency=None,
                            uom="EA",
                            effective_from="2026",
                            confidence=0.83,
                            notes="Mirrors a live item-level supplier sheet completion response.",
                            unresolved_fields=["supplier_email", "original_price", "currency"],
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-supplier-sheet")

        proposal = results[0].proposal
        self.assertEqual(proposal.status, "ready_for_review")
        self.assertEqual(proposal.supplier_id, "SUP002")
        self.assertEqual(proposal.supplier_email, "supplier.contact@example.com")
        self.assertEqual(proposal.original_price, "110.00")
        self.assertEqual(proposal.requested_new_price, "11.236")
        self.assertEqual(proposal.currency, "EUR")
        self.assertEqual(proposal.uom, "EA")
        self.assertEqual(proposal.effective_from, "2026-01-01")
        self.assertEqual(proposal.validation_errors, [])
        self.assertIn(("get_current_supplier_material_price", ("SUP002", "A8622040")), tools.calls)

    def test_email_sheet_supplier_mapping_overrides_wrong_canonical_supplier_id(self) -> None:
        """Item sheet mapping prevents cross-supplier S/4 price lookup contamination."""
        email = email_fixture()
        email.sender_email = "supplier.contact@example.com"
        email.body = (
            "Attached is our consolidated price list for 2026, covering two supplier entities:\n"
            "- Green Energy (SUP002): 5 product lines.\n"
            "- Viva Logistics (SUP003): 5 product lines."
        )
        item = canonical_item(
            supplier_id="SUP002",
            supplier_name="Green Energy",
            supplier_email="supplier.contact@example.com",
            material_number="A8733051",
        )
        item = item.__class__(
            **{
                **item.model_context(),
                "notes": "Sheet: Viva Logistics; Part Price 2026=11.846; Version CBD V6.",
            }
        )
        repository = RecordingLookupRepository(
            supplier_results={
                ("find_supplier_by_id", "SUP003"): {
                    "status": "found",
                    "supplier": {
                        "supplier_id": "SUP003",
                        "supplier": "1009003",
                        "company": "Viva Logistics",
                    },
                }
            },
            current_price_results={
                ("SUP003", "A8733051"): {
                    "status": "found",
                    "price": {
                        "supplier_id": "SUP003",
                        "supplier": "1009003",
                        "material_code": "A8733051",
                        "current_price": "22.00",
                        "currency": "EUR",
                        "uom": "EA",
                    },
                }
            },
        )

        packets = build_s4_context_packets(email, [item], repository)

        self.assertEqual(packets[0].selected_supplier["supplier_id"], "SUP003")
        self.assertEqual(packets[0].current_price["current_price"], "22.00")
        self.assertIn(("find_supplier_by_id", ("SUP003",)), repository.calls)
        self.assertNotIn(("find_supplier_by_id", ("SUP002",)), repository.calls)

    def test_process_email_reports_documented_progress_stages(self) -> None:
        """Processor emits documented runtime stages around completion and persistence."""
        email = email_fixture()
        extraction = extraction_fixture()
        tools = RecordingDraftTools(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": "9.00", "currency": "EUR", "uom": "EA"},
                }
            }
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            material_number="A8510032",
                            original_price="9.00",
                            requested_new_price="10.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Resolved.",
                        )
                    ]
                )
            ]
        )
        progress_reporter = RecordingProgressReporter()
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        processor.process_email(
            email,
            extraction,
            extraction_id="extraction-progress",
            progress_reporter=progress_reporter,
        )

        stages = [event["stage"] for event in progress_reporter.events]
        self.assertEqual(
            stages,
            [
                "normalizing_extraction",
                "gathering_s4_context",
                "completing_rows",
                "draft_saved",
            ],
        )

    def test_process_email_raises_partial_results_when_later_batch_fails(self) -> None:
        """Persisted first-batch drafts remain visible when a later batch fails."""
        email = email_fixture()
        extraction = extraction_fixture(item_count=2)
        tools = RecordingDraftTools(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": "9.00", "currency": "EUR", "uom": "EA"},
                },
                ("SUP001", "A8510033"): {
                    "status": "found",
                    "price": {"current_price": "10.00", "currency": "EUR", "uom": "EA"},
                },
            }
        )
        original_error = RuntimeError("completion service unavailable")
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            material_number="A8510032",
                            original_price="9.00",
                            requested_new_price="10.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Resolved.",
                        )
                    ]
                ),
                original_error,
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=1)

        with self.assertRaises(BatchPriceChangeProcessingError) as context:
            processor.process_email(email, extraction, extraction_id="extraction-partial")

        self.assertEqual(str(context.exception), "completion service unavailable")
        self.assertIs(context.exception.original_error, original_error)
        self.assertIs(context.exception.__cause__, original_error)
        self.assertEqual([result.draft_id for result in context.exception.partial_results], ["draft-1"])
        self.assertEqual(len(tools.persisted), 1)
        self.assertEqual(len(completion_client.calls), 2)

    def test_persists_needs_human_review_when_completion_leaves_mandatory_fields_null(self) -> None:
        """Mandatory nulls remain explicit and produce backend validation errors."""
        email = email_fixture()
        email.sender_email = None
        extraction = extraction_fixture(uom=None)
        extraction.supplier_id = None
        extraction.supplier_name = None
        extraction.supplier_email = None
        tools = RecordingDraftTools(
            supplier_results={
                ("find_supplier_by_id", "SUP001"): {
                    "status": "ambiguous",
                    "candidates": [],
                }
            },
            current_price_results={},
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id=None,
                            material_number="A8510032",
                            original_price="9.00",
                            requested_new_price="10.00",
                            currency="EUR",
                            uom=None,
                            effective_from="2026-07-01",
                            confidence=0.4,
                            notes="Supplier and UOM are unresolved.",
                            unresolved_fields=["supplier_id", "uom"],
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-2")

        self.assertEqual(len(results), 1)
        proposal = results[0].proposal
        self.assertEqual(proposal.status, "needs_human_review")
        self.assertIn("supplier_id is required", proposal.validation_errors)
        self.assertIn("uom is required", proposal.validation_errors)

    def test_completion_cannot_make_ready_draft_with_ungrounded_material_and_original_price(self) -> None:
        """Completion-only material and current price values require human review."""
        email = email_fixture()
        extraction = extraction_fixture()
        extraction.items[0].material_number = "8000112"
        extraction.items[0].material_description = "Training Bibs"
        tools = RecordingDraftTools(
            material_results={
                ("find_material_by_number", "8000112", None): {
                    "status": "not_found",
                    "candidates": [],
                }
            },
            current_price_results={},
            price_candidate_result={"status": "not_found", "candidates": []},
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            supplier_name="Supplier One",
                            supplier_email="supplier@example.com",
                            material_number="A8733053",
                            material_description="Soccer Cleats",
                            original_price="25.00",
                            requested_new_price="30.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Completion picked a different item.",
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-ungrounded")

        self.assertEqual(len(results), 1)
        proposal = results[0].proposal
        self.assertEqual(proposal.status, "needs_human_review")
        self.assertEqual(proposal.material_number, "A8733053")
        self.assertIn(
            "material_number is not grounded in S/4 material candidates for this item",
            proposal.validation_errors,
        )
        self.assertIn(
            "original_price is not grounded in S/4 price context for this item",
            proposal.validation_errors,
        )

    def test_completion_can_select_s4_price_context_candidate_for_ready_draft(self) -> None:
        """Completion may choose a decisive material and price from S/4 candidates."""
        email = email_fixture()
        extraction = extraction_fixture()
        tools = RecordingDraftTools(
            material_results={
                ("find_material_by_number", "A8510032", None): {
                    "status": "ambiguous",
                    "candidates": [
                        {"material_code": "A8510032", "description": "Trail Shoe"},
                        {"material_code": "A8510033", "description": "Road Shoe"},
                    ],
                }
            },
            price_candidate_result={
                "status": "ambiguous",
                "candidates": [
                    {"supplier_id": "SUP001", "material_code": "A8510032", "current_price": "9.00", "currency": "EUR"},
                    {"supplier_id": "SUP001", "material_code": "A8510033", "current_price": "11.00", "currency": "EUR"},
                ],
            },
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            material_number="A8510033",
                            material_description="Road Shoe",
                            original_price="11.00",
                            requested_new_price="12.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Selected the matching S/4 candidate.",
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-candidate")

        proposal = results[0].proposal
        self.assertEqual(proposal.status, "ready_for_review")
        self.assertEqual(proposal.material_number, "A8510033")
        self.assertEqual(proposal.original_price, "11.00")
        self.assertEqual(proposal.validation_errors, [])

    def test_malformed_exact_s4_current_price_keeps_completion_price_under_review(self) -> None:
        """Completion cannot replace an unusable exact S/4 current price amount."""
        email = email_fixture()
        extraction = extraction_fixture()
        tools = RecordingDraftTools(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"currency": "EUR", "uom": "EA"},
                }
            }
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            material_number="A8510032",
                            original_price="9.00",
                            requested_new_price="10.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Filled missing current price.",
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-malformed-price")

        proposal = results[0].proposal
        self.assertEqual(proposal.status, "needs_human_review")
        self.assertEqual(proposal.original_price, "9.00")
        self.assertIn(
            "original_price is not grounded in a usable S/4 current price",
            proposal.validation_errors,
        )

    def test_completion_cannot_override_selected_s4_supplier_for_ready_draft(self) -> None:
        """Completion-only supplier ids cannot override selected S/4 supplier context."""
        email = email_fixture()
        extraction = extraction_fixture()
        tools = RecordingDraftTools(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": "9.00", "currency": "EUR", "uom": "EA"},
                }
            }
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP999",
                            material_number="A8510032",
                            original_price="9.00",
                            requested_new_price="10.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Completion chose a different supplier.",
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-supplier-override")

        proposal = results[0].proposal
        self.assertEqual(proposal.status, "needs_human_review")
        self.assertEqual(proposal.supplier_id, "SUP001")
        self.assertNotEqual(proposal.supplier_id, "SUP999")
        self.assertIn(
            "supplier_id does not match the selected S/4 supplier for this item",
            proposal.validation_errors,
        )

    def test_completion_can_select_s4_supplier_price_context_candidate_for_ready_draft(self) -> None:
        """Completion may choose a supplier supported by ambiguous S/4 price context."""
        email = email_fixture()
        extraction = extraction_fixture()
        extraction.supplier_id = None
        extraction.supplier_name = "Supplier"
        extraction.supplier_email = None
        tools = RecordingDraftTools(
            supplier_results={
                ("find_supplier_by_name", "Supplier"): {
                    "status": "ambiguous",
                    "candidates": [
                        {"supplier_id": "SUP001", "supplier": "1009001"},
                        {"supplier_id": "SUP002", "supplier": "1009002"},
                    ],
                }
            },
            price_candidate_result={
                "status": "ambiguous",
                "candidates": [
                    {"supplier_id": "SUP001", "material_code": "A8510032", "current_price": "9.00", "currency": "EUR"},
                    {"supplier_id": "SUP002", "material_code": "A8510032", "current_price": "8.00", "currency": "EUR"},
                ],
            },
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP002",
                            material_number="A8510032",
                            original_price="8.00",
                            requested_new_price="10.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Selected supported supplier and price context.",
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-supplier-candidate")

        proposal = results[0].proposal
        self.assertEqual(proposal.status, "ready_for_review")
        self.assertEqual(proposal.supplier_id, "SUP002")
        self.assertEqual(proposal.original_price, "8.00")
        self.assertEqual(proposal.validation_errors, [])

    def test_missing_completion_item_still_persists_needs_human_review_draft(self) -> None:
        """Omitted completion rows still produce a draft for each canonical item."""
        email = email_fixture()
        extraction = extraction_fixture(item_count=2)
        tools = RecordingDraftTools(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": "9.00", "currency": "EUR", "uom": "EA"},
                },
                ("SUP001", "A8510033"): {
                    "status": "found",
                    "price": {"current_price": "10.00", "currency": "EUR", "uom": "EA"},
                },
            }
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            material_number="A8510032",
                            original_price="9.00",
                            requested_new_price="10.00",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Resolved.",
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=10)

        results = processor.process_email(email, extraction, extraction_id="extraction-3")

        self.assertEqual(len(results), 2)
        self.assertEqual(len(tools.persisted), 2)
        self.assertEqual(results[0].proposal.status, "ready_for_review")
        self.assertEqual(results[1].proposal.status, "needs_human_review")
        self.assertIn("completion response omitted this item", results[1].proposal.validation_errors)
        self.assertEqual(tools.persisted[1]["item_index"], 1)

    def test_relative_price_with_raw_date_requires_human_review_when_completion_omits_final_price(self) -> None:
        """Relative deltas and raw date phrases are not treated as resolved final fields."""
        email = email_fixture()
        extraction = RawExtraction(
            is_price_request=True,
            reason="Supplier asks for a relative price change.",
            confidence=0.9,
            supplier_id="SUP001",
            supplier_name="Supplier One",
            supplier_email="supplier@example.com",
            items=[
                RawExtractionItem(
                    material_number="A8510032",
                    material_description="Product 1",
                    requested_price=RequestedPrice(mode="relative_percent", value="10%"),
                    currency="EUR",
                    valid_from_raw="tomorrow",
                    uom="EA",
                    confidence=0.8,
                )
            ],
        )
        tools = RecordingDraftTools(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": "9.00", "currency": "EUR", "uom": "EA"},
                }
            }
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            material_number="A8510032",
                            original_price="9.00",
                            requested_new_price=None,
                            currency="EUR",
                            uom="EA",
                            effective_from="tomorrow",
                            confidence=0.6,
                            notes="Needs final price calculation.",
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-4")

        self.assertEqual(len(results), 1)
        self.assertEqual(len(tools.persisted), 1)
        proposal = results[0].proposal
        self.assertEqual(proposal.status, "needs_human_review")
        self.assertIsNone(proposal.requested_new_price)
        self.assertIsNone(proposal.effective_from)
        self.assertIn(
            "requested_new_price must be computed for relative price changes",
            proposal.validation_errors,
        )
        self.assertIn("requested_new_price is required", proposal.validation_errors)
        self.assertIn("effective_from must be a normalized ISO date", proposal.validation_errors)
        self.assertIn("effective_from is required", proposal.validation_errors)

    def test_relative_price_echoed_delta_values_are_rejected_as_final_prices(self) -> None:
        """Completion must provide an absolute final price for relative price changes."""
        rejected_values = ["10%", "+10", "-5"]

        for requested_new_price in rejected_values:
            with self.subTest(requested_new_price=requested_new_price):
                email = email_fixture()
                extraction = RawExtraction(
                    is_price_request=True,
                    reason="Supplier asks for a relative price change.",
                    confidence=0.9,
                    supplier_id="SUP001",
                    supplier_name="Supplier One",
                    supplier_email="supplier@example.com",
                    items=[
                        RawExtractionItem(
                            material_number="A8510032",
                            material_description="Product 1",
                            requested_price=RequestedPrice(mode="relative_percent", value="10%"),
                            currency="EUR",
                            valid_from_raw="2026-07-01",
                            uom="EA",
                            confidence=0.8,
                        )
                    ],
                )
                tools = RecordingDraftTools(
                    current_price_results={
                        ("SUP001", "A8510032"): {
                            "status": "found",
                            "price": {"current_price": "100.00", "currency": "EUR", "uom": "EA"},
                        }
                    }
                )
                completion_client = FakeCompletionClient(
                    [
                        CompletionResponse(
                            items=[
                                CompletionDecision(
                                    item_index=0,
                                    supplier_id="SUP001",
                                    material_number="A8510032",
                                    original_price="100.00",
                                    requested_new_price=requested_new_price,
                                    currency="EUR",
                                    uom="EA",
                                    effective_from="2026-07-01",
                                    confidence=0.6,
                                    notes="Echoed relative change.",
                                )
                            ]
                        )
                    ]
                )
                processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

                results = processor.process_email(email, extraction, extraction_id="extraction-relative")

                proposal = results[0].proposal
                self.assertEqual(proposal.status, "needs_human_review")
                self.assertIsNone(proposal.requested_new_price)
                self.assertIn(
                    "requested_new_price must be a resolved absolute numeric price for relative price changes",
                    proposal.validation_errors,
                )
                self.assertIn("requested_new_price is required", proposal.validation_errors)

    def test_relative_price_clean_numeric_final_price_can_be_ready_for_review(self) -> None:
        """A computed absolute numeric final price is valid for relative changes."""
        email = email_fixture()
        extraction = RawExtraction(
            is_price_request=True,
            reason="Supplier asks for a relative price change.",
            confidence=0.9,
            supplier_id="SUP001",
            supplier_name="Supplier One",
            supplier_email="supplier@example.com",
            items=[
                RawExtractionItem(
                    material_number="A8510032",
                    material_description="Product 1",
                    requested_price=RequestedPrice(mode="relative_percent", value="10%"),
                    currency="EUR",
                    valid_from_raw="2026-07-01",
                    uom="EA",
                    confidence=0.8,
                )
            ],
        )
        tools = RecordingDraftTools(
            current_price_results={
                ("SUP001", "A8510032"): {
                    "status": "found",
                    "price": {"current_price": "100.00", "currency": "EUR", "uom": "EA"},
                }
            }
        )
        completion_client = FakeCompletionClient(
            [
                CompletionResponse(
                    items=[
                        CompletionDecision(
                            item_index=0,
                            supplier_id="SUP001",
                            material_number="A8510032",
                            original_price="100.00",
                            requested_new_price="110.50",
                            currency="EUR",
                            uom="EA",
                            effective_from="2026-07-01",
                            confidence=0.95,
                            notes="Computed final price.",
                        )
                    ]
                )
            ]
        )
        processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

        results = processor.process_email(email, extraction, extraction_id="extraction-relative-ready")

        proposal = results[0].proposal
        self.assertEqual(proposal.status, "ready_for_review")
        self.assertEqual(proposal.requested_new_price, "110.50")
        self.assertEqual(proposal.validation_errors, [])

    def test_compact_and_week_dates_are_rejected_as_unresolved_effective_dates(self) -> None:
        """Only strict YYYY-MM-DD dates are accepted as normalized effective dates."""
        rejected_dates = ["20260701", "2026-W27-3"]

        for effective_from in rejected_dates:
            with self.subTest(effective_from=effective_from):
                email = email_fixture()
                extraction = extraction_fixture()
                tools = RecordingDraftTools(
                    current_price_results={
                        ("SUP001", "A8510032"): {
                            "status": "found",
                            "price": {"current_price": "9.00", "currency": "EUR", "uom": "EA"},
                        }
                    }
                )
                completion_client = FakeCompletionClient(
                    [
                        CompletionResponse(
                            items=[
                                CompletionDecision(
                                    item_index=0,
                                    supplier_id="SUP001",
                                    material_number="A8510032",
                                    original_price="9.00",
                                    requested_new_price="10.00",
                                    currency="EUR",
                                    uom="EA",
                                    effective_from=effective_from,
                                    confidence=0.95,
                                    notes="Date is not strict ISO calendar form.",
                                )
                            ]
                        )
                    ]
                )
                processor = BatchPriceChangeProcessor(tools, completion_client, completion_batch_size=5)

                results = processor.process_email(email, extraction, extraction_id="extraction-date")

                proposal = results[0].proposal
                self.assertEqual(proposal.status, "needs_human_review")
                self.assertIsNone(proposal.effective_from)
                self.assertIn("effective_from must be a normalized ISO date", proposal.validation_errors)
                self.assertIn("effective_from is required", proposal.validation_errors)


if __name__ == "__main__":
    unittest.main()
