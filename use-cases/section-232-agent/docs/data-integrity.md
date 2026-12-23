# Data integrity and concurrency safeguards

This page describes the safeguards added for the data-integrity and
race-condition findings of the security review. Each section names the finding, the
behaviour now, the files involved and the tests that cover it.

## Section 232 weight exemption (#37)

The 15% rule declares an item "not subject" when steel + aluminum + copper
make up less than 15% of the item weight. Impossible weights could trigger it.

- `POST /api/metal-composition/section-232/classify` answers **422** for
  negative, infinite or NaN grams, for a total weight of 0 or less, and when the
  metal grams exceed the total weight
  (`Section232TopLevelComposition`, `Section232DirectClassificationRequest` in
  `api/app/models/metal_composition.py`).
- The workflow path has the same check inside
  `apply_section_232_weight_override`
  (`api/app/services/metal_composition/section_232_rules_engine.py`). Invalid
  weights keep the ruleset decision, report `reason="invalid_weight_data"` and
  set `needs_human_review`.
- Tests: `api/tests/test_section_232_weight_validation.py`.

## Diagram evidence (#45, #54, #58)

All in `api/app/services/metal_composition/workflow/diagrams.py`:

- **Batch merge (#45).** When the diagram pages are analysed in several
  batches, one winning batch (by basis priority, then the strength of its
  explicit weight evidence, then batch order) supplies the share, certainty,
  basis, reasoning and composition together. Before, the maximum share of one
  batch could be combined with "exact" certainty from another.
- **Zoom refinement (#58).** The refinement result is merged into the first
  result: evidence of the zoomed pages is replaced, and evidence of other pages
  is kept.
- **Citations (#54).** Weight and material evidence get `citation_verified`.
  Evidence that cites a file or page that was never sent to the model is set to
  `is_explicit=False`. It is not used for matched evidence, report source
  documents, the fallback composition or the "exact" certainty. When a value
  and a known unit are present, grams are computed from them, not from the
  model's `normalized_grams`.
- Tests: `api/tests/test_diagram_evidence.py`.

## Local serving snapshot (#44, #47)

`LocalSnapshotStore` (`api/app/services/metal_composition/serving_store.py`):

- Each save writes a complete generation (`source_lookup.parquet`,
  `prepared_features.parquet`, `metadata.json`) to
  `<cache_dir>/snapshots/<generation>/`. It then switches
  `<cache_dir>/snapshot_current.json` with an atomic `os.replace`. A crash or a
  concurrent save never mixes files of two saves. The current generation and
  the one before it are kept.
- Pickle snapshots are no longer read. Loading a pickle that someone replaced
  in the cache directory would run arbitrary code. Old `.pkl` files and the
  old flat Parquet files are deleted after the next save. The flat Parquet
  files are still read until then.
- Tests: `api/tests/test_local_snapshot_store.py`.

## HANA table refresh (#48, #61)

`HANAConnection.refresh_serving_table` (`api/app/utils/hana.py`):

1. It loads the data into a staging table with a unique name
   (`<TABLE>__STG_<random>`) and checks the row count with `COUNT(*)`.
2. It creates the target table if it is missing, or adds new columns to it.
   Columns are added, never dropped, and this DDL step does not touch the data.
3. It runs `DELETE` and `INSERT ... SELECT` in **one transaction**. If that
   fails, it rolls back, so readers keep the previous rows. The live table is
   never dropped and recreated. The staging table is always dropped.

`allow_empty=True` clears the table for an empty source. The HTS code map uses
it (`hts_catalog.py`), so removing all mappings from the source file also
removes them from HANA. Before, the old mappings stayed.

Tests: `api/tests/test_hana_refresh.py`, `api/tests/test_hts_catalog.py`.

## Published Section 232 ruleset (#56, #62)

- **Optimistic versioning (#56).** Publishing a draft batch and deleting a
  published HTS code each build a full new ruleset version from the active
  rules. Both now read the active version first. The store rejects the write
  with `Section232RulesetVersionConflictError` (HTTP **409**, "The published
  ruleset changed ...; reload and retry.") when another version became active
  in the meantime. Before, the later writer silently restored deleted rules or
  dropped newly published ones.
  Files: `section_232_rulesets.py`, `section_232_service.py`, `store_protocols.py`.
- **Projection by date (#62).** When a stored ruleset holds several rules for
  one HTS code, the projection keeps the newest rule that is effective on the
  evaluation date. Only when none is effective does it fall back to the newest
  rule. **Remaining limitation:** publication still keeps one rule per HTS
  code, by design (`_section_232_publication_slot_identity` in `service.py`).
  So a newer rule that only starts in the future still replaces the current
  rule for that code when it is published. Allowing several dated rules per
  code is a product change and was left out of scope.
- Tests: `api/tests/test_section_232_rulesets.py`,
  `api/tests/test_section_232_ruleset_follow_up.py`.

## Background job results (#60)

A background job may store a classification snapshot only while it still owns
the item. Checking ownership and writing are now one step
(`api/app/services/metal_composition/job_ownership.py`):

- **HANA.** The UI-state store reads the ownership row `FOR UPDATE` in the same
  transaction as the snapshot insert and the history pruning. A newer job that
  supersedes the item has to delete that row, so it waits for this transaction.
- **In memory.** The check and the append run under the job store's lock,
  which supersede also takes.
- Tests: `api/tests/test_job_ownership_guard.py`.

## Item documents (#68, #70)

- **Atomic, non-destructive upload (#70).** PDFs are written to a temporary
  file and renamed into place (`documents.py`). A re-upload with the same name
  but different bytes is stored as `<name>-<sha256 prefix>.pdf`. The file that
  earlier classifications cite stays unchanged. Identical bytes reuse the
  existing file.
- **Atomic assignment append (#70).** `append_document_assignment` reads, checks
  the per-item limit and writes the new assignment revision in one step. On
  HANA it runs in one transaction, with the item's rows locked `FOR UPDATE`.
  Two concurrent uploads for the same item no longer drop each other's PDF.
  `replace_document_assignments` also inserts the new revision and deletes the
  old ones in one transaction.
- **Item-scoped assignment (#68, server).** `PUT .../items/{id}/documents`
  accepts only PDFs inside that item's own upload folder
  (`<upload root>/<scope>/<item_id>/`).
- **Request-sequence guard (#68, UI).** `ui/src/modules/request-sequence.js` is
  used by `product-detail.js`. A late response for another item, or from an
  earlier visit of the page, no longer overwrites the open item's state, so its
  PDFs cannot be saved on the wrong item.
- Tests: `api/tests/test_document_store_integrity.py`,
  `ui/tests/request-sequence.test.js`.

## How to test

```bash
cd api && python -m pytest tests -q
cd ui && node --test tests/
```
