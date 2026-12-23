# Starting on a new (empty) HANA instance

## What this is for

The app keeps all of its data in SAP HANA. When it is pointed at a HANA
instance or schema that has never held its tables (a new landscape, a new
HANA instance after a credentials change), every table has to be created and
the reference data loaded again. This page describes how the app behaves on
such an empty workspace and the order in which to populate it.

## Behavior on an empty workspace

| Data | HANA tables | Created by | Filled by |
|---|---|---|---|
| Material Master (serving data) | `METAL_COMPOSITION_SERVING` | the first refresh | `api/scripts/refresh_metal_composition_hana.py` or the Settings page upload |
| HTS catalog | `HTS_2026_SOURCE_FILES`, `HTS_2026_SOURCE_STATUS`, `HTS_2026_CATALOG`, `HTS_2026_CODE_MAP` | API startup (source tables), first refresh (compiled tables) | `api/scripts/refresh_hts_hana_catalog.py` or the Settings page upload |
| Section 232 sources and rulesets | `METAL_COMPOSITION_SECTION232_*` | API startup | Settings page: upload the PDFs, review the draft, publish the ruleset |
| UI state, classification jobs, job ownership | `METAL_COMPOSITION_UI_*`, job tables | API startup | the app while it is used |

Startup with a missing or empty serving table:

- `HanaServingStore.load` first looks the table up in `SYS.TABLES`
  (`HANAConnection.catalog_has_table`). A missing table or a table without
  rows raises `ServingTableNotLoadedError`.
- `load_serving_store` answers that error with an **empty serving store**
  (`build_empty_serving_store`, `loaded_from="hana_empty"`) and logs a
  warning naming the table and schema. The API starts, the item list is
  empty, item details answer 404, and the Settings page works.
- The local snapshot is **not** used in this case: HANA is reachable and is
  telling the truth (no data yet), while a snapshot on disk may come from a
  different instance.
- Real HANA problems still stop startup: a failed login (HANA error 10), a
  missing binding or a missing privilege propagate from `catalog_has_table`
  (unlike `table_exists`, which answers `False` for any error), fall back to
  the snapshot as before, and fail when there is none.
- After a Material Master refresh the service cache is invalidated, so the
  next request loads the new rows without a restart.

Watch the startup log line
`HANA serving table ... does not exist in schema ... Starting with an empty item list.`
If it appears on an instance that should have data, the binding points at
the wrong schema (see the `schema` row of `docs/service-bindings.md`).

## Populating the workspace (in this order)

All commands run from the repository root. The deployments are run by you.

```bash
# 1. HANA user-provided service from the HANA_* values in api/.env.
#    --with-schema copies HANA_SCHEMA into the binding, so it becomes the
#    connection's currentSchema and all tables are created there.
#    Leave it out to use the login user's own schema instead.
python scripts/setup_local_bindings.py hana-ups --with-schema

# 2. vcap-local.json with the new HANA (and AI Core) credentials
python scripts/setup_local_bindings.py local

# 3. Material Master -> METAL_COMPOSITION_SERVING
#    (workbook from METAL_COMPOSITION_WORKBOOK_PATH in api/.env)
python api/scripts/refresh_metal_composition_hana.py

# 4. HTS catalog CSVs (data/hts_chapters) -> source-file and catalog tables
python api/scripts/refresh_hts_hana_catalog.py

# 5. Deploy, so the apps pick up the new binding and code
./deploy.sh private
```

Both scripts print the target schema before they write anything and show a
step progress bar. They print a JSON summary with row counts.

6. Open the app, go to **Settings** and upload the Section 232 PDFs
   (Federal Register notices, BIS guidance). Review the extracted draft rules and publish
   the ruleset; until a ruleset is published, Section 232 decisions report
   that no active ruleset exists.

Steps 3 and 4 can also be done on the Settings page after step 5: the API
now starts without a serving table.

### Why the HTS script writes the source files too

The Settings upload rebuilds the compiled catalog from **all stored source
files plus the new upload**. If only the compiled tables were filled, the
source-file table would stay empty and the next Settings upload of a single
chapter would rebuild the catalog from that chapter alone. The script
therefore uses `publish_hts_catalog_sources`
(`api/app/services/metal_composition/hts_catalog_publish.py`), which:

1. validates every CSV like an upload (`read_hts_catalog_directory`),
2. compiles the stored source set with the files applied on top and replaces
   the compiled tables (`refresh_hts_catalog_from_source_texts`),
3. stores the files in `HTS_2026_SOURCE_FILES` and records the refresh state
   shown on the Settings page.

Files stored earlier that are not in the directory stay in the catalog,
exactly as with a Settings upload; delete them on the Settings page.

## Files

- `api/app/utils/hana.py`: `catalog_has_table`, `current_schema`.
- `api/app/services/metal_composition/serving_store.py`:
  `ServingTableNotLoadedError`, `build_empty_serving_store`,
  `load_serving_store`.
- `api/app/services/metal_composition/hts_catalog_publish.py`: HTS publish
  steps shared with the CLI.
- `api/scripts/refresh_metal_composition_hana.py`,
  `api/scripts/refresh_hts_hana_catalog.py`: CLI loaders.

## Key snippet

```python
except ServingTableNotLoadedError as exc:
    logger.warning("%s Starting with an empty item list. ...", exc)
    store = build_empty_serving_store(metadata={..., "row_count": 0, "serving_table_loaded": False})
    return ServingStoreLoadResult(store=store, startup_timing=startup_timing, loaded_from="hana_empty")
```

## Testing

```bash
cd api
pytest tests/test_empty_hana_startup.py tests/test_hts_catalog_publish.py -v
```

`test_empty_hana_startup.py` covers the catalog lookup (login errors are not
read as "missing"), the empty-store startup without snapshot fallback, the
unchanged failure on a login error, and a sweep that every UI read route
answers without a 5xx on an empty workspace. `test_hts_catalog_publish.py`
covers validation, the full-set compile and the failed-refresh state.
