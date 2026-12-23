# Section 232 Agent

Trade compliance application for SAP BTP that helps teams determine the metal composition of industrial products, classify them under the U.S. Harmonized Tariff Schedule (HTS), and assess their eligibility under Section 232 steel and aluminum tariffs.

The system combines PDF-grounded document analysis, Material Master material data, and official HTS catalog data into an orchestrated classification pipeline. Users manage a product worklist backed by Material Master data, assign supporting product PDFs (technical drawings, spec sheets, certificates), and run single or batch classifications that produce metal composition breakdowns, HTS code recommendations, and Section 232 assessments.

## What the Application Does

### Products Worklist

The main screen lists read-only products sourced from the Material Master workbook. Users can filter by priority, business segment, product code, document status, and classification status. Selected Material Master items can be classified individually or in batch.

### Product Detail and Classification

Each product has a detail view showing its master data, uploaded PDF documents, and the latest classification result. From this screen users can:

- Upload and assign product PDFs (technical drawings, material certificates).
- Run text-only or document-assisted Material Master item-id classification to produce metal composition, HTS code, and Section 232 results.
- Review the full reasoning behind each classification step.

Classification supports two document modes:

- `text_only` uses Material Master item data and prepared gram columns without requiring PDFs.
- `with_documents` requires uploaded PDF assignments and uses those PDFs as additional HTS and evidence context.
- Product-code multipart prediction and user-created product APIs have been removed from the active runtime.

### Settings and Corpus Management

Administrators use the settings page to:

- Upload Section 232 source PDFs (Federal Register notices, BIS guidance) that feed the Section 232 eligibility reasoning.
- Review, publish, and maintain Section 232 rulesets derived from uploaded source PDFs.
- Upload HTS catalog CSV files from USITC to refresh the official tariff tree used during classification.
- Reset saved classification snapshots when needed.

## Classification Pipeline

When a product is classified, the backend runs a LangGraph workflow through four sequential phases.

### Phase 1 -- Signal Gathering

The active document signal step is:

| Agent | What it does |
| --- | --- |
| **Diagram Analysis** | Converts assigned PDFs to images, runs a full-page vision pass, and can trigger one targeted zoom-refinement round when tiny text blocks are blocking matched identifiers, explicit weight evidence, material standards, or alloy grades. The workflow extracts metal cues, gram-level composition, preliminary HTS hints, and whether the metal-share reading is exact or estimated, then derives the final composition directly from this PDF-backed output. |

### Phase 2 -- HTS Fact Profile

The system synthesizes a structured fact sheet from the Material Master item context, PDF-backed composition result, and diagram material cues. This includes an article summary, function summary, material profile, and a set of HTS heading hypotheses that guide the next phase.

### Phase 3 -- Legal Evidence

One HTS retrieval path is used:

| Agent | What it does |
| --- | --- |
| **HANA Tree Search** | Routes through the official HTS catalog stored in HANA using a three-stage LLM classifier: chapter selection, heading selection, and family (8-10 digit code) selection. |

### Phase 4 -- Trade Decision

The final step merges HTS candidates from the HANA tree search and diagram hints. Candidates are ranked by source reliability and confidence, then an LLM selects the best HTS code with full reasoning. The system also assesses Section 232 eligibility against the published Section 232 ruleset, then applies a deterministic last-layer exemption: if the combined steel, aluminum, and copper weight is below 15% of total item weight, the item is marked not subject. Exact PDF proof clears the item confidently, while estimate-based low-metal cases are marked not subject with an explicit human-review recommendation.

The complete response includes the metal composition breakdown, the ranked HTS classification with citations, the Section 232 assessment, all intermediate agent outputs, and a timing breakdown showing phase durations and critical path analysis.

## Data Architecture

The application persists six datasets in SAP HANA Cloud. Three are reference datasets loaded from source files; three are operational datasets written during normal application use.

### Reference Datasets

| HANA Table | Content | Source |
| --- | --- | --- |
| `METAL_COMPOSITION_SERVING` | Denormalized Material Master workbook data used for Material Master item lookup, Material Master-only disambiguation, and source context. The runtime consumes business fields directly and tolerates legacy `prepared__*` columns for backward compatibility. | Material Master workbook (`.xlsb` or `.xlsx`, sheet `Material Master`) uploaded on the Settings page. See [Material Master workbook format](#material-master-workbook-format). |
| `HTS_2026_CATALOG` | Structured HTS hierarchy: codes, chapters, headings, families, descriptions, duty rates, and search text. Used by the HANA tree search agent during classification. | HTS chapter CSVs (`chapterNN.csv`) downloaded from the USITC Harmonized Tariff Schedule site and uploaded on the Settings page. |
| `HTS_2026_CODE_MAP` | Legacy-to-current HTS code mappings. Used to validate and normalize historical codes during tree search. | `hts_code_map.csv` uploaded on the Settings page (optional). |

Reference datasets are loaded through the Settings page or with the scripts `api/scripts/refresh_metal_composition_hana.py` and `api/scripts/refresh_hts_hana_catalog.py`, which read a local workbook and CSV folder (`METAL_COMPOSITION_WORKBOOK_PATH`, `METAL_COMPOSITION_HTS_CATALOG_DIR` in `api/.env`).

### Starting on an empty HANA workspace

The repository contains no product data. On the first start against an empty HANA schema the API creates its operational tables, starts with an empty product list, and keeps the Settings page available. Load the data in this order:

1. Material Master workbook (Settings page, or `api/scripts/refresh_metal_composition_hana.py`).
2. HTS chapter CSVs from USITC (Settings page, or `api/scripts/refresh_hts_hana_catalog.py`).
3. Section 232 source PDFs (Federal Register notices, BIS guidance): upload, review the draft rules, publish the ruleset.

Details, including the HANA user-provided service with a schema (`hana-ups --with-schema`), are in `docs/hana-fresh-start.md`.

### Material Master workbook format

Provide your own `.xlsb` or `.xlsx` workbook with a sheet named `Material Master` (change the name with `METAL_COMPOSITION_SHEET_NAME`). Each row is one product. Column names must match exactly:

| Column | Required | Use |
| --- | --- | --- |
| `Product code` | yes | Product identifier, used for lookup and search |
| `PN Revised/ Standardized`, `Part description`, `New Part Description` | no | Part number and descriptions passed to the classifier |
| `Site`, `Business Segment`, `Priority`, `Priority.1` | no | Worklist filters and context |
| `Material Content Method`, `MaterialIdentified`, `Total Weight (Gram)` | no | Material context and total weight |
| `Date Started`, `Date Completed` | no | Dates shown with the item |
| `Material Content Status` | no | When present, only rows with the value `Complete` are loaded |
| `Aluminum  - Gram`, `Copper - Gram`, `Cast Iron - Gram` | no | Known metal weights in grams (empty means 0) |
| `Electrical Steel - Grams`, `Cold-Rolled Coil Steel -Grams`, `Hot-Rolled Coil Steel - Grams`, `Stainless Steel 304 - Grams`, `Stainless Steel 316 - Grams`, `Stainless Steel Bar - Grams`, `Duplex Steel - Grams`, `Cast Steel - Gram` | no | Steel weights by type; their sum is the steel total |

Item ids are `mm:<row number>`. HTS chapter CSVs must have the USITC export columns `HTS Number`, `Indent`, `Description`, `Unit of Quantity`, `General Rate of Duty`, `Special Rate of Duty`, `Column 2 Rate of Duty`, `Quota Quantity` and `Additional Duties`.

### Operational Datasets

| HANA Table | Content | Written When |
| --- | --- | --- |
| `METAL_COMPOSITION_SECTION232_SOURCES` plus ruleset tables | Uploaded Section 232 PDF corpus, extracted text, draft review rows, published rulesets, and runtime rules. | When administrators upload source PDFs, review draft candidates, and publish a ruleset. |
| `METAL_COMPOSITION_UI_DOCUMENT_ASSIGNMENTS` | Saved per-item PDF assignments with revision history. Append-only. | When users save document assignments or upload PDFs for a product. |
| `METAL_COMPOSITION_UI_CLASSIFICATION_HISTORY` | Full classification payloads, agent outputs, timing, status, and timestamps. Append-only. | After each single-item or batch classification completes. |

After API startup, most request paths use the in-memory serving store loaded from HANA rather than live per-request HANA queries. The Section 232 source corpus and classification history are queried on demand.

## Current implementation state (`api/` and `ui/`)

`api/` runtime:

- `app/main.py`: FastAPI entrypoint, CORS setup, security headers, write audit logging, startup/shutdown behavior, and background classification worker configuration.
- `app/security.py`: user authentication (`require_user`): XSUAA JWT validation with `sap-xssec`, `AUTH_MODE` (`xsuaa`, `local`, `public`). See `docs/user-authentication.md`.
- `app/integrations/`: service binding loader (AI Core, HANA, XSUAA from `VCAP_SERVICES`) and the shared Gen AI Hub client. See `docs/service-bindings.md`.
- `app/routers/metal_composition.py`: Main application API under `/api/metal-composition` (items, document upload/assignment, predictions/classification, job status, reports, Section 232 workflow, settings, and HTS catalog source management).
- `app/routers/metal_composition_admin.py`: Admin setup endpoint under `/api/metal-composition/admin` used to refresh Material Master data in HANA (`/material-master/refresh-hana`).
- `app/services/metal_composition/`: Service layer, orchestration, workflow nodes, HANA integration, item/job management, settings, reporting, and persistence helpers.
- `app/models/`: Pydantic request/response models for all major endpoints.
- `app/utils/`: Shared utility modules (HANA helpers, shared LangGraph utilities).
- `scripts/`: Operational refresh tooling for HANA tables and CAD scan helpers.
- `tests/`: API and workflow unit tests covering model validation, service behavior, and router paths.

`ui/` runtime:

- `src/main.js`: UI bootstrap and page router initialization.
- `src/services/api.js`: API client: no credentials in the browser, approuter CSRF tokens (private) or single-use tickets (public), 401 session-expiry events, JSON/form request support, and classification job polling.
- `src/modules/`: Router and navigation modules.
- `src/pages/`: Active pages:
  - `products/` (worklist + filtering + bulk actions)
  - `product-detail/` (item details, document assignment, per-item results)
  - `settings/` (Material Master refresh, HTS catalog upload/reset, source corpus upload workflow)
  - `section-232-review/` (Section 232 draft and published ruleset review)
- `src/routes.js`: Route map used by the SPA.
- `vite.config.js`: Preview host allowance (`VITE_APP_HOST`).

## Architecture

```
ui/          Vite + UI5 Web Components frontend (products, product detail, settings)
api/         FastAPI backend
  app/
    routers/           HTTP endpoints
    services/
      metal_composition/
        service.py     Business logic (item management, classification dispatch)
        workflow/       LangGraph pipeline (orchestrator + step modules)
        config.py      Frozen-dataclass settings from env vars
        serving_store.py   Material Master data loading and in-memory store
        hts_catalog.py     HTS catalog loading and resolver
        section_232_sources.py   Section 232 corpus management
        ui_state.py    HANA-backed UI state (assignments, jobs, ownership, history)
        documents.py   Document discovery and upload management
    utils/             HANA connection, security, shared helpers
  scripts/             Data refresh scripts for HANA tables
  tests/               pytest test suite
approuter/   SAP Application Router (sign-in, CSRF, public showcase guard)
joule_agent/ Joule capability (scenarios and functions calling the API)
scripts/     setup_local_bindings.py (vcap-local.json, HANA user-provided service)
tests/       Tests for deploy.sh and the deployment configuration
docs/        Authentication, service binding, public access and hardening guides
```

## Local Setup

Create local environment files before starting either service:

```bash
cp api/.env.example api/.env
cp ui/.env.example ui/.env
```

No secret goes into these files. Credentials come from Cloud Foundry service
bindings; for local development generate the gitignored `vcap-local.json`
from service keys (see `docs/service-bindings.md`):

```bash
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
python scripts/setup_local_bindings.py local
```

- `api/.env`: non-secret settings only, with `AUTH_MODE=local` (fixed user `local-developer`, no sign-in on a laptop).
- `ui/.env`: `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`).

Optional diagram zoom refinement settings in `api/.env`:

- `METAL_COMPOSITION_DIAGRAM_ZOOM_ENABLED=true` enables the second-pass zoom workflow.
- `METAL_COMPOSITION_DIAGRAM_ZOOM_MAX_REQUESTS=6` caps executed zoom regions per analysis.
- `METAL_COMPOSITION_DIAGRAM_ZOOM_RENDER_DPI=600` controls PDF crop rerender resolution.
- `METAL_COMPOSITION_DIAGRAM_ZOOM_PADDING_RATIO=0.03` expands each requested crop before rendering.
- `METAL_COMPOSITION_DIAGRAM_ZOOM_IMAGE_MAX_DIMENSION=4096` bounds processed zoom image dimensions.
- `METAL_COMPOSITION_DIAGRAM_ZOOM_IMAGE_MAX_BYTES=2097152` bounds processed zoom image payload size.

Zoom traces are stored only in the classification payload under `agent_outputs.diagram.zoom_diagnostics` and the diagram timing details. External API contracts stay unchanged.

## Running Locally

Backend (`api/`):

```bash
cd api
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export PORT=8000
uvicorn app.main:app --reload --host 0.0.0.0 --port "${PORT}"
```

Frontend:

```bash
cd ui
npm install
npm run dev -- --host 0.0.0.0 --port 5173
```

Useful local endpoints:

- API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- UI dev server: [http://127.0.0.1:5173](http://127.0.0.1:5173)

## How to use the application

1. Start the API with `AUTH_MODE=local` in `api/.env`.
2. Open the UI at `http://127.0.0.1:5173`.
3. On **Settings**, upload/refresh:
   - Material Master source via HANA refresh.
   - HTS CSV source files.
   - Section 232 source PDFs.
4. Open **Products**, filter and select items to classify.
5. For document-assisted classification, upload PDF(s) on the item detail screen before running classification.
6. Run:
   - single-item prediction/classification (`Predict`/`Classify`) or
   - batch prediction/classification from the products list.
7. Use the job status/polling path to monitor completion, then open item detail to review:
   - metal composition result,
   - HTS recommendation and evidence,
   - Section 232 outcome.
8. Optional: export PDF report and check review workflows for draft/published Section 232 candidates in the settings/review section.

Minimal API examples:

```bash
# Local API started with AUTH_MODE=local (no token needed on a laptop).
export API_BASE="http://127.0.0.1:8000/api/metal-composition"

curl -s "$API_BASE/items?limit=20"

curl -s -X POST "$API_BASE/items/predict" \
  -H "Content-Type: application/json" \
  -d '{"item_id":"mm:1001","document_mode":"text_only"}'

curl -s "$API_BASE/classification-jobs/<job_id>"
```

## Verification

Backend test suite:

```bash
cd api
pytest -q
```

Frontend tests and production build:

```bash
cd ui
node --test tests/
npm run build
```

Application Router and deployment configuration tests:

```bash
cd approuter && node --test tests/
python -m pytest tests -q   # from the repo root
```

## Security

The application was hardened after a security review. The safeguards are
documented in:

- `docs/user-authentication.md`: sign-in, role, CSRF, local mode, Joule destination
- `docs/service-bindings.md`: credentials from Cloud Foundry service bindings
- `docs/public-access.md`: the public showcase and its protections
- `docs/data-integrity.md`: validation, atomic writes and concurrency safeguards
- `docs/input-output-hardening.md`: prompt injection, error messages, paths, Joule

Python dependencies are pinned. Edit `api/requirements.in` and regenerate
`api/requirements.txt` with the `uv pip compile` command written at the top of
`requirements.in`. The npm lockfiles (`ui/`, `approuter/`) are committed.

## Deployment

Two deployments are selected with `./deploy.sh [private|public]` (you run it; nothing is deployed automatically):

| Deployment | Manifest | Apps | Sign-in |
|---|---|---|---|
| private (default) | `manifest.yaml` | `section-232-agent-private-api`, `section-232-agent-private-ui` | SAP BTP (XSUAA), Role Collection `section-232-agent_User` |
| public | `manifest-public.yaml` | `section-232-agent-api`, `section-232-agent-ui` | none (showcase; ticket guard, proxy credential, API allowlist) |

```bash
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
python scripts/setup_local_bindings.py hana-ups   # once: HANA user-provided service
./deploy.sh private
./deploy.sh public
```

The UI app of each deployment is an SAP Application Router (`approuter/`) serving
the built UI and forwarding `/api/*` to the API. See `docs/user-authentication.md`,
`docs/service-bindings.md` and `docs/public-access.md`.
