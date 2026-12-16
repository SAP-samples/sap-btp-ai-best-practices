# Textile Digital Product Passport

A readiness cockpit for textile Digital Product Passports (DPP). The application imports
product data exported from SAP S/4HANA and from a label supplier, stores it as a versioned
knowledge graph in SAP HANA Cloud, and shows for every product which DPP fields are complete,
which are missing and which sources disagree. Laboratory quality-report PDFs are read by an
LLM and add test evidence (fibre composition, chemical tests, colour fastness, physical tests)
to the products they name. An assistant answers questions about a product from the graph
evidence only.

The repository ships with an anonymized sample bundle: fictional brands, suppliers, values
and four synthetic laboratory reports. Identifiers still join across files, so the whole flow
works end to end.

## Architecture

| Part | Technology | Role |
|---|---|---|
| `ui/` | UI5 Web Components, Vite | Cockpit: portfolio readiness, product DPP, quality reports, export, field sources, LLM cost |
| `api/` | Python 3.12, FastAPI | Import, readiness, export, quality-report extraction, KG assistant |
| SAP HANA Cloud | Relational tables + Knowledge Graph (RDF / SPARQL) | `DPP_KG_*` tables (in `HANA_SCHEMA` when set) and named graphs under `KG_BASE_IRI`. The API creates the missing schema and tables on start |
| SAP Generative AI Hub (SAP AI Core) | OpenAI-compatible Responses API | Structured extraction of quality-report PDFs; tool-calling KG assistant |

Main concepts:

- **DPP data model.** A workbook with a `DPP_Data_Model` sheet defines the 96 DPP fields
  (`F001` to `F096`) and where each field comes from.
- **Sources.** The preferred source is the export sent to the label supplier (CSV + XLSX).
  The alternative source is a set of S/4HANA table and CDS-view exports (XLSX). Quality
  reports are a third source for test-based fields.
- **Evidence views.** Every field is shown from the label-supplier export, from the S/4HANA
  record, as a list of differences, or as the authoritative combined value. The authoritative
  source of each field is set on the Field Sources page.
- **Versioning.** Each import publishes an immutable release. Field history and the evidence
  behind each value stay queryable.

## Prerequisites

- Python 3.12 and Node.js 20.19 or later (required by Vite 7).
- An SAP HANA Cloud instance with the Knowledge Graph engine (triple store) enabled, and a
  database user with the `SPARQL QUERY` and `SPARQL UPDATE` system privileges that can create
  tables in its own schema, or create (or use) the schema named in `HANA_SCHEMA`.
- An SAP AI Core service instance (offering `aicore`) in Cloud Foundry for
  deployments, and (for local development) a service key for access to SAP
  Generative AI Hub, with deployments for the models named in `api/.env`
  (`DOCUMENT_PROCESSING_MODEL`) and in `api/app/agents/kg/config/agent.yaml` (KG
  assistant).
- For deployment: the Cloud Foundry CLI and a space in SAP BTP, Cloud Foundry environment.

## Local setup

1. Create a virtual environment and install the API dependencies:

   ```bash
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r api/requirements.txt
   ```

2. Create the API configuration and fill in your credentials:

   ```bash
   cp api/.env.example api/.env
   ```

   | Variable | Meaning |
   |---|---|
   | `AICORE_INSTANCE` | Name of the SAP AI Core service instance that `deploy.sh` binds the API to. Optional, default `aicore` |
   | `AICORE_RESOURCE_GROUP` | SAP AI Core resource group holding the model deployments (required both locally and for `deploy.sh`) |
   | `AICORE_AUTH_URL`, `AICORE_CLIENT_ID`, `AICORE_CLIENT_SECRET`, `AICORE_BASE_URL` | SAP AI Core service-key values for **local runs only** (`cf create-service-key` / `cf service-key` on the instance: `url`, `clientid`, `clientsecret`, `serviceurls.AI_API_URL`). In Cloud Foundry these come from the bound `aicore` service instance (`VCAP_SERVICES`). `invalid_client / Bad credentials` means the key was rotated or deleted: create a new one |
   | `HANA_ADDRESS`, `HANA_PORT`, `HANA_USER`, `HANA_PASSWORD`, `HANA_ENCRYPT` | SAP HANA Cloud connection |
| `HANA_SCHEMA` | Optional schema for the application tables, created on start if missing (for example `TEXTILE_DPP`). Empty = the `HANA_USER`'s own schema |
   | `API_KEY` | Shared secret. Every `/api/v1/*` call must send it in the `X-API-Key` header |
   | `ALLOWED_ORIGIN` | Origin of the UI (CORS), `http://localhost:5173` for local development |
   | `KG_BASE_IRI` | Base IRI of the named graphs, default `urn:dpp:kg:` |
   | `DOCUMENT_PROCESSING_MODEL` | Gen AI Hub model used to extract quality reports |
   | `KG_AGENT_PROVIDER`, `KG_AGENT_MODEL` (+ `_FALLBACK_`) | Optional override of the assistant model set in `api/app/agents/kg/config/agent.yaml` |
   | `DPP_UPLOAD_MAX_BYTES` | Maximum total size of one import upload (default 50 MiB) |
   | `QUALITY_REPORT_BATCH_SIZE`, `EXPORT_BATCH_WORKERS` | Parallelism of PDF extraction and batch export |
   | `LOG_USER_HASH_SALT` | Salt for hashing user ids in the stored LLM usage events |
   | `CLIENT_PROFILE_PATH` | Optional path to your own client profile (brand codes, economic operator, BOM plant). Default: `api/app/kg/client_profile.yaml`, which matches the sample data |

3. Create the UI configuration:

   ```bash
   cp ui/.env.example ui/.env
   ```

   Set `VITE_API_BASE_URL` to the API URL (`http://127.0.0.1:8000/` locally) and
   `VITE_API_KEY` to the same value as `API_KEY` in `api/.env`.

4. Install the UI dependencies:

   ```bash
   cd ui && npm install
   ```

## Run locally

Start the API (it creates the `DPP_KG_*` tables in HANA on its first start):

```bash
PYTHONPATH=api .venv/bin/python -m uvicorn app.main:app --reload
```

Start the UI in a second terminal:

```bash
cd ui && npm run dev
```

Open [http://localhost:5173](http://localhost:5173) for the cockpit and
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the OpenAPI UI.

## Load the sample data

The knowledge graph is empty after the first start. Load the sample bundle with the CLI, in
this order:

```bash
# Optional: check that every file of the bundle decodes. No HANA writes.
PYTHONPATH=api .venv/bin/python -m app.cli dry-run \
  --source-root "data/3.1 SAMPLE DATA"

# 1. Import the export bundle (data model workbook + preferred + alternative files).
PYTHONPATH=api .venv/bin/python -m app.cli import \
  --source-root "data/3.1 SAMPLE DATA"

# 2. Attach the laboratory quality reports, one PDF at a time (LLM extraction, 1-2 min each).
for f in "data/3.1 SAMPLE DATA/10_QualityTestData/"*.pdf; do
  PYTHONPATH=api .venv/bin/python -m app.cli ingest-quality --pdf "$f"
done
```

The first import can take several minutes while it loads the provenance graph; the CLI shows
its progress. If it is interrupted, run the same command again: it resumes the interrupted
job. The CLI quality ingestion activates each report directly. In the UI, an extracted report
waits for a reviewer to confirm it.

The four sample reports cover these cases:

| Report | Material ids | Result |
|---|---|---|
| `QR-2026-0001` | one 13-digit model | Fibre composition outside tolerance |
| `QR-2026-0002` | two 8-digit articles | All tests passed. One report linked to two products |
| `QR-2026-0003` | one 8-digit article | Banned azo arylamine above the limit |
| `QR-2026-0004` | one 8-digit article | Shell and lining tested separately, all passed |

To replace the loaded data, reset the graph and load again:

```bash
# Inventory only: rows per table and the named graphs. Deletes nothing.
PYTHONPATH=api .venv/bin/python -m app.cli reset-kg

# Drop every named graph under KG_BASE_IRI and empty the data tables.
PYTHONPATH=api .venv/bin/python -m app.cli reset-kg --confirm
```

The reset keeps the Field Sources settings. It only finds graphs under the current
`KG_BASE_IRI`, so run it before you change that value. Restart a running API after a reload,
because it caches graph reads in memory.

## Use the cockpit

1. **Portfolio.** See the DPP readiness of all products: products blocked by critical gaps,
   other gaps and variant gaps, by supplier and category. Search by model, supplier or
   category, and pick the evidence view.
2. **Product DPP.** Open a product to see its critical checklist and every field with its
   value per source, its status and its history. Switch between the model and one variant.
   Ask the assistant in the side panel about the product; its answers cite graph evidence.
3. **Quality Reports.** Upload lab-report PDFs. The LLM extracts them into a draft; review and
   correct the draft, then confirm it to link the report to the products it names. Confirmed
   reports update the quality fields of those products.
4. **Field Sources.** Set for each field whether it is critical, what an empty value means
   (gap or not applicable), and which source is authoritative (S/4HANA, label supplier or
   quality report).
5. **Export DPP.** Preview and download the DPP of one product as JSON, or export many
   products in one batch, with or without missing fields and the governance envelope.
6. **Estimated LLM Cost.** Follow the token usage and estimated cost of extraction and
   assistant calls by operation, by product and over time.

## API

All `/api/v1/*` routes require the `X-API-Key` header. The OpenAPI UI at `/docs` lists every
request and response model.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/health` | Process liveness (no API key) |
| `GET` | `/api/ready` | HANA, active-release and LLM readiness (no API key) |
| `POST` | `/api/v1/imports` | Upload an export bundle and start an asynchronous import |
| `GET` | `/api/v1/imports/{import_id}` | Import progress, counts, result and diagnostics |
| `GET` | `/api/v1/products`, `/api/v1/products/resolve` | List products; resolve a material id to a model or variant |
| `GET` | `/api/v1/portfolio/readiness` | Readiness of all products |
| `GET` | `/api/v1/dpp/{model_id}` | 96-field DPP projection of a model or variant |
| `GET` | `/api/v1/dpp/{model_id}/fields` | Field list with status per source |
| `GET` | `/api/v1/dpp/{model_id}/fields/{field_id}/history` | Field revisions and assertion evidence |
| `GET` | `/api/v1/dpp/{model_id}/readiness`, `/readiness-comparison` | Readiness of one product, per view or compared |
| `GET` | `/api/v1/dpp/{model_id}/related` | Products that share approved graph dimensions |
| `GET` | `/api/v1/dpp/{model_id}/quality-reports` | Quality reports linked to a product |
| `GET` | `/api/v1/dpp/{model_id}/export` | DPP export of one product as JSON |
| `POST` | `/api/v1/dpp/export-batch` | Start a batch export; poll `GET /api/v1/dpp/export-batch/{job_id}` and download from `.../download` |
| `POST` | `/api/v1/quality-reports` | Upload quality-report PDFs for extraction |
| `GET`, `PATCH` | `/api/v1/quality-reports/{job_id}`, `/draft` | Job status; read and correct the extracted draft |
| `POST` | `/api/v1/quality-reports/{job_id}/confirm`, `/reject` | Confirm (link and activate) or reject a draft |
| `GET` | `/api/v1/quality-reports/by-number/{report_number}` (+ `/observations`) | Confirmed report overview and its test observations |
| `GET` | `/api/v1/settings/field-authority` | Field Sources settings of every field |
| `PUT` | `/api/v1/settings/field-authority`, `/field-criticality`, `/field-not-applicable` | Change the authoritative source, criticality or empty-value meaning of fields |
| `GET`, `DELETE` | `/api/v1/usage/summary`, `/by-operation`, `/by-product`, `/timeseries`; `/api/v1/usage` | LLM usage and estimated cost |
| `POST` | `/api/v1/kg-agent/invocations` | Ask the evidence-grounded assistant |
| `DELETE` | `/api/v1/kg-agent/contexts/{context_id}` | Clear one assistant conversation |

The API has no free SPARQL or graph-write endpoint. Import callers upload file bytes; the
server never opens a file path sent by a client. Callers cannot change the model or its
reasoning settings.

### curl examples

Start the API, then set these shell variables. The model and variant ids exist in the sample
data.

```bash
export API_BASE_URL="http://127.0.0.1:8000"
export API_KEY="the API_KEY value from api/.env"
export SOURCE_ROOT="$(pwd)/data/3.1 SAMPLE DATA"
export CONTRACT_FILE="$(ls "${SOURCE_ROOT}"/*.xlsx)"
export MODEL_ID="3252815300420"
export VARIANT_ID="3252815300420005"
```

The examples format JSON with Python, so `jq` is not needed.

Check health and readiness (no API key):

```bash
curl -sS "${API_BASE_URL}/api/ready" | .venv/bin/python -m json.tool
```

Start an import over HTTP. This builds one multipart form with the data model workbook, the
preferred files and the alternative files:

```bash
IMPORT_FORM=(-F "contract_file=@${CONTRACT_FILE}")

for SOURCE_FILE in \
  "${SOURCE_ROOT}/3.1.2 Preferred source (SAP to label supplier)"/TRPO4_*.CSV \
  "${SOURCE_ROOT}/3.1.2 Preferred source (SAP to label supplier)"/*.xlsx; do
  IMPORT_FORM+=(-F "preferred_files=@${SOURCE_FILE}")
done

for SOURCE_FILE in \
  "${SOURCE_ROOT}/3.1.3 Alternative source (SAP tables and CDS views)"/*.xlsx; do
  IMPORT_FORM+=(-F "alternative_files=@${SOURCE_FILE}")
done

curl -sS -X POST -H "X-API-Key: ${API_KEY}" "${IMPORT_FORM[@]}" \
  "${API_BASE_URL}/api/v1/imports" | .venv/bin/python -m json.tool
```

The endpoint returns `400` for an invalid bundle, `413` above `DPP_UPLOAD_MAX_BYTES`, `422`
when a multipart group is missing and `409` while another import runs. Poll the returned
`import_id` until the status is `SUCCEEDED`, `NO_CHANGE`, `REJECTED` or `FAILED`:

```bash
export IMPORT_ID="the returned import_id"
curl -sS -H "X-API-Key: ${API_KEY}" \
  "${API_BASE_URL}/api/v1/imports/${IMPORT_ID}" | .venv/bin/python -m json.tool
```

Read the DPP of one variant (`view` is `current`, `printed_label` or `differences`; `as_of`
is an optional ISO-8601 timestamp):

```bash
curl -sS --get -H "X-API-Key: ${API_KEY}" \
  --data-urlencode "view=current" \
  --data-urlencode "variant_id=${VARIANT_ID}" \
  "${API_BASE_URL}/api/v1/dpp/${MODEL_ID}" | .venv/bin/python -m json.tool
```

Read the history of one field (`F014` as an example):

```bash
curl -sS --get -H "X-API-Key: ${API_KEY}" --data-urlencode "view=current" \
  "${API_BASE_URL}/api/v1/dpp/${MODEL_ID}/fields/F014/history" | .venv/bin/python -m json.tool
```

Ask the assistant about a product:

```bash
curl -sS -X POST -H "X-API-Key: ${API_KEY}" -H "Content-Type: application/json" \
  --data "{
    \"message\": \"What is the product name and country of origin?\",
    \"context_id\": null,
    \"subject\": {\"type\": \"model\", \"id\": \"${MODEL_ID}\"},
    \"evidence_view\": \"current\"
  }" \
  "${API_BASE_URL}/api/v1/kg-agent/invocations" | .venv/bin/python -m json.tool
```

For the sample data the answer names the product `Ulole-W, 420` and the country of origin
`BG`, and returns a `context_id` to continue the conversation plus the tool steps it ran. For a
variant question, set `subject.type` to `variant` and use `${VARIANT_ID}`.

## Deploy to SAP BTP, Cloud Foundry

Deployment is a manual step:

1. Fill `api/.env` as described in [Local setup](#local-setup). `deploy.sh` reads
   `AICORE_INSTANCE`, `AICORE_RESOURCE_GROUP` and the `HANA_*` values from `api/.env`; the AI Core
   client id, secret, and URLs come from the service binding on Cloud Foundry,
   not from `api/.env`.
2. In `manifest.yaml`, change the application names, the routes and the `ALLOWED_ORIGIN`,
   `API_BASE_URL`, `VITE_API_BASE_URL` and `VITE_APP_HOST` values to your landscape.
3. Make sure the target space has an SAP AI Core service instance (offering `aicore`)
   whose resource group holds the model deployments, and an SAP Cloud Logging instance
   named `Cloud Logging`. Set the AI Core instance name in `AICORE_INSTANCE` in
   `api/.env` (default `aicore`) or per run with `AICORE_INSTANCE=<name> ./deploy.sh`.
   The SAP AI SDK prefers the `AICORE_AUTH_URL`, `AICORE_CLIENT_ID`,
   `AICORE_CLIENT_SECRET` and `AICORE_BASE_URL` environment variables over the binding,
   so do not add them to `manifest.yaml`; `deploy.sh` removes them from the API app if an
   earlier deployment left them there.
4. Log in and deploy:

   ```bash
   cf login
   ```

   ```bash
   ./deploy.sh
   ```

`deploy.sh` generates a random `API_KEY` for the deployment, reads HANA credentials
and `AICORE_RESOURCE_GROUP` from `api/.env`, runs `cf push` for the API and UI
applications in `manifest.yaml` (binding `textile-dpp-api` to `AICORE_INSTANCE`),
unsets any legacy `AICORE_*` credential variables on the API app, binds it to
`Cloud Logging`, and restarts it. The API creates its HANA tables on its first start.
Then load the data as described in [Load the sample data](#load-the-sample-data), with
`api/.env` pointing to the same HANA instance.
