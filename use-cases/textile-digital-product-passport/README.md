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
| `approuter/` | SAP Application Router | Serves the built UI, signs users in through SAP BTP (XSUAA) and forwards `/api/*` with the user's token (private deployment); ticket guard and proxy credential in the public showcase |
| SAP HANA Cloud | Relational tables + Knowledge Graph (RDF / SPARQL) | `DPP_KG_*` tables (in the `schema` of the HANA binding when set) and named graphs under `KG_BASE_IRI`. The API creates the missing schema and tables on start |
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
  tables in its own schema, or create (or use) the schema named in the HANA binding.
- An SAP AI Core service instance (offering `aicore`) in Cloud Foundry, with
  deployments for the models named in `api/.env` (`DOCUMENT_PROCESSING_MODEL`) and in
  `api/app/agents/kg/config/agent.yaml` (KG assistant).
- The Cloud Foundry CLI and a space in SAP BTP, Cloud Foundry environment. All
  credentials (AI Core, HANA, XSUAA) come from service bindings, also for local runs.
- For the private deployment: the SAP BTP CLI (`btp`) to assign the Role Collection.

## Local setup

1. Create a virtual environment and install the API dependencies:

   ```bash
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r api/requirements.txt
   ```

2. Create the API configuration (non-secret settings only):

   ```bash
   cp api/.env.example api/.env
   ```

   | Variable | Meaning |
   |---|---|
   | `AICORE_INSTANCE` | Name of the SAP AI Core service instance that `deploy.sh` binds the API to. Optional, default `aicore` |
   | `AICORE_RESOURCE_GROUP` | SAP AI Core resource group holding the model deployments (required both locally and for `deploy.sh`) |
   | `AUTH_MODE` | `local` on a laptop: every request is the fixed user `local-developer` (refused with `APP_ENV=production`). The deployments set `xsuaa` or `public` |
   | `ALLOWED_ORIGIN` | Origin of the UI (CORS), `http://localhost:5173` for local development |
   | `KG_BASE_IRI` | Base IRI of the named graphs, default `urn:dpp:kg:` |
   | `DOCUMENT_PROCESSING_MODEL` | Gen AI Hub model used to extract quality reports |
   | `KG_AGENT_PROVIDER`, `KG_AGENT_MODEL` (+ `_FALLBACK_`) | Optional override of the assistant model set in `api/app/agents/kg/config/agent.yaml` |
   | `DPP_UPLOAD_MAX_BYTES` | Maximum total size of one import upload (default 50 MiB) |
   | `QUALITY_REPORT_BATCH_SIZE`, `EXPORT_BATCH_WORKERS` | Parallelism of PDF extraction and batch export |
   | `CLIENT_PROFILE_PATH` | Optional path to your own client profile (brand codes, economic operator, BOM plant). Default: `api/app/kg/client_profile.yaml`, which matches the sample data |

3. Write the local service bindings. The API reads AI Core and HANA credentials only from
   Cloud Foundry service bindings; on a laptop this command copies them into the
   gitignored `vcap-local.json` (mode 0600, never printed, never deployed):

   ```bash
   cf login
   .venv/bin/python scripts/setup_local_bindings.py local
   ```

   It needs the AI Core instance and the HANA user-provided service `textile-dpp-hana`
   in the targeted space (step 3 of [Deploy](#deploy-to-sap-btp-cloud-foundry) creates
   the HANA service). Run it again when AI Core calls log `invalid_client / Bad
   credentials` (rotated service key); `... setup_local_bindings.py status` shows the
   file's age.

4. Create the UI configuration:

   ```bash
   cp ui/.env.example ui/.env
   ```

   Set `VITE_API_BASE_URL` to the API URL (`http://127.0.0.1:8000/` locally). The UI
   holds no key or other credential.

5. Install the UI dependencies:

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

Every route except `GET /api/health` requires a signed-in user: in the private deployment
the Application Router forwards the user's XSUAA token, which the API validates;
locally `AUTH_MODE=local` signs every request in as
`local-developer`. The OpenAPI UI at `/docs` lists every request and response model (it is
off in the public showcase).

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/health` | Process liveness (no sign-in) |
| `GET` | `/api/me` | Signed-in user; also issues the CSRF token |
| `GET` | `/api/ready` | HANA, active-release and LLM readiness |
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

Start the API with `AUTH_MODE=local`, then set these shell variables. The model and variant ids exist in the sample
data.

```bash
export API_BASE_URL="http://127.0.0.1:8000"
export SOURCE_ROOT="$(pwd)/data/3.1 SAMPLE DATA"
export CONTRACT_FILE="$(ls "${SOURCE_ROOT}"/*.xlsx)"
export MODEL_ID="3252815300420"
export VARIANT_ID="3252815300420005"
```

The examples format JSON with Python, so `jq` is not needed.

Check readiness:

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

curl -sS -X POST "${IMPORT_FORM[@]}" \
  "${API_BASE_URL}/api/v1/imports" | .venv/bin/python -m json.tool
```

The endpoint returns `400` for an invalid bundle, `413` above `DPP_UPLOAD_MAX_BYTES`, `422`
when a multipart group is missing and `409` while another import runs. Poll the returned
`import_id` until the status is `SUCCEEDED`, `NO_CHANGE`, `REJECTED` or `FAILED`:

```bash
export IMPORT_ID="the returned import_id"
curl -sS "${API_BASE_URL}/api/v1/imports/${IMPORT_ID}" | .venv/bin/python -m json.tool
```

Read the DPP of one variant (`view` is `current`, `printed_label` or `differences`; `as_of`
is an optional ISO-8601 timestamp):

```bash
curl -sS --get \
  --data-urlencode "view=current" \
  --data-urlencode "variant_id=${VARIANT_ID}" \
  "${API_BASE_URL}/api/v1/dpp/${MODEL_ID}" | .venv/bin/python -m json.tool
```

Read the history of one field (`F014` as an example):

```bash
curl -sS --get --data-urlencode "view=current" \
  "${API_BASE_URL}/api/v1/dpp/${MODEL_ID}/fields/F014/history" | .venv/bin/python -m json.tool
```

Ask the assistant about a product:

```bash
curl -sS -X POST -H "Content-Type: application/json" \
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

Two deployments of the same code run side by side. Deployment is always a manual step:

| Command | Manifest | Apps | Sign-in |
|---|---|---|---|
| `./deploy.sh private` (default) | `manifest.yaml` | `textile-dpp-private` (UI, Application Router), `textile-dpp-private-api` | SAP BTP (XSUAA), Role Collection `textile-dpp_User` |
| `./deploy.sh public` | `manifest-public.yaml` | `textile-dpp`, `textile-dpp-api` | None: open showcase with ticket guard, proxy credential and API allowlist, full parity on the same HANA data |

1. Set `AICORE_INSTANCE` (default `aicore`) and `AICORE_RESOURCE_GROUP` in `api/.env`.
   `deploy.sh` reads only these two values from it; no secret is read, passed to
   `cf push` or set with `cf set-env`.
2. To use another landscape, change the app names, routes, `ALLOWED_ORIGIN`, the
   approuter `destinations` URL and `PUBLIC_UI_ORIGIN` in the manifests, the domain in
   `deploy.sh` and the redirect URI in `xs-security.json`.
3. The target space needs: the AI Core instance (offering `aicore`), an SAP Cloud
   Logging instance named `Cloud Logging`, and the HANA user-provided service
   `textile-dpp-hana`. Create the HANA service once from the old `HANA_*` values in
   `api/.env`:

   ```bash
   .venv/bin/python scripts/setup_local_bindings.py hana-ups --with-schema
   ```

   `deploy.sh` creates the rest itself: XSUAA (private), the proxy credential
   (public) and the usage-hash salt (both).
4. Log in and deploy:

   ```bash
   cf login
   ```

   ```bash
   ./deploy.sh private
   ```

5. Private: assign the Role Collection to each user, who signs in again afterwards:

   ```bash
   btp assign security/role-collection textile-dpp_User --to-user <user-email> --subaccount <subaccount-id>
   ```

6. Public (optional): `./deploy.sh public` asks you to type `public` to confirm. Stop
   the public apps after demos:

   ```bash
   cf stop textile-dpp-api && cf stop textile-dpp
   ```

`deploy.sh` checks the services of the chosen deployment, unsets credential variables
left by earlier deployments (`API_KEY`, `HANA_*`, `AICORE_*` client values,
`LOG_USER_HASH_SALT`, `VITE_API_KEY`), builds the UI into `approuter/resources` for
same-origin calls and runs `cf push --redact-env`. The API creates its HANA tables on
its first start. Then load the data as described in
[Load the sample data](#load-the-sample-data), with `vcap-local.json` pointing to the
same HANA instance.
