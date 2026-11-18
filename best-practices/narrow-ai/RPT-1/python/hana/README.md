# SAP RPT from SAP HANA Cloud SQL (Python)

SAP HANA Cloud can call a tabular SAP RPT model on SAP AI Core directly from SQL, with the built-in procedure `AI_TABULAR_PREDICTION`. You pass a table of rows with known answers (context) and a table of rows to predict; the procedure sends both to your RPT deployment and returns the predictions as a table. No application code or data export is needed.

This folder contains:

| File | What it does |
|---|---|
| `setup_rpt_remote_source.py` | One-time setup: connects SAP HANA Cloud to your RPT deployment (PSE, remote source, check, grant) |
| `setup_rpt_remote_source.sql` | The same setup as plain SQL with placeholders, for the SQL console |
| `01_RPT-1.6_AI_TABULAR_PREDICTION.ipynb` | Holdout test: stores 2,500 employees in one table, predicts `SALARY` and `FLIGHT_RISK` for 500 of them from SQL, and scores the results |

The notebook uses the same data and split as [`../rest/01_RPT-1.6_predict.ipynb`](../rest/README.md), so the SQL path and the REST path can be compared on identical rows.

Scope: tabular classification and regression. The procedure exposes target columns and task types only; `top_k`, explanations, regression confidence intervals and `context_mode` need the [REST](../rest/README.md) or SDK path.

## Key terms

| Word | Meaning |
|---|---|
| context rows | rows where the answer is known; they are sent with the request so the model can learn from them |
| rows to predict | rows where the answer is missing; the target columns are left out |
| remote source | a named connection from SAP HANA Cloud to an external system; here, to one RPT deployment on SAP AI Core |
| PSE | Personal Security Environment: a certificate store in SAP HANA Cloud; it holds the client certificate that authenticates to SAP AI Core |
| X.509 service key | an SAP AI Core service key that contains a client certificate and private key instead of a client secret |
| holdout | rows whose answers we know but hide from the model, so its answers can be checked |
| baseline | a simple rule the model must beat to be useful, for example "always guess the median" |

## Files

```
hana/
  01_RPT-1.6_AI_TABULAR_PREDICTION.ipynb   holdout test from SQL: one table, table-variable inputs, scoring
  setup_rpt_remote_source.py               setup CLI: PSE, remote source, CHECK_REMOTE_SOURCE, grants, optional test call
  setup_rpt_remote_source.sql              the same setup as plain SQL with placeholders
  rpt_hana/config.py                       service key, HANA settings and option validation
  rpt_hana/sql_builder.py                  every SQL statement of the setup and of the prediction call
  rpt_hana/hana_client.py                  HANA connection (hdbcli), existence checks, batch insert
  rpt_hana/steps.py                        setup steps with progress bar and report
  rpt_hana/test_tables.py                  split column, column types, table upload
  rpt_hana/evaluation.py                   AI_TABULAR_PREDICTION call, result pivot, metrics
  tests/test_hana_offline.py               offline checks of rpt_hana (no database, no network)
  ../rest/data/employee_sample.csv         2,500-row sample of the SAP HANA ML Challenge employee data (shared with rest/)
  requirements.txt, .env.example
```

## Prerequisites

1. **An RPT deployment on SAP AI Core**: scenario `foundation-models`, executable `aicore-sap`, model `sap-rpt-1.6` or `sap-rpt-1.6-large`. Note its deployment ID: SAP AI Launchpad > ML Operations > Deployments, or `GET {AI_API_URL}/v2/lm/deployments` with the `AI-Resource-Group` header.

2. **An SAP AI Core service key with an X.509 certificate.** The remote source adapter (`sapgenaihub`) accepts only certificate credentials, so the usual client-secret key does not work. Create an additional key on the same SAP AI Core instance (SAP BTP cockpit > Instances and Subscriptions > your instance > Create Service Key) with these parameters:

   ```json
   {"xsuaa": {"credential-type": "x509", "x509": {"key-length": 2048, "validity": 1, "validity-type": "MONTHS"}}}
   ```

   Without the `x509` block the certificate is valid for 7 days. Save the key as JSON in this folder with `key` and `.json` in the name (for example `aicore_x509_key.json`), so `.gitignore` keeps it out of git. It contains a private key.

3. **SAP HANA Cloud connection** in a `.env` file in this folder (copy `.env.example`): `HANA_ADDRESS` (SQL endpoint without port), `HANA_PORT` (443), `HANA_USER`, `HANA_PASSWORD`. The user needs the `CREATE REMOTE SOURCE` system privilege and must be allowed to create PSEs; the setup was tested with the instance administrator user.

4. Python 3.10+.

## Install and run

```bash
cd best-practices/narrow-ai/RPT-1/python/hana
```

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
cp .env.example .env
```
Add to `.env` your AI Core Credentials

```bash
pip install -r requirements.txt jupyter
```

Print the SQL the setup would run, with your values and the private key redacted (no connection):

```bash
python setup_rpt_remote_source.py --service-key aicore_x509_key.json --deployment-id <deployment ID> --dry-run
```

Run the setup (reads local `.env` automatically):

```bash
python setup_rpt_remote_source.py --service-key aicore_x509_key.json --deployment-id <deployment ID>
```

Then run the notebook top to bottom:

```bash
jupyter notebook 01_RPT-1.6_AI_TABULAR_PREDICTION.ipynb
```

Useful setup options:

| Option | Effect |
|---|---|
| `--grant-to <user or role>` | Grants `EXECUTE` on the remote source (repeatable) |
| `--remote-source-name <name>` | Name of the remote source (default `RPT_REMOTE_SOURCE`); use one name per model |
| `--replace` | Drops and recreates an existing remote source, for example to point it to another deployment |
| `--resource-group <name>` | SAP AI Core resource group of the deployment (default `default`) |
| `--root-cert <file.pem>`, `--hana-ml-root-certs` | Adds public root certificates to the PSE; only needed if the connection fails with a TLS error |
| `--skip-setup --test-context-table ... --test-predict-table ... --test-id-column ...` | Only runs a test call of `AI_TABULAR_PREDICTION` on two of your tables |

## What the setup runs in SAP HANA Cloud

`setup_rpt_remote_source.py` sends the statements below, in this order. `setup_rpt_remote_source.sql` contains the same statements with placeholders, if you prefer to run them by hand in the SQL console; `--dry-run` prints them with your values.

**1. Create the certificate store** (skipped when it already exists):

```sql
CREATE PSE RPT_PSE;
```

**2. Store the client certificate of the X.509 service key in it.** The private key (`key`) comes first, then the certificate (`certificate`), with real line breaks. This statement runs on every setup run, so a new key after certificate rotation is picked up:

```sql
ALTER PSE RPT_PSE SET OWN CERTIFICATE '
-----BEGIN RSA PRIVATE KEY-----
...
-----END RSA PRIVATE KEY-----
-----BEGIN CERTIFICATE-----
...
-----END CERTIFICATE-----
';
```

**3. Optional: add public root certificates** (only with `--root-cert` or `--hana-ml-root-certs`; not needed in the tested landscape):

```sql
CREATE CERTIFICATE RPT_ROOT_<NAME> FROM '<PEM content>';
ALTER PSE RPT_PSE ADD CERTIFICATE RPT_ROOT_<NAME>;
```

**4. Optional: remove an existing remote source** (only with `--replace`). `CASCADE` also removes its grants:

```sql
DROP REMOTE SOURCE RPT_REMOTE_SOURCE CASCADE;
```

**5. Create the remote source that points to one RPT deployment:**

```sql
CREATE REMOTE SOURCE RPT_REMOTE_SOURCE ADAPTER "sapgenaihub" CONFIGURATION
    'aiApiUrl=<serviceurls.AI_API_URL>;
     authUrl=<certurl>;
     resourceGroup=<resource group>;
     deploymentId=<deployment ID>;
     clientId=<clientid>'
WITH CREDENTIAL TYPE 'X509' PSE RPT_PSE;
```

| Value | From |
|---|---|
| `aiApiUrl` | `serviceurls.AI_API_URL` of the service key |
| `authUrl` | `certurl` of the service key (the certificate login URL, not `url`) |
| `resourceGroup` | `--resource-group`, default `default` |
| `deploymentId` | `--deployment-id`: this value decides which model answers |
| `clientId` | `clientid` of the service key |

The remote source holds no secret; authentication uses the certificate in the PSE.

**6. Check the connection.** `CREATE REMOTE SOURCE` does not validate anything; this call does:

```sql
CALL CHECK_REMOTE_SOURCE('RPT_REMOTE_SOURCE');
```

**7. Allow other users or roles to use it** (only with `--grant-to`):

```sql
GRANT EXECUTE ON REMOTE SOURCE RPT_REMOTE_SOURCE TO <user_or_role>;
```

**The prediction call sent by the notebook.** All rows are in one table, `RPT_BP_EXAMPLE`, with a `SPLIT` column (`CONTEXT` / `QUERY`). The two inputs are selected at call time as table variables, so no extra tables are created; the rows to predict leave out the target columns, so the real answers are never sent:

```sql
DO BEGIN
  lt_context = SELECT "EMPLOYEE_ID", "AGE", ..., "SALARY", "FLIGHT_RISK"
               FROM "<SCHEMA>"."RPT_BP_EXAMPLE" WHERE "SPLIT" = 'CONTEXT';
  lt_predict = SELECT "EMPLOYEE_ID", "AGE", ...
               FROM "<SCHEMA>"."RPT_BP_EXAMPLE" WHERE "SPLIT" = 'QUERY';
  CALL AI_TABULAR_PREDICTION(
    REMOTE_SOURCE_SCHEMA_NAME => NULL,
    REMOTE_SOURCE_NAME        => 'RPT_REMOTE_SOURCE',
    CONTEXT_TABLE             => :lt_context,
    PREDICT_TABLE             => :lt_predict,
    ID_COLUMN_NAME            => 'EMPLOYEE_ID',
    CONFIGURATION             => '{"target_columns": [{"name": "SALARY", "task_type": "regression"},
                                                      {"name": "FLIGHT_RISK", "task_type": "classification"}]}',
    PREDICT_RESULTS           => lt_results
  );
  SELECT * FROM :lt_results;
END;
```

The result has one row per predicted value: `ID`, `COLUMN_NAME`, `PREDICTED_VALUE` (always text) and `CONFIDENCE` (empty for regression). If table variables are rejected in your landscape, the notebook falls back to two local temporary tables (`#RPT_BP_EXAMPLE_CONTEXT`, `#RPT_BP_EXAMPLE_PREDICT`) that are dropped right after the call.

## Choosing or changing the model

`AI_TABULAR_PREDICTION` has no model parameter. The model is fixed by the `deploymentId` stored in the remote source: **one remote source = one deployment = one model**. To use another model, point a remote source to that model's deployment.

**One remote source per model** (recommended, for example to compare `sap-rpt-1.6` with `sap-rpt-1.6-large`). Run the setup once per deployment with a different name; both remote sources share the same PSE and service key:

```bash
python setup_rpt_remote_source.py --service-key aicore_x509_key.json --deployment-id <sap-rpt-1.6 deployment ID>
```

```bash
python setup_rpt_remote_source.py --service-key aicore_x509_key.json --deployment-id <sap-rpt-1.6-large deployment ID> --remote-source-name RPT_REMOTE_SOURCE_LARGE
```

Then choose the model per call: `REMOTE_SOURCE = "RPT_REMOTE_SOURCE_LARGE"` in the notebook settings, or `REMOTE_SOURCE_NAME => 'RPT_REMOTE_SOURCE_LARGE'` in SQL.

**Re-point the existing remote source** to another deployment:

```bash
python setup_rpt_remote_source.py --service-key aicore_x509_key.json --deployment-id <other deployment ID> --replace --grant-to <user_or_role>
```

`--replace` drops and recreates the remote source; repeat `--grant-to`, because the drop also removes the grants.

Notes:

- Deployment IDs belong to one SAP AI Core instance and resource group; look them up in your own landscape (see Prerequisites).
- `sap-rpt-1.6-large` accepts much more context (up to 65,536 rows instead of 2,048), but `context_mode = "deep"` cannot be set through the procedure.
- Tested through the procedure: `sap-rpt-1.6`. SAP Help lists RPT-1 and RPT-1.5 deployments for `AI_TABULAR_PREDICTION`; both retire on 2026-12-31. `sap-rpt-1.6-large` has not been tested through the procedure yet.

## Notebook 01: holdout test from SQL

**What:** store `../rest/data/employee_sample.csv` in `RPT_BP_EXAMPLE` (the first 500 employees marked `QUERY`, the other 2,000 `CONTEXT`), predict `SALARY` (regression) and `FLIGHT_RISK` (`Yes`/`No`, classification) for the 500, and compare with the real answers.

**Steps:** settings, load and split, connect, upload (column types inferred from the data, so `SALARY` is numeric; IDs prefixed `emp-` so they stay text), prediction call (prints the input mode that worked and the exact SQL), one row per employee next to the real answer, metrics, clean-up (dropping the table is off by default).

**Results of the committed run** (`sap-rpt-1.6`, table variables accepted, 1,000 predictions for 500 employees in one call):

| Target | Metric | Model | Baseline |
|---|---|---|---|
| `SALARY` | mean absolute error | about 8,200 | 18,248 (always the context median) |
| `FLIGHT_RISK` | accuracy | 91.6% | 90.4% (always `No`) |
| `FLIGHT_RISK` | real `Yes` among the 50 ranked most likely `Yes` | 42% | 9.6% (random pick) |

These match the REST run of notebook 01 on the same rows (salary error about 8,200, 42% in the top 50). The procedure returns only the confidence of the predicted class, so the "most likely `Yes`" ranking uses the confidence when `Yes` is predicted and 1 − confidence otherwise.

## How to test

Offline checks (no database, no network):

```bash
python tests/test_hana_offline.py
```

Live end-to-end check (needs the setup above; calls your RPT deployment and costs inference):

```bash
jupyter nbconvert --to notebook --execute --inplace 01_RPT-1.6_AI_TABULAR_PREDICTION.ipynb
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `This service key uses a client secret` | The key has no certificate. Create an X.509 key (Prerequisites, step 2). |
| `Missing environment variables: HANA_ADDRESS, ...` | No `.env` in this folder or the current folder; copy `.env.example` or pass `--env-file`. |
| `Connection error: ... Connection refused` / authentication failed | Wrong `HANA_ADDRESS`, port or credentials. Use the SQL endpoint from SAP HANA Cloud Central, port 443. |
| `CHECK_REMOTE_SOURCE` or the prediction call fails with a TLS / certificate error | Re-run the setup with `--hana-ml-root-certs` (needs `hana-ml`) or `--root-cert <file.pem>`. |
| Errors after some days or weeks | The X.509 certificate expired (7 days by default). Create a new key and re-run the setup; the PSE certificate is replaced. |
| `insufficient privilege` on `CREATE REMOTE SOURCE` or `CREATE PSE` | The HANA user lacks the privileges; ask the instance administrator or run the setup as that user. |
| `insufficient privilege` on `AI_TABULAR_PREDICTION` for another user | Grant `EXECUTE ON REMOTE SOURCE` (`--grant-to`). |
| Remote source kept, but predictions come from the old model | An existing remote source is not changed without `--replace`. |
| `SALARY` comes back as text | `PREDICTED_VALUE` is always text; cast it (`TO_DECIMAL`, or `pivot_predictions` in Python). |

## References

- SAP Help: [AI_TABULAR_PREDICTION Built-In Procedure](https://help.sap.com/docs/HANA_CLOUD_DATABASE/hana-multi-model_hana-ai-guide_sap_hana_cloud_ai_development_guide/ai-reference---procedures---ai_tabular_prediction.html), [Create a Generative AI Hub Remote Source](https://help.sap.com/docs/HANA_CLOUD_DATABASE/477aa413a36c4a95878460696fcc8896/ba37b2b35a38459ca3cca7fa4014d354.html), [Verify a Remote Source](https://help.sap.com/docs/hana-cloud-database/sap-hana-cloud-sap-hana-database-data-access-guide/verify-remote-source), [SAP AI Core: Create a Service Key](https://help.sap.com/docs/sap-ai-core/sap-ai-core-service-guide/create-service-key), [SAP-RPT-1.6](https://help.sap.com/docs/sap-ai-core/generative-ai/sap-rpt-1-6)
- Dataset: employee data from the [SAP HANA Cloud Machine Learning Challenge](https://community.sap.com/t5/technology-blogs-by-sap/quot-i-quit-quot-how-to-predict-employee-churn-sap-hana-cloud-machine/ba-p/13560188), as used in [`../rest`](../rest/README.md) and this repository's classification best practice.
