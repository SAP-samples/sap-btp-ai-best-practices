-- =============================================================================
-- SAP HANA Cloud -> SAP AI Core: remote source for tabular RPT predictions
-- =============================================================================
--
-- Purpose
--   Connects SAP HANA Cloud to one tabular RPT deployment on SAP AI Core so the
--   built-in procedure AI_TABULAR_PREDICTION can be called from SQL.
--
-- How to use
--   1. Replace every <placeholder> with the values from your SAP AI Core
--      X.509 service key and deployment (see the table below).
--   2. Run the steps one by one in the SAP HANA Database Explorer SQL console.
--   The Python wrapper setup_rpt_remote_source.py runs the same steps and fills
--   the placeholders from the service key file automatically.
--
-- Placeholders
--   <PRIVATE_KEY_PEM>      "key" of the X.509 service key, with real line breaks
--   <CERTIFICATE_PEM>      "certificate" of the X.509 service key, with real line breaks
--   <AI_API_URL>           "serviceurls.AI_API_URL" of the service key
--   <CERT_URL>             "certurl" of the service key (NOT "url")
--   <CLIENT_ID>            "clientid" of the service key
--   <RESOURCE_GROUP>       SAP AI Core resource group of the deployment, e.g. default
--   <DEPLOYMENT_ID>        ID of the RPT foundation model deployment (not orchestration)
--   <GRANTEE>              user or role that will call AI_TABULAR_PREDICTION
--
-- Pre-requisites
--   - An RPT deployment on SAP AI Core (scenario foundation-models, executable aicore-sap).
--   - An SAP AI Core service key created with an X.509 certificate:
--       {"xsuaa": {"credential-type": "x509",
--                  "x509": {"key-length": 2048, "validity": 7, "validity-type": "DAYS"}}}
--     The certificate expires after the configured validity (7 days by default).
--   - Database privileges to create a PSE and the CREATE REMOTE SOURCE system privilege.
--
-- The PSE contains the private key of the service key: treat this file, once
-- filled in, as a secret and do not commit it.
-- =============================================================================


-- -----------------------------------------------------------------------------
-- Step 1: PSE (Personal Security Environment) with the client certificate
--         Run CREATE PSE only once. Re-run ALTER PSE ... SET OWN CERTIFICATE
--         whenever the service key certificate is rotated.
-- -----------------------------------------------------------------------------
CREATE PSE RPT_PSE;

ALTER PSE RPT_PSE SET OWN CERTIFICATE '
<PRIVATE_KEY_PEM>
<CERTIFICATE_PEM>
';


-- -----------------------------------------------------------------------------
-- Step 2 (optional): public root certificates
--         Not part of the official SAP Help procedure. The hana-ml helper adds
--         these two roots to the same kind of PSE. Run this step only if step 4
--         or step 6 fails with a TLS / certificate error.
-- -----------------------------------------------------------------------------
-- CREATE CERTIFICATE RPT_ROOT_DIGICERT_G5 FROM '<PEM of DigiCert TLS RSA4096 Root G5>';
-- ALTER PSE RPT_PSE ADD CERTIFICATE RPT_ROOT_DIGICERT_G5;
-- CREATE CERTIFICATE RPT_ROOT_ISRG_X1 FROM '<PEM of ISRG Root X1>';
-- ALTER PSE RPT_PSE ADD CERTIFICATE RPT_ROOT_ISRG_X1;


-- -----------------------------------------------------------------------------
-- Step 3: remote source pointing to the RPT deployment
--         The sapgenaihub adapter only accepts X.509 credentials.
--         One remote source = one deployment.
-- -----------------------------------------------------------------------------
CREATE REMOTE SOURCE RPT_REMOTE_SOURCE ADAPTER "sapgenaihub" CONFIGURATION
    'aiApiUrl=<AI_API_URL>;
     authUrl=<CERT_URL>;
     resourceGroup=<RESOURCE_GROUP>;
     deploymentId=<DEPLOYMENT_ID>;
     clientId=<CLIENT_ID>'
WITH CREDENTIAL TYPE 'X509' PSE RPT_PSE;


-- -----------------------------------------------------------------------------
-- Step 4: verify the remote source
--         CREATE REMOTE SOURCE does not validate the configuration; errors only
--         appear on the first connection. Whether CHECK_REMOTE_SOURCE fully
--         validates a sapgenaihub remote source is still to be confirmed, so the
--         test call in step 6 is the definitive check.
-- -----------------------------------------------------------------------------
CALL CHECK_REMOTE_SOURCE('RPT_REMOTE_SOURCE');


-- -----------------------------------------------------------------------------
-- Step 5: allow users or roles to call AI_TABULAR_PREDICTION with this source
-- -----------------------------------------------------------------------------
GRANT EXECUTE ON REMOTE SOURCE RPT_REMOTE_SOURCE TO <GRANTEE>;


-- -----------------------------------------------------------------------------
-- Step 6: test call on your own tables
--         <CONTEXT_TABLE>  rows with known target values
--         <PREDICT_TABLE>  same columns without the target columns
--         <ID_COLUMN>      column present in both tables
--         Every column in the context table that is missing from the predict
--         table is predicted. Adapt the target_columns list to your targets.
-- -----------------------------------------------------------------------------
CALL AI_TABULAR_PREDICTION(
  REMOTE_SOURCE_SCHEMA_NAME => NULL,
  REMOTE_SOURCE_NAME        => 'RPT_REMOTE_SOURCE',
  CONTEXT_TABLE             => <CONTEXT_TABLE>,
  PREDICT_TABLE             => <PREDICT_TABLE>,
  ID_COLUMN_NAME            => '<ID_COLUMN>',
  CONFIGURATION             => '{"target_columns": [{"name": "<TARGET_COLUMN>", "task_type": "classification"}]}',
  PREDICT_RESULTS           => ?
);


-- -----------------------------------------------------------------------------
-- Clean-up (only when the setup must be removed)
-- -----------------------------------------------------------------------------
-- DROP REMOTE SOURCE RPT_REMOTE_SOURCE CASCADE;
-- DROP PSE RPT_PSE CASCADE;
