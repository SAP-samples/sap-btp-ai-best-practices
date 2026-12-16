#!/bin/bash
#
# Deploy the AR Cash Forecast & Hedging Workbench to Cloud Foundry.
#
# Two deployments of the same codebase can be chosen:
#
#   private  manifest.yaml. Users sign in through SAP BTP (XSUAA) and need the
#            application Role Collection defined in xs-security.json.
#            Apps: ar-cash-forecast-api and ar-cash-forecast-ui. Use this for
#            customers and productive/internal deployments.
#   public   manifest-public.yaml. Open showcase WITHOUT sign-in: anyone with
#            the URL can use the app and trigger backend/AI calls.
#            Apps: ar-cash-forecast-public-api and ar-cash-forecast-public-ui.
#
# What it does, in order:
#   1. Checks api/.env and validates manifest routes (and redirect URIs for
#      private via ./setup-btp-roles.sh).
#   2. Builds the React UI locally (ui/) with VITE_API_BASE_URL="" so calls go
#      same-origin through the approuter, and copies ui/dist to
#      approuter/resources.
#   3. Private only: runs ./setup-btp-roles.sh sync to create or update the
#      XSUAA service instance and its Role Collections from xs-security.json.
#   4. Reads AI Core and HANA credentials from api/.env and runs cf push with
#      the chosen manifest.
#   5. Binds the API app to SAP Cloud Logging and restarts it.
#   6. Prints the deployed URL and next steps.
#
# Prerequisites:
#   - cf CLI, logged in to the target org and space (cf login).
#   - Node.js and npm installed locally (the UI is built on this machine).
#   - api/.env with valid AI Core and HANA credentials (see api/.env.example).
#   - Private: entitlement for "Authorization and Trust Management Service"
#     (xsuaa), plan "application", in the subaccount.
#
# Usage (from the repository root):
#   cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
#   ./deploy.sh private     # with SAP BTP sign-in and Role Collections
#   ./deploy.sh public      # open showcase without sign-in
#   ./deploy.sh             # asks which deployment to push
#

set -euo pipefail

# --- Configuration ---

ENV_FILE="api/.env"
XSUAA_INSTANCE="ar-cash-forecast-xsuaa"
XSUAA_DESCRIPTOR="xs-security.json"
ROLE_COLLECTIONS="ar-cash-forecast_HedgeManager, ar-cash-forecast_Auditor, ar-cash-forecast_BP_<COMPANY_CODE>"

# --- Functions ---

# Reads a variable value from the .env file.
# Strips surrounding quotes (single or double) from the value.
read_env_var() {
  local var_name="$1"
  local value
  value=$(grep "^${var_name}=" "$ENV_FILE" | head -1 | cut -d '=' -f2- || true)
  # Remove surrounding quotes
  value="${value%\"}"
  value="${value#\"}"
  value="${value%\'}"
  value="${value#\'}"
  echo "$value"
}

# Prints the Cloud Foundry apps domain of the UI route in the chosen manifest
# (for example cfapps.eu10-005.hana.ondemand.com).
ui_domain() {
  grep -m 1 "route: ${UI_ROUTE_HOST}\." "$MANIFEST" | sed -E "s/.*route: ${UI_ROUTE_HOST}\.//" | tr -d '[:space:]'
}

# Sets TARGET from the first argument, or asks for it interactively.
choose_target() {
  TARGET="${1:-}"
  if [ -z "$TARGET" ]; then
    if [ ! -t 0 ]; then
      echo "Error: no deployment given. Use ./deploy.sh private or ./deploy.sh public."
      exit 1
    fi
    echo "Which deployment do you want to push?"
    echo "  1) private - with SAP BTP sign-in & Role Collections (recommended)"
    echo "  2) public  - open showcase WITHOUT sign-in"
    read -r -p "Choose 1 or 2: " choice
    case "$choice" in
      1) TARGET="private" ;;
      2) TARGET="public" ;;
      *) echo "Error: unknown choice '$choice'."; exit 1 ;;
    esac
  fi
}

# --- Main Script ---

# 0. Choose the deployment, manifest, app names and UI route hostname.
choose_target "${1:-}"
case "$TARGET" in
  private)
    MANIFEST="manifest.yaml"
    API_APP_NAME="ar-cash-forecast-api"
    UI_APP_NAME="ar-cash-forecast-ui"
    UI_ROUTE_HOST="ar-cash-forecast"
    ;;
  public)
    MANIFEST="manifest-public.yaml"
    API_APP_NAME="ar-cash-forecast-public-api"
    UI_APP_NAME="ar-cash-forecast-public-ui"
    UI_ROUTE_HOST="ar-cash-forecast-public"
    ;;
  *)
    echo "Error: unknown deployment '$TARGET'. Use private or public."
    exit 1
    ;;
esac

echo "Deploying the $TARGET deployment ($MANIFEST)."
if [ "$TARGET" = "public" ]; then
  echo "WARNING: the public deployment has NO sign-in. Anyone with the URL can"
  echo "access the app and consume backend/AI Core resources."
fi

# 1. Verify inputs
if [ ! -f "$ENV_FILE" ]; then
  echo "Error: $ENV_FILE not found. Please create it with the required credentials."
  echo "See api/.env.example for the expected format."
  exit 1
fi

DOMAIN=$(ui_domain)
if [ -z "$DOMAIN" ]; then
  echo "Error: could not read the route of $UI_APP_NAME (${UI_ROUTE_HOST}.<domain>) from $MANIFEST."
  exit 1
fi
if [ "$TARGET" = "private" ] && ! grep -q "https://\*\.${DOMAIN}/\*\*" "$XSUAA_DESCRIPTOR"; then
  echo "Error: $XSUAA_DESCRIPTOR has no redirect URI for the apps domain $DOMAIN."
  echo "Set oauth2-configuration.redirect-uris to [\"https://*.${DOMAIN}/**\"]."
  exit 1
fi

# 2. Build the UI locally and hand it to the approuter.
#    The Vite production build needs far more memory than the UI container has,
#    so it runs here and only the static ui/dist output is served by approuter.
#    An empty VITE_API_BASE_URL makes the UI call /api on its own origin through
#    the approuter (which, in private mode, forwards the signed-in user's JWT).
echo "Building the UI..."
(
  cd ui &&
  if [ -f package-lock.json ]; then npm ci; else npm install; fi &&
  VITE_API_BASE_URL="" npm run build
) || { echo "Error: UI build failed. Aborting deployment."; exit 1; }

rm -rf approuter/resources
cp -R ui/dist approuter/resources

# 3. Private only: create or update the XSUAA service instance (sign-in and
#    Role Collections) via the standalone role setup script.
if [ "$TARGET" = "private" ]; then
  XSUAA_INSTANCE="$XSUAA_INSTANCE" XSUAA_DESCRIPTOR="$XSUAA_DESCRIPTOR" MANIFEST="$MANIFEST" \
    ./setup-btp-roles.sh sync
fi

# 4. Read settings from api/.env and deploy the applications.
#    AI Core credentials are NOT read here: the API gets them from the bound
#    AI Core service instance (VCAP_SERVICES). Only the instance name and the
#    non-secret resource group are passed to the manifest.
echo "Reading settings from $ENV_FILE..."

AICORE_SERVICE_INSTANCE=$(read_env_var "AICORE_SERVICE_INSTANCE")
AICORE_SERVICE_INSTANCE="${AICORE_SERVICE_INSTANCE:-ai-core-internal-ai4u}"
AICORE_RESOURCE_GROUP=$(read_env_var "AICORE_RESOURCE_GROUP")
AICORE_RESOURCE_GROUP="${AICORE_RESOURCE_GROUP:-default}"

# The AI Core instance must exist in the targeted space before it can be bound.
if ! cf service "$AICORE_SERVICE_INSTANCE" >/dev/null 2>&1; then
  echo "Error: AI Core service instance '$AICORE_SERVICE_INSTANCE' not found in the targeted space."
  echo "Set AICORE_SERVICE_INSTANCE in $ENV_FILE to an existing aicore instance (see: cf services)."
  exit 1
fi
LLM_MODEL=$(read_env_var "LLM_MODEL")
LLM_MODEL="${LLM_MODEL:-gpt-6-luna}"
LLM_REASONING_EFFORT=$(read_env_var "LLM_REASONING_EFFORT")
LLM_REASONING_EFFORT="${LLM_REASONING_EFFORT:-low}"

HANA_ADDRESS=$(read_env_var "HANA_ADDRESS")
HANA_PORT=$(read_env_var "HANA_PORT")
HANA_USER=$(read_env_var "HANA_USER")
HANA_PASSWORD=$(read_env_var "HANA_PASSWORD")
HANA_ENCRYPT=$(read_env_var "HANA_ENCRYPT")
HANA_SCHEMA=$(read_env_var "HANA_SCHEMA")
REPORTING_CURRENCY=$(read_env_var "REPORTING_CURRENCY")
REPORTING_CURRENCY="${REPORTING_CURRENCY:-EUR}"

echo "Deploying applications from $MANIFEST..."
cf push -f "$MANIFEST" \
  --var aicore_service_instance="$AICORE_SERVICE_INSTANCE" \
  --var aicore_resource_group="$AICORE_RESOURCE_GROUP" \
  --var llm_model="$LLM_MODEL" \
  --var llm_reasoning_effort="$LLM_REASONING_EFFORT" \
  --var hana_address="$HANA_ADDRESS" \
  --var hana_port="$HANA_PORT" \
  --var hana_user="$HANA_USER" \
  --var hana_password="$HANA_PASSWORD" \
  --var hana_encrypt="$HANA_ENCRYPT" \
  --var hana_schema="$HANA_SCHEMA" \
  --var reporting_currency="$REPORTING_CURRENCY"

# 5. Remove AI Core secrets left from earlier deployments. cf push keeps env
#    vars that the manifest no longer lists, so stale keys would otherwise
#    stay on the app (they are ignored by the code, but should not linger).
echo "Removing legacy AI Core secret env vars from $API_APP_NAME (if any)..."
for legacy_var in AICORE_AUTH_URL AICORE_CLIENT_ID AICORE_CLIENT_SECRET AICORE_BASE_URL; do
  cf unset-env "$API_APP_NAME" "$legacy_var" >/dev/null 2>&1 || true
done

# 6. Bind the API application to SAP Cloud Logging and restart it
#    (the restart also applies the env cleanup above).
echo "Binding $API_APP_NAME to Cloud Logging..."
cf bind-service "$API_APP_NAME" "Cloud Logging"
echo "Restarting $API_APP_NAME..."
cf restart "$API_APP_NAME"

# 7. Next steps
echo
echo "Deployment finished ($TARGET)."
if [ "$TARGET" = "private" ]; then
  echo "Sign-in URL: https://${UI_ROUTE_HOST}.${DOMAIN}"
  echo "Grant access: BTP cockpit > your subaccount > Security > Role Collections >"
  echo "  ${ROLE_COLLECTIONS}"
  echo "Or via CLI:"
  echo "  ./setup-btp-roles.sh create-bp-company <COMPANY_CODE> --subaccount <subaccount-id>   (once per company code)"
  echo "  ./setup-btp-roles.sh assign <user-email> --role-collection ar-cash-forecast_BP_<COMPANY_CODE> --subaccount <subaccount-id>"
  echo "  ./setup-btp-roles.sh assign <user-email> --role-collection ar-cash-forecast_HedgeManager --subaccount <subaccount-id>"
  echo "  ./setup-btp-roles.sh assign <user-email> --role-collection ar-cash-forecast_Auditor --subaccount <subaccount-id>"
  echo "Users without an assigned role collection get 403 Forbidden after signing in."
else
  echo "Public URL (no sign-in): https://${UI_ROUTE_HOST}.${DOMAIN}"
  echo "Stop it after the demo with: cf stop $API_APP_NAME && cf stop $UI_APP_NAME"
fi
