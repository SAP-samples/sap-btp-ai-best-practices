#!/bin/bash
#
# Sales Forecast Dashboard - Deployment Script
#
# Deploys one of the two deployments of the app to Cloud Foundry:
#
#   private (default)  manifest.yaml         users sign in with SAP BTP (XSUAA)
#                      apps sales-forecast-dashboard-private-api / -private-ui
#   public             manifest-public.yaml  open showcase WITHOUT sign-in
#                      apps sales-forecast-dashboard-api / -ui (original URL)
#
# There is no API key anywhere (docs/user-authentication.md). Credentials are
# NOT read or passed by this script: SAP AI Core, SAP HANA, XSUAA and the
# public proxy credential come from Cloud Foundry service bindings
# (docs/service-bindings.md). Service instance names come from services.json
# and are passed as manifest variables; only the non-secret settings
# AICORE_RESOURCE_GROUP, AICORE_SERVICE_NAME and CF_APPS_DOMAIN are read from
# api/.env (a value set in the shell wins). An empty CF_APPS_DOMAIN is
# detected from the targeted landscape.
#
# Usage (run from anywhere; the script switches to its own folder):
#   cf login -a <cf-api-endpoint> --sso      # e.g. https://api.cf.eu10.hana.ondemand.com
#   ./deploy.sh                 # private deployment (same as ./deploy.sh private)
#   ./deploy.sh public          # public showcase; asks you to type "public"
#   ./deploy.sh public --yes    # public showcase without the prompt (CI)
#
# One-time setup before the first deployment (see docs/service-bindings.md):
#   .venv/bin/python scripts/setup_local_bindings.py hana-ups --with-schema
#
# Check the script syntax without deploying:
#   bash -n deploy.sh && bash -n scripts/deploy_functions.sh
#
# After the first private deployment, grant access (Role Collection from xs-security.json):
#   btp assign security/role-collection sales-forecast-dashboard_User --to-user <user-email> --subaccount <subaccount-id>
#
# Prerequisites:
#   - Logged in to Cloud Foundry and targeting the right org/space.
#   - The AI Core and HANA instances named in services.json exist in that space
#     (XSUAA and the public proxy credential are created by this script).
#   - python3 (reads services.json), node/npm (builds the UI), curl (public check).
#

set -euo pipefail

# --- Configuration ---

# Always run relative to this script so api/.env, services.json and the
# manifests resolve.
cd "$(dirname "$0")"
SCRIPT_DIR="$(pwd)"

ENV_FILE="$SCRIPT_DIR/api/.env"
SERVICES_FILE="$SCRIPT_DIR/services.json"
XSUAA_CONFIG="$SCRIPT_DIR/xs-security.json"

# shellcheck source=scripts/deploy_functions.sh
source "$SCRIPT_DIR/scripts/deploy_functions.sh"

# --- Main Script ---

# 1. Which deployment; non-secret settings (shell value, else api/.env, else
#    default); routes on the apps domain; confirmation for the open showcase.
parse_deploy_target "$@"
echo "Deployment target: $DEPLOY_TARGET ($(basename "$MANIFEST_FILE"))"
load_non_secret_settings
resolve_cf_apps_domain
set_deploy_routes
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  confirm_public_deployment
fi

# 2. Service instances that the manifest binds must exist before pushing.
#    XSUAA (private) and the proxy credential (public) are not checked:
#    this script creates them in step 3.
AICORE_SERVICE=$(service_name aicore)
HANA_SERVICE=$(service_name hana)
echo "Checking service instances..."
require_service aicore "$AICORE_SERVICE"
require_service hana "$HANA_SERVICE"

# 3. Deployment-specific service: sign-in (private) or proxy credential (public).
PUSH_VARS=(
  --var aicore_service="$AICORE_SERVICE"
  --var hana_service="$HANA_SERVICE"
  --var aicore_resource_group="$AICORE_RESOURCE_GROUP"
  --var apps_domain="$CF_APPS_DOMAIN"
)
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  PUBLIC_PROXY_SERVICE=$(service_name public-proxy)
  # Creates the user-provided service with a random proxy_token when missing
  # (never printed), or checks its type and tag when it exists.
  "$(python_bin)" "$SCRIPT_DIR/scripts/setup_local_bindings.py" public-proxy
  PUSH_VARS+=(--var public_proxy_service="$PUBLIC_PROXY_SERVICE")
else
  XSUAA_SERVICE=$(service_name xsuaa)
  sync_xsuaa_service "$XSUAA_SERVICE"
  PUSH_VARS+=(--var xsuaa_service="$XSUAA_SERVICE")
fi

# 4. UI bundle for this deployment, served by the Application Router.
build_ui_into_approuter "$DEPLOY_TARGET"

# 5. Deploy both apps. Each --var fills the matching ((placeholder)) in the
#    manifest; --redact-env keeps env values out of the push output.
echo "Deploying to Cloud Foundry..."
cf push -f "$MANIFEST_FILE" --redact-env "${PUSH_VARS[@]}"

echo ""
echo "Deployment complete!"
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  verify_public_deployment
else
  echo "URL (sign-in required): https://$UI_HOST"
  echo "Grant access with the Role Collection sales-forecast-dashboard_User, e.g.:"
  echo "  btp assign security/role-collection sales-forecast-dashboard_User --to-user <user-email> --subaccount <subaccount-id>"
fi
