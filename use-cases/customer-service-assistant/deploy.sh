#!/bin/bash
#
# Deploy the API and the UI (SAP Application Router) to Cloud Foundry.
#
# Usage: ./deploy.sh [private | public] [--yes]
#
# Examples:
#   ./deploy.sh                      # private deployment with sign-in (default)
#   ./deploy.sh private
#   ./deploy.sh public               # public showcase WITHOUT sign-in, asks to confirm
#   ./deploy.sh public --yes         # same, without the confirmation prompt
#   FETCH_MAX_DAYS=14 ./deploy.sh
#   DOCUMENT_REQUEST_FROM_EMAIL=documents@example.com ./deploy.sh
#   CF_TRACE=true ./deploy.sh
#
# private (manifest.yaml): users sign in through SAP BTP (XSUAA). The script
#   creates or updates the XSUAA instance from xs-security.json; assign the
#   Role Collection shipment-document-request-agent_User to each user
#   afterwards. See README.md#user-sign-in.
# public (manifest-public.yaml): open showcase on the original app names, with
#   the same data and mailbox as private. The script creates the proxy
#   credential service and checks that the API refuses direct calls.
#   See README.md#public-showcase.
#
# Credentials are NOT handled by this script. The API reads AI Core, HANA and
# Destination credentials from the Cloud Foundry service bindings declared in
# manifest.yaml (instance names in services.json). See README.md#service-bindings.
#
# Only an allowlist of non-secret settings is read from api/.env, with a
# parser (the file is never executed as shell code). Values already set in the
# shell win over api/.env.
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UI_DIR="$SCRIPT_DIR/ui"
API_ENV_FILE="$SCRIPT_DIR/api/.env"
SERVICES_FILE="$SCRIPT_DIR/services.json"
CF_APPS_DOMAIN="cfapps.eu10-005.hana.ondemand.com"
XSUAA_SERVICE_NAME="shipment-document-request-agent-xsuaa"
XSUAA_CONFIG="$SCRIPT_DIR/xs-security.json"
ROLE_COLLECTION="shipment-document-request-agent_User"
PYTHON_BIN="${PYTHON_BIN:-$SCRIPT_DIR/.venv/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="python3"

# Non-secret settings that may come from api/.env (name -> default).
NON_SECRET_KEYS=(FETCH_MAX_DAYS DOCUMENT_REQUEST_FROM_EMAIL AICORE_RESOURCE_GROUP)

# Read one KEY=value line from api/.env without executing the file.
# Surrounding single or double quotes are removed; anything else is literal.
# $1: key name. Prints the value (empty when absent).
read_env_value() {
  local key="$1" line value
  [[ -f "$API_ENV_FILE" ]] || return 0
  line="$(grep -E "^[[:space:]]*${key}=" "$API_ENV_FILE" | tail -n 1 || true)"
  [[ -n "$line" ]] || return 0
  value="${line#*=}"
  value="${value%$'\r'}"
  if [[ "$value" =~ ^\"(.*)\"$ ]] || [[ "$value" =~ ^\'(.*)\'$ ]]; then
    value="${BASH_REMATCH[1]}"
  fi
  printf '%s' "$value"
}

# Fill each allowlisted key from api/.env unless the shell already set it.
load_non_secret_settings() {
  local key
  for key in "${NON_SECRET_KEYS[@]}"; do
    if [[ -z "${!key-}" ]]; then
      printf -v "$key" '%s' "$(read_env_value "$key")"
    fi
  done
  FETCH_MAX_DAYS="${FETCH_MAX_DAYS:-7}"
  AICORE_RESOURCE_GROUP="${AICORE_RESOURCE_GROUP:-default}"
  DOCUMENT_REQUEST_FROM_EMAIL="${DOCUMENT_REQUEST_FROM_EMAIL:-}"
}

# Print the service instance names of services.json for this deployment.
# $1: deployment ("private" or "public"); $2..: kinds to skip (created by this script).
service_names_for_deployment() {
  "$PYTHON_BIN" - "$SERVICES_FILE" "$@" <<'PY'
import json, sys
path, deployment, *skip = sys.argv[1:]
services = json.load(open(path, encoding="utf-8"))["services"]
for kind, entry in services.items():
    if kind in skip:
        continue
    if deployment in entry.get("deployments", ["private", "public"]):
        print(entry["name"])
PY
}

# Stop before cf push when a bound service instance does not exist.
# $1: deployment; $2..: kinds to skip.
check_services_exist() {
  local name missing=0
  while IFS= read -r name; do
    [[ -n "$name" ]] || continue
    if cf service "$name" >/dev/null 2>&1; then
      echo "   found service '$name'"
    else
      echo "Missing service instance '$name' (see README.md#service-bindings)." >&2
      missing=1
    fi
  done < <(service_names_for_deployment "$@")
  [[ "$missing" -eq 0 ]] || exit 1
}

# Parse "[private | public] [--yes]" and set the manifest, app names and routes.
# The public showcase keeps the original names; private uses "-private".
parse_deploy_target() {
  DEPLOY_TARGET="private"
  ASSUME_YES=0
  local argument
  for argument in "$@"; do
    case "$argument" in
      private|public) DEPLOY_TARGET="$argument" ;;
      --yes|-y) ASSUME_YES=1 ;;
      *) echo "Usage: $0 [private | public] [--yes]" >&2; exit 2 ;;
    esac
  done
  if [[ "$DEPLOY_TARGET" == "public" ]]; then
    MANIFEST_FILE="$SCRIPT_DIR/manifest-public.yaml"
    API_APP_NAME="shipment-document-request-agent-api"
    UI_APP_NAME="shipment-document-request-agent-ui"
    API_ROUTE="https://shipment-document-request-agent-api.$CF_APPS_DOMAIN"
    UI_HOST="shipment-document-request-agent.$CF_APPS_DOMAIN"
  else
    MANIFEST_FILE="$SCRIPT_DIR/manifest.yaml"
    API_APP_NAME="shipment-document-request-agent-private-api"
    UI_APP_NAME="shipment-document-request-agent-private-ui"
    API_ROUTE="https://shipment-document-request-agent-private-api.$CF_APPS_DOMAIN"
    UI_HOST="shipment-document-request-agent-private.$CF_APPS_DOMAIN"
  fi
}

# State the accepted risk and ask the operator to type "public" (or --yes).
confirm_public_deployment() {
  echo "WARNING: deploying the PUBLIC showcase WITHOUT sign-in (manifest-public.yaml)." >&2
  echo "Anyone with the URL can use every operation of the app, on the same data as private:" >&2
  echo "  - approve drafts, which SENDS REAL EMAILS through the Gmail destination," >&2
  echo "  - fetch new emails from the configured mailbox," >&2
  echo "  - clear the shared history, and spend AI Core tokens." >&2
  echo "Stop the public apps after demos (the script prints the command)." >&2
  if [[ "$ASSUME_YES" -eq 1 ]]; then
    return 0
  fi
  if [[ ! -t 0 ]]; then
    echo "Refusing to continue without a terminal; pass --yes to confirm." >&2
    exit 1
  fi
  local answer
  read -r -p "Type 'public' to continue: " answer
  [[ "$answer" == "public" ]] || { echo "Aborted." >&2; exit 1; }
}

# The direct API route must refuse calls without the proxy credential (403),
# and the router must answer as the fixed user "public".
verify_public_deployment() {
  local direct_status router_body
  direct_status="$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 "$API_ROUTE/api/me" || true)"
  if [[ "$direct_status" != "403" ]]; then
    echo "ERROR: $API_ROUTE/api/me answered $direct_status instead of 403." >&2
    echo "Stop the public apps: cf stop $API_APP_NAME && cf stop $UI_APP_NAME" >&2
    exit 1
  fi
  router_body="$(curl -s --max-time 30 -H 'X-Requested-With: XMLHttpRequest' "https://$UI_HOST/api/me" || true)"
  [[ "$router_body" == *'"user_id":"public"'* ]] || echo "WARNING: router /api/me did not return the public identity yet." >&2
  echo "Public URL (no sign-in): https://$UI_HOST"
  echo "Stop after demos: cf stop $API_APP_NAME && cf stop $UI_APP_NAME"
}

# Create the XSUAA instance on first deploy, or apply xs-security.json changes
# (scopes, role templates, Role Collections) to the existing one.
sync_xsuaa_service() {
  if cf service "$XSUAA_SERVICE_NAME" >/dev/null 2>&1; then
    cf update-service "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG"
  else
    cf create-service xsuaa application "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG" --wait
  fi
}

# Build the SPA for same-origin /api calls and stage it for the approuter.
# $1: deployment target, "private" (CSRF flow) or "public" (single-use tickets).
build_ui_into_approuter() {
  local target="${1:-private}"
  (cd "$UI_DIR" && VITE_DEPLOY_TARGET="$target" VITE_API_BASE_URL="" npm run build)
  rm -rf "$SCRIPT_DIR/approuter/resources"
  cp -R "$UI_DIR/dist" "$SCRIPT_DIR/approuter/resources"
}

parse_deploy_target "$@"
[[ "$DEPLOY_TARGET" == "public" ]] && confirm_public_deployment
load_non_secret_settings

echo "Checking service instances for the $DEPLOY_TARGET deployment..."
# The XSUAA instance (private) and the proxy credential (public) are created
# by this script, so they need not exist yet.
check_services_exist "$DEPLOY_TARGET" xsuaa public-proxy

if [[ "$DEPLOY_TARGET" == "public" ]]; then
  echo "Ensuring the public proxy credential service..."
  "$PYTHON_BIN" "$SCRIPT_DIR/scripts/setup_local_bindings.py" public-proxy
else
  echo "Synchronizing XSUAA service '$XSUAA_SERVICE_NAME'..."
  sync_xsuaa_service
fi

echo "Building UI into the approuter..."
build_ui_into_approuter "$DEPLOY_TARGET"

echo "Deploying application..."
cf push -f "$MANIFEST_FILE" --redact-env \
  --var fetch_max_days="$FETCH_MAX_DAYS" \
  --var aicore_resource_group="$AICORE_RESOURCE_GROUP" \
  --var document_request_from_email="$DOCUMENT_REQUEST_FROM_EMAIL"

if [[ "$DEPLOY_TARGET" == "public" ]]; then
  verify_public_deployment
else
  echo "Deployment finished: https://$UI_HOST"
  echo "Assign the Role Collection $ROLE_COLLECTION to each user, e.g.:"
  echo "  btp assign security/role-collection $ROLE_COLLECTION --to-user <user-email> --subaccount <subaccount-id>"
fi
