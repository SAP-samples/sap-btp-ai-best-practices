#!/bin/bash
#
# Deploy the ECN Impact Analysis application to Cloud Foundry.
#
# Two deployments share the same code and bindings:
#   private (default)  manifest.yaml         SAP BTP sign-in (XSUAA), Role Collection
#                                            ecn-impact-analysis-dashboard-private-new
#   public             manifest-public.yaml  open showcase WITHOUT sign-in
#                                            ecn-impact-analysis-dashboard-new
#
# What it does (no secret is read or printed here):
#   1. checks that every service instance of services.json used by the target
#      exists in the space,
#   2. private: creates the XSUAA instance from xs-security.json, or applies
#      changes to it; public: asks for confirmation, then creates the proxy
#      credential service when missing (scripts/setup_local_bindings.py
#      public-proxy generates it without printing it),
#   3. builds the UI for same-origin /api calls and copies it into
#      approuter/resources (the SAP Application Router serves it),
#   4. pushes the API and the Application Router with the target's manifest,
#   5. public: checks that a direct API call is refused (403).
#
# Credentials come from service bindings (docs/service-bindings.md); users sign
# in through SAP BTP (docs/user-authentication.md); the public showcase is
# described in docs/public-access.md.
#
# Prerequisites:
#   - cf login to the target in services.json
#   - the HANA user-provided service exists:
#       .venv/bin/python scripts/setup_local_bindings.py hana-ups
#   - UI dependencies installed: npm install --prefix ui
#
# Usage:
#   ./deploy.sh                 # private deployment (sign-in)
#   ./deploy.sh private
#   ./deploy.sh public          # asks you to type "public" to confirm
#   ./deploy.sh public --yes    # non-interactive confirmation
#
# Stop the public showcase after a demo:
#   cf stop ecn-impact-analysis-dashboard-api-new && cf stop ecn-impact-analysis-dashboard-new
#
# After the first deployment, grant access with the Role Collection:
#   btp assign security/role-collection ecn-impact-analysis-dashboard_User \
#     --to-user <user-email> --subaccount <subaccount-id>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVICES_FILE="$SCRIPT_DIR/services.json"
XSUAA_SERVICE_NAME="ecn-impact-analysis-dashboard-xsuaa"
XSUAA_CONFIG="$SCRIPT_DIR/xs-security.json"
ROLE_COLLECTION="ecn-impact-analysis-dashboard_User"
CF_APPS_DOMAIN="cfapps.eu10-005.hana.ondemand.com"
# Python with the repository requirements (tqdm) for setup_local_bindings.py.
if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
  PYTHON_BIN="python3"
fi

# Parse "[private | public] [--yes]" and set the manifest, app names and routes.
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
    API_APP_NAME="ecn-impact-analysis-dashboard-api-new"
    UI_APP_NAME="ecn-impact-analysis-dashboard-new"
  else
    MANIFEST_FILE="$SCRIPT_DIR/manifest.yaml"
    API_APP_NAME="ecn-impact-analysis-dashboard-api-private-new"
    UI_APP_NAME="ecn-impact-analysis-dashboard-private-new"
  fi
  API_ROUTE="https://$API_APP_NAME.$CF_APPS_DOMAIN"
  UI_HOST="$UI_APP_NAME.$CF_APPS_DOMAIN"
}

# State the accepted risk and ask the operator to type "public" (or --yes).
confirm_public_deployment() {
  echo "WARNING: deploying the PUBLIC showcase WITHOUT sign-in (manifest-public.yaml)." >&2
  echo "Anyone with the URL https://$UI_HOST can use EVERY operation of the app" >&2
  echo "(full parity): upload ECNs, run analyses and chat (AI Core tokens), save reviews," >&2
  echo "delete ECNs, reset the history and change Settings, on the same HANA data" >&2
  echo "the private deployment uses. Audit rows show the user 'public'." >&2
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

# Print the CF instance names of services.json used by one deployment target.
# Entries without "deployments" belong to both targets. XSUAA and the public
# proxy credential are skipped here because the script creates them.
# $1: deployment target ("private" or "public").
required_service_names() {
  python3 - "$SERVICES_FILE" "$1" <<'PY'
import json, sys
services = json.load(open(sys.argv[1], encoding="utf-8"))["services"]
for kind, entry in services.items():
    if kind not in ("xsuaa", "public-proxy") and sys.argv[2] in entry.get("deployments", ["private", "public"]):
        print(entry["name"])
PY
}

# Stop before pushing when a bound service instance does not exist yet.
# $1: deployment target.
check_services() {
  local name missing=0
  while IFS= read -r name; do
    if ! cf service "$name" >/dev/null 2>&1; then
      echo "Error: service instance '$name' not found in the targeted space." >&2
      missing=1
    fi
  done < <(required_service_names "$1")
  if [[ "$missing" -ne 0 ]]; then
    echo "Create the missing services first (see docs/service-bindings.md)." >&2
    exit 1
  fi
}

# Create the XSUAA instance on first deploy, or apply xs-security.json changes
# (scopes, role templates, Role Collections) to the existing one.
sync_xsuaa_service() {
  if cf service "$XSUAA_SERVICE_NAME" >/dev/null 2>&1; then
    echo "Updating $XSUAA_SERVICE_NAME from xs-security.json..."
    cf update-service "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG" --wait
  else
    echo "Creating $XSUAA_SERVICE_NAME from xs-security.json..."
    cf create-service xsuaa application "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG" --wait
  fi
}

# Build the SPA for same-origin /api calls and stage it for the approuter.
# VITE_API_BASE_URL="" makes the UI call /api/* on its own origin.
# $1: deployment target ("private": CSRF flow, "public": single-use tickets).
build_ui_into_approuter() {
  local target="$1"
  echo "Building UI ($target)..."
  if ! (cd "$SCRIPT_DIR/ui" && VITE_DEPLOY_TARGET="$target" VITE_API_BASE_URL="" npm run build); then
    echo "Error: UI build failed. Install UI dependencies with npm install --prefix ui and retry." >&2
    exit 1
  fi
  if [[ ! -s "$SCRIPT_DIR/ui/dist/index.html" ]]; then
    echo "Error: UI build did not produce ui/dist/index.html." >&2
    exit 1
  fi
  rm -rf "$SCRIPT_DIR/approuter/resources"
  cp -R "$SCRIPT_DIR/ui/dist" "$SCRIPT_DIR/approuter/resources"
}

parse_deploy_target "$@"
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  confirm_public_deployment
fi
check_services "$DEPLOY_TARGET"
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  # Creates the proxy credential once (random, never printed); keeps it afterwards.
  "$PYTHON_BIN" "$SCRIPT_DIR/scripts/setup_local_bindings.py" public-proxy
else
  sync_xsuaa_service
fi
build_ui_into_approuter "$DEPLOY_TARGET"

echo "Deploying $DEPLOY_TARGET with $(basename "$MANIFEST_FILE")..."
cf push -f "$MANIFEST_FILE" --redact-env

echo "Deployment finished."
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  verify_public_deployment
else
  echo "Assign the Role Collection $ROLE_COLLECTION to each user, e.g.:"
  echo "  btp assign security/role-collection $ROLE_COLLECTION --to-user <user-email> --subaccount <subaccount-id>"
fi
