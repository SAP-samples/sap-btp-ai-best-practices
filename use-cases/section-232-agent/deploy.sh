#!/usr/bin/env bash
#
# Deploy the Section 232 classification agent to SAP BTP Cloud Foundry.
#
# Two deployments share the same code and the AI Core / HANA bindings:
#
#   private (default)  manifest.yaml         SAP BTP sign-in (XSUAA) + Role Collection
#                      apps: section-232-agent-private-api, section-232-agent-private-ui
#   public             manifest-public.yaml  open showcase WITHOUT sign-in (ticket guard,
#                      proxy credential, API allowlist; see docs/public-access.md)
#                      apps: section-232-agent-api, section-232-agent-ui
#
# No API key and no credential is generated, copied or set here: every secret
# comes from a Cloud Foundry service binding (docs/service-bindings.md).
#
# Examples:
#   cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
#   ./deploy.sh                  # private deployment
#   ./deploy.sh private
#   ./deploy.sh public           # asks you to type "public" to confirm the risk
#   ./deploy.sh public --yes     # non-interactive confirmation
#
# Prerequisites:
#   - cf CLI logged in to the target in services.json
#   - node/npm (UI build), python3 with tqdm (scripts/setup_local_bindings.py), curl
#   - HANA user-provided service created once with:
#       python3 scripts/setup_local_bindings.py hana-ups
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CF_APPS_DOMAIN="cfapps.eu10-005.hana.ondemand.com"
XSUAA_SERVICE_NAME="section-232-agent-xsuaa"
XSUAA_CONFIG="$SCRIPT_DIR/xs-security.json"
ROLE_COLLECTION="section-232-agent_User"

# Parse "[private | public] [--yes]" and set the manifest, app names and routes.
parse_deploy_target() {
  DEPLOY_TARGET="private"
  ASSUME_YES=0
  local argument
  for argument in "$@"; do
    case "$argument" in
      private|public) DEPLOY_TARGET="$argument" ;;
      --yes|-y) ASSUME_YES=1 ;;
      -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
      *) echo "Usage: $0 [private | public] [--yes]" >&2; exit 2 ;;
    esac
  done
  if [[ "$DEPLOY_TARGET" == "public" ]]; then
    MANIFEST_FILE="$SCRIPT_DIR/manifest-public.yaml"
    API_APP_NAME="section-232-agent-api"
    UI_APP_NAME="section-232-agent-ui"
    API_ROUTE="https://section-232-agent-backend.$CF_APPS_DOMAIN"
    UI_HOST="section-232-agent.$CF_APPS_DOMAIN"
  else
    MANIFEST_FILE="$SCRIPT_DIR/manifest.yaml"
    API_APP_NAME="section-232-agent-private-api"
    UI_APP_NAME="section-232-agent-private-ui"
    API_ROUTE="https://section-232-agent-private-backend.$CF_APPS_DOMAIN"
    UI_HOST="section-232-agent-private.$CF_APPS_DOMAIN"
  fi
}

# Stop early when the cf CLI is not logged in.
require_cf_login() {
  if ! cf target >/dev/null 2>&1; then
    echo "ERROR: not logged in to Cloud Foundry. Run: cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso" >&2
    exit 1
  fi
}

# State the accepted risk and ask the operator to type "public" (or --yes).
confirm_public_deployment() {
  cat >&2 <<'WARNING'
WARNING: deploying the PUBLIC showcase WITHOUT sign-in (manifest-public.yaml).
Decisions recorded in docs/public-access.md:
  - Full parity: anyone with the URL can use EVERY operation of the private app,
    including resetting classifications and Section 232 data, replacing or
    deleting the HTS catalog, publishing/deleting rules and refreshing the
    Material Master, and can spend AI Core tokens (rate limited).
  - Same HANA data as the private deployment: these changes are visible to
    the reviewers using the private app.
Stop the public apps after demos: cf stop section-232-agent-api && cf stop section-232-agent-ui
WARNING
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

# Check that every service instance of this deployment in services.json
# exists, except the ones this script creates itself (XSUAA in private, the
# proxy credential in public).
check_service_instances() {
  local names name missing=0
  names="$("$PYTHON_BIN" - "$SCRIPT_DIR/services.json" "$DEPLOY_TARGET" <<'PY'
import json, sys
services = json.load(open(sys.argv[1]))["services"]
target = sys.argv[2]
created_here = {"private": {"xsuaa"}, "public": {"public-proxy"}}[target]
for kind, entry in services.items():
    if target in entry.get("deployments", ["private", "public"]) and kind not in created_here:
        print(entry["name"])
PY
)"
  while IFS= read -r name; do
    [[ -z "$name" ]] && continue
    if ! cf service "$name" >/dev/null 2>&1; then
      echo "ERROR: service instance '$name' not found in the current space." >&2
      missing=1
    fi
  done <<< "$names"
  if [[ "$missing" -ne 0 ]]; then
    echo "Create the missing services first (HANA: $PYTHON_BIN scripts/setup_local_bindings.py hana-ups)." >&2
    exit 1
  fi
}

# Create the XSUAA instance on first deploy, or apply xs-security.json changes
# (scopes, role templates, Role Collections) to the existing one.
sync_xsuaa_service() {
  if cf service "$XSUAA_SERVICE_NAME" >/dev/null 2>&1; then
    cf update-service "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG" --wait
  else
    cf create-service xsuaa application "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG" --wait
  fi
}

# Build the SPA for same-origin /api calls and stage it for the approuter.
# $1: "private" (CSRF flow) or "public" (single-use tickets).
build_ui_into_approuter() {
  local target="$1"
  (
    cd "$SCRIPT_DIR/ui"
    if [[ -f package-lock.json ]]; then npm ci; else npm install; fi
    VITE_DEPLOY_TARGET="$target" VITE_API_BASE_URL="" npm run build
  )
  if grep -rEiq "x-api-key|api_key|proxy_token|x-public-proxy-token" "$SCRIPT_DIR/ui/dist"; then
    echo "ERROR: the UI bundle contains a credential name; aborting." >&2
    exit 1
  fi
  rm -rf "$SCRIPT_DIR/approuter/resources"
  cp -R "$SCRIPT_DIR/ui/dist" "$SCRIPT_DIR/approuter/resources"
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

main() {
  parse_deploy_target "$@"
  require_cf_login
  echo "Deploying the $DEPLOY_TARGET deployment ($(basename "$MANIFEST_FILE"))."
  if [[ "$DEPLOY_TARGET" == "public" ]]; then
    confirm_public_deployment
  fi
  check_service_instances
  if [[ "$DEPLOY_TARGET" == "public" ]]; then
    "$PYTHON_BIN" "$SCRIPT_DIR/scripts/setup_local_bindings.py" public-proxy
  else
    sync_xsuaa_service
  fi
  build_ui_into_approuter "$DEPLOY_TARGET"
  cf push -f "$MANIFEST_FILE" --redact-env
  if [[ "$DEPLOY_TARGET" == "public" ]]; then
    verify_public_deployment
  else
    echo "Private URL: https://$UI_HOST"
    echo "Assign the Role Collection $ROLE_COLLECTION to each user, e.g.:"
    echo "  btp assign security/role-collection $ROLE_COLLECTION --to-user <user-email> --subaccount <subaccount-id>"
  fi
}

main "$@"
