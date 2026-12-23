#!/bin/bash
#
# Deploy the API and the Application Router (UI) to Cloud Foundry.
#
# Usage: ./deploy.sh [private | public] [--yes]
#   private (default): manifest.yaml, users sign in through SAP BTP (XSUAA).
#   public:            manifest-public.yaml, open showcase WITHOUT sign-in
#                      (docs/public-access.md). Asks for confirmation unless
#                      --yes is given.
#
# Examples:
#   ./deploy.sh
#   ./deploy.sh private
#   ./deploy.sh public
#   ./deploy.sh public --yes
#   FETCH_MAX_DAYS=14 ./deploy.sh
#   PRICE_CHANGE_AGENT_REASONING_EFFORT=medium ./deploy.sh
#   CF_TRACE=true ./deploy.sh
#
# Security model (docs/user-authentication.md, docs/service-bindings.md,
# docs/public-access.md):
#   - private: users sign in through SAP BTP (XSUAA). This script creates or
#     updates the XSUAA instance from xs-security.json; there is no shared API
#     key.
#   - public: nobody signs in. The approuter issues single-use request tickets
#     and adds a server-side proxy credential (user-provided service
#     email-price-classifier-public-proxy, created on the first public deploy
#     by scripts/setup_local_bindings.py public-proxy). The API rejects calls
#     without it.
#   - Every credential (AI Core, HANA, Destination, Connectivity, and XSUAA or
#     the public proxy credential) comes from service bindings declared in the
#     chosen manifest. No secret is copied with cf set-env.
#   - Only NON-SECRET settings are read from api/.env (models, S/4 destination
#     name and client, fetch window...) and passed as manifest variables. A
#     value already exported in the shell wins over api/.env.
#
# One-time prerequisites (see docs/service-bindings.md):
#   .venv/bin/python scripts/setup_local_bindings.py hana-ups   # HANA user-provided service
#

# --- Main Script ---

set -euo pipefail

usage() {
  echo "Usage: $0 [private | public] [--yes]" >&2
}

DEPLOY_TARGET="private"
ASSUME_YES=0
for argument in "$@"; do
  case "$argument" in
    private|public) DEPLOY_TARGET="$argument" ;;
    --yes|-y) ASSUME_YES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UI_DIR="$SCRIPT_DIR/ui"
APPROUTER_DIR="$SCRIPT_DIR/approuter"
SERVICES_FILE="$SCRIPT_DIR/services.json"
XSUAA_SERVICE_NAME="email-price-classifier-xsuaa"
XSUAA_CONFIG="$SCRIPT_DIR/xs-security.json"
API_ENV_FILE="$SCRIPT_DIR/api/.env"
EXPECTED_CF_API_ENDPOINT="https://api.cf.eu10-005.hana.ondemand.com"
CF_APPS_DOMAIN="cfapps.eu10-005.hana.ondemand.com"

# App names, routes and manifest per deployment. The public showcase uses the
# default names (email-price-classifier.cfapps...); the private deployment
# carries "-private", so both run side by side in the same space.
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  MANIFEST_FILE="$SCRIPT_DIR/manifest-public.yaml"
  API_APP_NAME="email-price-classifier-api"
  UI_APP_NAME="email-price-classifier-ui"
  API_ROUTE="https://email-price-classifier-api.$CF_APPS_DOMAIN"
  UI_HOST="email-price-classifier.$CF_APPS_DOMAIN"
else
  MANIFEST_FILE="$SCRIPT_DIR/manifest.yaml"
  API_APP_NAME="email-price-classifier-private-api"
  UI_APP_NAME="email-price-classifier-private-ui"
  API_ROUTE="https://email-price-classifier-private-api.$CF_APPS_DOMAIN"
  UI_HOST="email-price-classifier-private.$CF_APPS_DOMAIN"
fi

# Non-secret settings read from api/.env and passed to manifest.yaml.
NON_SECRET_SETTINGS=(
  FETCH_MAX_DAYS
  AICORE_RESOURCE_GROUP
  S4_DESTINATION_NAME
  S4_CLIENT
  S4_VERIFY
  BTP_DEST_DEBUG
  PRICE_CHANGE_EXTRACTOR_MODEL
  PRICE_CHANGE_ATTACHMENT_EXTRACTOR_MODEL
  PRICE_CHANGE_AGENT_MODEL
  PRICE_CHANGE_AGENT_REASONING_EFFORT
)
# Optional values synchronized with cf set-env when present (not credentials:
# the salt only makes hashed user ids in usage logs non-guessable).
OPTIONAL_API_RUNTIME_ENV_VARS=(
  LOG_USER_HASH_SALT
)

if [[ -z "${PYTHON_BIN-}" ]]; then
  if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

# Export the allowlisted non-secret settings from api/.env without sourcing it
# through the shell. Values already set in the environment are kept.
load_api_env_from_dotenv() {
  if [[ ! -f "$API_ENV_FILE" ]]; then
    echo "No api/.env found; using defaults and the current environment." >&2
    return 0
  fi

  local assignments
  if ! assignments="$("$PYTHON_BIN" - "$API_ENV_FILE" "${NON_SECRET_SETTINGS[@]}" "${OPTIONAL_API_RUNTIME_ENV_VARS[@]}" <<'PY'
from __future__ import annotations

import os
import re
import shlex
import sys

try:
    from dotenv import dotenv_values
except ImportError as exc:
    raise SystemExit(
        "python-dotenv is required to parse api/.env safely. "
        "Run the deploy script from the project virtualenv or set PYTHON_BIN."
    ) from exc

name_pattern = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
allowed = set(sys.argv[2:])
values = dotenv_values(sys.argv[1])
for key, value in values.items():
    if value is None or key not in allowed or os.environ.get(key):
        continue
    if not name_pattern.fullmatch(key):
        raise SystemExit(f"Unsupported environment variable name in api/.env: {key}")
    print(f"{key}={shlex.quote(str(value))}")
PY
)"; then
    echo "Failed to parse API environment file with $PYTHON_BIN: $API_ENV_FILE" >&2
    exit 1
  fi

  local assignment
  while IFS= read -r assignment; do
    [[ -z "$assignment" ]] && continue
    eval "export $assignment"
  done <<< "$assignments"
}

set_cf_env_quietly() {
  local app_name="$1"
  local name="$2"
  local value="$3"
  if ! cf set-env "$app_name" "$name" "$value" >/dev/null 2>&1; then
    echo "Failed to set Cloud Foundry env var $name on $app_name." >&2
    echo "Run 'cf target' and confirm you are targeting the expected org and space." >&2
    exit 1
  fi
  echo "   set $name"
}

extract_cf_api_endpoint() {
  sed -n 's/^API endpoint:[[:space:]]*//p' | head -n 1
}

assert_expected_cf_target() {
  local current_api_endpoint
  current_api_endpoint="$(cf target | extract_cf_api_endpoint)"
  if [[ "$current_api_endpoint" != "$EXPECTED_CF_API_ENDPOINT" ]]; then
    echo "Expected Cloud Foundry API endpoint $EXPECTED_CF_API_ENDPOINT but current target is ${current_api_endpoint:-unknown}." >&2
    echo "Run 'cf login -a $EXPECTED_CF_API_ENDPOINT' before deploying S/4 Connectivity changes." >&2
    exit 1
  fi
}

# Fail early when a service instance bound by the chosen manifest does not
# exist. Entries in services.json without "deployments" are used by both
# deployments. XSUAA and the public proxy are skipped: this script creates them.
assert_bound_services_exist() {
  local names
  names="$("$PYTHON_BIN" -c 'import json, sys
for kind, entry in json.load(open(sys.argv[1]))["services"].items():
    if kind in ("xsuaa", "public-proxy"):
        continue
    if sys.argv[2] in entry.get("deployments", ["private", "public"]):
        print(entry["name"])' "$SERVICES_FILE" "$DEPLOY_TARGET")"
  local missing=0 name
  while IFS= read -r name; do
    [[ -z "$name" ]] && continue
    if ! cf service "$name" >/dev/null 2>&1; then
      echo "Missing service instance: $name" >&2
      missing=1
    fi
  done <<< "$names"
  if [[ "$missing" -ne 0 ]]; then
    echo "Create the missing services first (docs/service-bindings.md). For HANA:" >&2
    echo "  $PYTHON_BIN scripts/setup_local_bindings.py hana-ups" >&2
    exit 1
  fi
}

# Create the XSUAA service instance on first deploy, or apply xs-security.json
# changes (scopes, role templates, Role Collections) to the existing one.
sync_xsuaa_service() {
  if cf service "$XSUAA_SERVICE_NAME" >/dev/null 2>&1; then
    echo "Updating XSUAA service $XSUAA_SERVICE_NAME from xs-security.json..."
    cf update-service "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG"
  else
    echo "Creating XSUAA service $XSUAA_SERVICE_NAME from xs-security.json..."
    cf create-service xsuaa application "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG" --wait
  fi
}

# Public deployment only: state the accepted risk and ask for confirmation.
confirm_public_deployment() {
  echo "WARNING: deploying the PUBLIC showcase WITHOUT sign-in (manifest-public.yaml)." >&2
  echo "Anyone with the URL can approve drafts (writes prices to S/4), delete history," >&2
  echo "fetch the bound mailbox and spend AI Core tokens. It shares HANA records with" >&2
  echo "the private deployment. See docs/public-access.md." >&2
  if [[ "$ASSUME_YES" -eq 1 ]]; then
    return 0
  fi
  if [[ ! -t 0 ]]; then
    echo "Refusing to continue without a terminal; pass --yes to confirm." >&2
    exit 1
  fi
  local answer
  read -r -p "Type 'public' to continue: " answer
  if [[ "$answer" != "public" ]]; then
    echo "Aborted." >&2
    exit 1
  fi
}

# Public deployment only: the direct API route must refuse calls that do not
# come from the public approuter, and the router must answer as "public".
verify_public_deployment() {
  local direct_status router_body
  direct_status="$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 "$API_ROUTE/api/me" || true)"
  if [[ "$direct_status" != "403" ]]; then
    echo "ERROR: $API_ROUTE/api/me answered $direct_status instead of 403 without the proxy credential." >&2
    echo "Stop the public apps and check docs/public-access.md:" >&2
    echo "  cf stop $API_APP_NAME && cf stop $UI_APP_NAME" >&2
    exit 1
  fi
  echo "Direct API call without the proxy credential: 403 (expected)."
  router_body="$(curl -s --max-time 30 -H 'X-Requested-With: XMLHttpRequest' "https://$UI_HOST/api/me" || true)"
  if [[ "$router_body" != *'"user_id":"public"'* ]]; then
    echo "WARNING: https://$UI_HOST/api/me did not return the public identity yet; check 'cf logs $UI_APP_NAME --recent'." >&2
  else
    echo "Public router identity: public (expected)."
  fi
}

if [[ "$DEPLOY_TARGET" == "public" ]]; then
  confirm_public_deployment
fi

load_api_env_from_dotenv

FETCH_MAX_DAYS="${FETCH_MAX_DAYS:-7}"
AICORE_RESOURCE_GROUP="${AICORE_RESOURCE_GROUP:-default}"
S4_DESTINATION_NAME="${S4_DESTINATION_NAME:?Set S4_DESTINATION_NAME in api/.env or the environment}"
S4_CLIENT="${S4_CLIENT:-}"
S4_VERIFY="${S4_VERIFY:-true}"
BTP_DEST_DEBUG="${BTP_DEST_DEBUG:-false}"
PRICE_CHANGE_EXTRACTOR_MODEL="${PRICE_CHANGE_EXTRACTOR_MODEL:-gpt-4o-mini}"
PRICE_CHANGE_AGENT_MODEL="${PRICE_CHANGE_AGENT_MODEL:-gpt-5.4}"
PRICE_CHANGE_ATTACHMENT_EXTRACTOR_MODEL="${PRICE_CHANGE_ATTACHMENT_EXTRACTOR_MODEL:-$PRICE_CHANGE_AGENT_MODEL}"
PRICE_CHANGE_AGENT_REASONING_EFFORT="${PRICE_CHANGE_AGENT_REASONING_EFFORT:-low}"

assert_expected_cf_target
assert_bound_services_exist

# 1. private: create or update the XSUAA instance from xs-security.json. This
# also creates the $XSAPPNAME.User scope, the User role template and the
# email-price-classifier_User Role Collection in the subaccount.
# public: create the proxy credential service on first deploy (never printed).
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  "$PYTHON_BIN" "$SCRIPT_DIR/scripts/setup_local_bindings.py" public-proxy
else
  sync_xsuaa_service
fi

# 2. Build the UI for same-origin calls through the Application Router.
# VITE_API_BASE_URL="" means "call /api/* on the UI host". VITE_DEPLOY_TARGET
# selects the private CSRF flow or the public single-use tickets. No
# credential is compiled into the bundle.
echo "Building UI for production ($DEPLOY_TARGET)..."
(
  cd "$UI_DIR"
  VITE_DEPLOY_TARGET="$DEPLOY_TARGET" VITE_API_BASE_URL="" npm run build
)
rm -rf "$APPROUTER_DIR/resources"
cp -R "$UI_DIR/dist" "$APPROUTER_DIR/resources"

# 3. Push the API and the Application Router of the chosen manifest. Service
# bindings are declared in the manifest; only non-secret values are passed as
# variables. Note: You must be logged into Cloud Foundry before running this.
echo "Deploying applications ($(basename "$MANIFEST_FILE"))..."
cf push -f "$MANIFEST_FILE" --redact-env \
  --var api_route="$API_ROUTE" \
  --var ui_host="$UI_HOST" \
  --var fetch_max_days="$FETCH_MAX_DAYS" \
  --var aicore_resource_group="$AICORE_RESOURCE_GROUP" \
  --var s4_destination_name="$S4_DESTINATION_NAME" \
  --var s4_client="$S4_CLIENT" \
  --var s4_verify="$S4_VERIFY" \
  --var btp_dest_debug="$BTP_DEST_DEBUG" \
  --var extractor_model="$PRICE_CHANGE_EXTRACTOR_MODEL" \
  --var attachment_extractor_model="$PRICE_CHANGE_ATTACHMENT_EXTRACTOR_MODEL" \
  --var agent_model="$PRICE_CHANGE_AGENT_MODEL" \
  --var agent_reasoning_effort="$PRICE_CHANGE_AGENT_REASONING_EFFORT"

# 4. Optional non-credential runtime values.
restart_needed=0
for env_var in "${OPTIONAL_API_RUNTIME_ENV_VARS[@]}"; do
  if [[ -n "${!env_var-}" ]]; then
    set_cf_env_quietly "$API_APP_NAME" "$env_var" "${!env_var}"
    restart_needed=1
  fi
done
if [[ "$restart_needed" -eq 1 ]]; then
  echo "Restarting API app to apply runtime environment..."
  cf restart "$API_APP_NAME"
fi

if [[ "$DEPLOY_TARGET" == "public" ]]; then
  verify_public_deployment
  echo "Deployment finished (public)."
  echo "Public URL (no sign-in): https://$UI_HOST"
  echo "Stop after demos: cf stop $API_APP_NAME && cf stop $UI_APP_NAME"
else
  echo "Deployment finished (private)."
  echo "Sign-in URL: https://$UI_HOST"
  echo "Grant access by assigning the Role Collection email-price-classifier_User"
  echo "to each reviewer (BTP Cockpit > Security > Role Collections), for example:"
  echo "  btp assign security/role-collection email-price-classifier_User --to-user <user-email> --subaccount <subaccount-id>"
  echo "After the first deploy with bindings, remove the old secret variables once:"
  echo "  see 'Removing old credentials' in docs/service-bindings.md"
fi
