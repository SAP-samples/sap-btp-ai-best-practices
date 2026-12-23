#!/bin/bash
#
# Functions used by deploy.sh (sourced, not run directly).
#
# Usage inside deploy.sh (after SCRIPT_DIR is set):
#   source "$SCRIPT_DIR/scripts/deploy_functions.sh"
#   parse_deploy_target "$@"
#
# Check the syntax without deploying:
#   bash -n scripts/deploy_functions.sh
#
# Nothing here reads, prints or passes a credential: service credentials come
# from Cloud Foundry service bindings (docs/service-bindings.md) and the
# public proxy credential is created by scripts/setup_local_bindings.py
# without printing it.

# Non-secret settings that may be read from api/.env, with their defaults.
# Nothing else is ever read from that file.
#   AICORE_RESOURCE_GROUP  SAP AI Core resource group
#   AICORE_SERVICE_NAME    AI Core instance name; replaces the services.json placeholder
#   CF_APPS_DOMAIN         apps domain of the routes; empty = detect from the CF target
NON_SECRET_VARS=(AICORE_RESOURCE_GROUP AICORE_SERVICE_NAME CF_APPS_DOMAIN)
AICORE_RESOURCE_GROUP_DEFAULT="default"
AICORE_SERVICE_NAME_DEFAULT=""
CF_APPS_DOMAIN_DEFAULT=""

# Parses "[private | public] [--yes]" and sets the manifest and app names of
# the chosen deployment. The public showcase keeps the original app names;
# the private (sign-in) deployment uses the "-private" names. Routes are set
# later by set_deploy_routes, once the apps domain is known.
# Sets: DEPLOY_TARGET, ASSUME_YES, MANIFEST_FILE, API_APP_NAME, UI_APP_NAME.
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
    API_APP_NAME="sales-forecast-dashboard-api"
    UI_APP_NAME="sales-forecast-dashboard-ui"
  else
    MANIFEST_FILE="$SCRIPT_DIR/manifest.yaml"
    API_APP_NAME="sales-forecast-dashboard-private-api"
    UI_APP_NAME="sales-forecast-dashboard-private-ui"
  fi
}

# Detects the apps domain when CF_APPS_DOMAIN is empty: the first shared,
# non-internal domain of the targeted landscape (needs `cf login`).
# Sets: CF_APPS_DOMAIN. Exits when no domain can be found.
resolve_cf_apps_domain() {
  if [ -n "${CF_APPS_DOMAIN:-}" ]; then
    return 0
  fi
  CF_APPS_DOMAIN="$(cf curl "/v3/domains?per_page=200" 2>/dev/null | python3 -c '
import json, sys
try:
    resources = json.load(sys.stdin).get("resources", [])
except ValueError:
    resources = []
shared = [d["name"] for d in resources
          if not d.get("internal") and not (d.get("relationships", {}).get("organization", {}) or {}).get("data")]
print(shared[0] if shared else "")
' || true)"
  if [ -z "$CF_APPS_DOMAIN" ]; then
    echo "Error: could not detect the Cloud Foundry apps domain." >&2
    echo "       Run 'cf login' or set CF_APPS_DOMAIN in api/.env (e.g. cfapps.eu10.hana.ondemand.com)." >&2
    exit 1
  fi
  echo "Detected apps domain: $CF_APPS_DOMAIN"
}

# Sets the routes of the chosen deployment from the app names and the domain.
# Sets: API_ROUTE (https URL of the API), UI_HOST (host name of the UI).
set_deploy_routes() {
  API_ROUTE="https://$API_APP_NAME.$CF_APPS_DOMAIN"
  UI_HOST="$UI_APP_NAME.$CF_APPS_DOMAIN"
}

# States the accepted risk of the public showcase and asks the operator to
# type "public" (or pass --yes in non-interactive runs).
confirm_public_deployment() {
  echo "WARNING: deploying the PUBLIC showcase WITHOUT sign-in (manifest-public.yaml)." >&2
  echo "Anyone with the URL https://$UI_HOST can use EVERY operation of the app" >&2
  echo "(full parity): chat with the agent (spends AI Core tokens), regenerate the" >&2
  echo "dashboard data and run the regressor pipeline, on the same HANA data as the" >&2
  echo "private deployment. Stop the apps after demos (see docs/public-access.md)." >&2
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

# Reads one variable from $ENV_FILE and prints its value.
#   - Ignores commented lines (only an exact "NAME=" at line start matches).
#   - Accepts an optional leading "export ".
#   - Quoted values ("..." or '...'): returns the text between the quotes and
#     drops anything after the closing quote (e.g. an inline comment).
#   - Unquoted values: drops an inline " # comment" and surrounding spaces.
# Prints nothing if the file or the variable does not exist.
read_env_var() {
  local var_name="$1"
  local line value
  [ -f "$ENV_FILE" ] || return 0
  line=$(grep -E "^(export[[:space:]]+)?${var_name}=" "$ENV_FILE" | head -1 || true)
  value="${line#*=}"
  [ -z "$line" ] && value=""

  if [[ "$value" == \"* ]]; then
    value="${value#\"}"
    value="${value%%\"*}"
  elif [[ "$value" == \'* ]]; then
    value="${value#\'}"
    value="${value%%\'*}"
  else
    value="${value%%[[:space:]]#*}"
    # Trim trailing whitespace
    value="${value%"${value##*[![:space:]]}"}"
  fi
  printf '%s' "$value"
}

# Sets every NON_SECRET_VARS entry: shell value, else api/.env, else default.
load_non_secret_settings() {
  local var value default_name
  for var in "${NON_SECRET_VARS[@]}"; do
    if [ -z "${!var:-}" ]; then
      value=$(read_env_var "$var")
      default_name="${var}_DEFAULT"
      printf -v "$var" '%s' "${value:-${!default_name}}"
    fi
  done
}

# Prints the instance name of one service kind from services.json, or the
# AICORE_SERVICE_NAME setting for "aicore" when it is set.
#   $1: service kind, e.g. "aicore" or "hana".
service_name() {
  if [[ "$1" == "aicore" && -n "${AICORE_SERVICE_NAME:-}" ]]; then
    printf '%s\n' "$AICORE_SERVICE_NAME"
    return 0
  fi
  python3 - "$SERVICES_FILE" "$1" <<'PY'
import json, sys
services = json.load(open(sys.argv[1], encoding="utf-8"))["services"]
print(services[sys.argv[2]]["name"])
PY
}

# Fails unless the named service instance exists in the targeted space.
#   $1: service kind (for the message), $2: instance name.
require_service() {
  local kind="$1" name="$2"
  if [[ "$name" == *__* ]]; then
    echo "Error: services.json still has the placeholder '$name' for '$kind'." >&2
    echo "       Set it to the instance name shown by 'cf services'." >&2
    exit 1
  fi
  if ! cf service "$name" >/dev/null 2>&1; then
    echo "Error: service instance '$name' ($kind) not found in the targeted space." >&2
    echo "       See docs/service-bindings.md for how to create it." >&2
    exit 1
  fi
}

# Creates the XSUAA instance on the first deployment, or applies changes of
# xs-security.json (scopes, role templates, Role Collections) to it. The
# __CF_APPS_DOMAIN__ placeholder in the redirect URIs is replaced with
# CF_APPS_DOMAIN in a temporary copy, which is removed afterwards.
#   $1: XSUAA instance name.
sync_xsuaa_service() {
  local name="$1" render_dir config
  render_dir="$(mktemp -d)"
  config="$render_dir/xs-security.json"
  sed "s/__CF_APPS_DOMAIN__/$CF_APPS_DOMAIN/g" "$XSUAA_CONFIG" > "$config"
  if cf service "$name" >/dev/null 2>&1; then
    echo "Updating XSUAA instance '$name' from xs-security.json..."
    cf update-service "$name" -c "$config" --wait
  else
    echo "Creating XSUAA instance '$name' from xs-security.json..."
    cf create-service xsuaa application "$name" -c "$config" --wait
  fi
  rm -rf "$render_dir"
}

# Builds the SPA for same-origin /api calls (VITE_API_BASE_URL="") and stages
# it as the Application Router's static resources.
#   $1: deployment target, "private" (CSRF flow) or "public" (single-use tickets).
build_ui_into_approuter() {
  local target="${1:-private}"
  echo "Building the UI (target: $target)..."
  # npm ci needs a lockfile; package-lock.json is gitignored in this repo, so a
  # fresh clone falls back to npm install.
  local install_command="install"
  [ -f "$SCRIPT_DIR/ui/package-lock.json" ] && install_command="ci"
  (cd "$SCRIPT_DIR/ui" && npm "$install_command" --no-audit --no-fund && VITE_DEPLOY_TARGET="$target" VITE_API_BASE_URL="" npm run build)
  rm -rf "$SCRIPT_DIR/approuter/resources"
  cp -R "$SCRIPT_DIR/ui/dist" "$SCRIPT_DIR/approuter/resources"
  # The bundle must never carry a credential (docs/user-authentication.md).
  if grep -rEqi "x[-]api[-]key|api[_]key|proxy[_]token|x-public-proxy[-]token" "$SCRIPT_DIR/approuter/resources"; then
    echo "Error: the built UI contains a credential-like string; aborting." >&2
    exit 1
  fi
}

# Python interpreter with the project dependencies (tqdm for the setup script).
python_bin() {
  if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    printf '%s' "$SCRIPT_DIR/.venv/bin/python"
  else
    printf '%s' "python3"
  fi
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
