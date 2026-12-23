#!/bin/bash
#
# Deploy the Textile DPP Knowledge Graph cockpit to Cloud Foundry.
#
# Two deployments of the same code (docs/user-authentication.md,
# docs/public-access.md):
#
#   private (default)  manifest.yaml         SAP BTP sign-in (XSUAA) through the
#                                            Application Router; apps
#                                            textile-dpp-private and
#                                            textile-dpp-private-api.
#   public             manifest-public.yaml  open showcase WITHOUT sign-in
#                                            (ticket guard, proxy credential,
#                                            API allowlist); apps textile-dpp
#                                            and textile-dpp-api.
#
# Usage (from the repository root, after "cf login"):
#   ./deploy.sh                    # private deployment
#   ./deploy.sh private
#   ./deploy.sh public             # asks you to type "public" to confirm
#   ./deploy.sh public --yes       # non-interactive confirmation
#   AICORE_INSTANCE=my-ai-core ./deploy.sh private
#
# What it does, in order:
#   1. Reads ONLY non-secret settings from api/.env (AICORE_INSTANCE,
#      AICORE_RESOURCE_GROUP); a value set in the shell wins.
#   2. Checks that the AI Core instance and every service of the chosen
#      deployment listed in services.json exist (HANA, Cloud Logging, ...),
#      and stops when the UI or API route is also mapped to another app (for
#      example the former UI app textile-dpp-ui), printing the commands that
#      retire it.
#   3. Creates or updates the services the deployment owns: XSUAA from
#      xs-security.json (private), the public proxy credential (public) and
#      the usage-hash salt (both), through scripts/setup_local_bindings.py.
#   4. Removes credential variables left on the apps by earlier deployments
#      (API_KEY, HANA_*, AICORE_* client/secret/URLs, LOG_USER_HASH_SALT,
#      VITE_API_KEY): cf push never removes variables, and AICORE_* would hide
#      the AI Core binding.
#   5. Builds the UI for same-origin calls and copies it into
#      approuter/resources, then runs cf push --redact-env.
#   6. Public only: checks that a direct API call is refused (403).
#
# No secret is read, generated into a variable, passed to cf push or set with
# cf set-env: every credential is a service binding (docs/service-bindings.md).
#
# Prerequisites:
#   - cf login to the target space; Node.js and npm; python3 with tqdm and
#     python-dotenv (the project's .venv is used when present).
#   - One-time: the HANA user-provided service textile-dpp-hana, created with
#       .venv/bin/python scripts/setup_local_bindings.py hana-ups --with-schema
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/api/.env"
CF_APPS_DOMAIN="cfapps.eu10-005.hana.ondemand.com"
DEFAULT_AICORE_INSTANCE="aicore"
XSUAA_SERVICE_NAME="textile-dpp-xsuaa"
XSUAA_CONFIG="$SCRIPT_DIR/xs-security.json"
ROLE_COLLECTION="textile-dpp_User"

# Credential variables of earlier setups, removed from the apps before pushing.
LEGACY_API_VARS="API_KEY HANA_ADDRESS HANA_PORT HANA_USER HANA_PASSWORD HANA_ENCRYPT HANA_SCHEMA LOG_USER_HASH_SALT AICORE_AUTH_URL AICORE_CLIENT_ID AICORE_CLIENT_SECRET AICORE_BASE_URL"
LEGACY_UI_VARS="VITE_API_KEY VITE_API_BASE_URL VITE_APP_HOST"
# UI app of the setup before the Application Router (Vite preview server with
# the shared API key in its bundle); it served the route the public UI now uses.
LEGACY_UI_APP="textile-dpp-ui"

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
  PYTHON_BIN="python3"
fi

# --- Functions ---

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
    API_APP_NAME="textile-dpp-api"
    UI_APP_NAME="textile-dpp"
  else
    MANIFEST_FILE="$SCRIPT_DIR/manifest.yaml"
    API_APP_NAME="textile-dpp-private-api"
    UI_APP_NAME="textile-dpp-private"
  fi
  API_ROUTE="https://$API_APP_NAME.$CF_APPS_DOMAIN"
  UI_HOST="$UI_APP_NAME.$CF_APPS_DOMAIN"
}

# Read one NON-SECRET variable from api/.env (surrounding quotes removed).
# Only the allowlisted names below are ever read from the file.
read_env_var() {
  local var_name="$1"
  local value=""
  case "$var_name" in
    AICORE_INSTANCE|AICORE_RESOURCE_GROUP) ;;
    *) echo "read_env_var: $var_name is not an allowlisted setting" >&2; exit 1 ;;
  esac
  if [[ -f "$ENV_FILE" ]]; then
    value=$(grep "^${var_name}=" "$ENV_FILE" | head -1 | cut -d '=' -f2- || true)
  fi
  value="${value%\"}"
  value="${value#\"}"
  value="${value%\'}"
  value="${value#\'}"
  echo "$value"
}

# State the accepted risk and ask the operator to type "public" (or --yes).
confirm_public_deployment() {
  echo "WARNING: deploying the PUBLIC showcase WITHOUT sign-in (manifest-public.yaml)." >&2
  echo "Anyone with the URL can use EVERY operation of the cockpit (full parity):" >&2
  echo "  start KG imports, change field-source and criticality settings, upload and" >&2
  echo "  confirm quality reports, run batch exports, chat with the agent (AI Core" >&2
  echo "  tokens) and clear the usage history - on the SAME HANA data as the private" >&2
  echo "  deployment. Stop the apps after demos: cf stop textile-dpp-api && cf stop textile-dpp" >&2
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

# Stop early when the AI Core instance is missing or not an AI Core instance.
# The cf output is stored first: piping cf into "grep -q" lets grep close the
# pipe at the first match, cf then exits with SIGPIPE and, under pipefail, the
# check fails although the offering is correct.
check_aicore_instance() {
  local info
  if ! info=$(cf service "$AICORE_INSTANCE" 2>&1); then
    echo "Error: SAP AI Core service instance '$AICORE_INSTANCE' not found in the target space." >&2
    echo "Create it (offering aicore), or set AICORE_INSTANCE in api/.env or the shell." >&2
    exit 1
  fi
  if ! grep -Eq "^offering:[[:space:]]+aicore[[:space:]]*$" <<< "$info"; then
    echo "Error: service instance '$AICORE_INSTANCE' is not an SAP AI Core instance (offering aicore)." >&2
    exit 1
  fi
}

# Print the services.json instance names the chosen deployment needs and does
# NOT create itself (XSUAA, public proxy and usage salt are created below; the
# AI Core instance is checked separately).
required_service_names() {
  "$PYTHON_BIN" - "$SCRIPT_DIR/services.json" "$DEPLOY_TARGET" <<'PY'
import json
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
target = sys.argv[2]
created_by_deploy = {"xsuaa", "public-proxy", "usage-salt", "aicore"}
for kind, entry in config["services"].items():
    if kind in created_by_deploy:
        continue
    if target in entry.get("deployments", ["private", "public"]):
        print(entry["name"])
PY
}

check_required_services() {
  local name
  while IFS= read -r name; do
    [[ -n "$name" ]] || continue
    if ! cf service "$name" > /dev/null 2>&1; then
      echo "Error: service instance '$name' (services.json) not found in the target space." >&2
      if [[ "$name" == "textile-dpp-hana" ]]; then
        echo "Create it once with: $PYTHON_BIN scripts/setup_local_bindings.py hana-ups --with-schema" >&2
      fi
      exit 1
    fi
  done < <(required_service_names)
}

# Print the names of all apps mapped to the route <host>.<CF_APPS_DOMAIN>, one
# per line, read through the CF v3 API (read-only). Prints nothing when the
# route does not exist yet; prints "?" when the lookup itself fails.
route_app_names() {
  "$PYTHON_BIN" - "$1" "$CF_APPS_DOMAIN" <<'PY'
import json
import subprocess
import sys

host, domain = sys.argv[1], sys.argv[2]


def cf_curl(path):
    """Return the parsed JSON of a read-only ``cf curl`` call ({} when empty)."""
    output = subprocess.run(["cf", "curl", path], capture_output=True, text=True, check=True).stdout
    return json.loads(output) if output.strip() else {}


try:
    routes = cf_curl(f"/v3/routes?hosts={host}").get("resources", [])
    app_guids = []
    for route in routes:
        if route.get("url") != f"{host}.{domain}":
            continue
        for destination in cf_curl(f"/v3/routes/{route['guid']}/destinations").get("destinations", []):
            app_guids.append(destination["app"]["guid"])
    if app_guids:
        apps = cf_curl("/v3/apps?guids=" + ",".join(sorted(set(app_guids)))).get("resources", [])
        for app in apps:
            print(app["name"])
except (subprocess.CalledProcessError, ValueError, KeyError):
    print("?")
PY
}

# Stop before pushing when a route of this deployment is also mapped to
# another app (for example the former UI app textile-dpp-ui on the public
# textile-dpp route). The router would split requests between both apps: pages
# from one build ask for script files of the other, and the UI stays blank.
check_route_owners() {
  local host="$1"
  local expected_app="$2"
  local names other others=""
  names="$(route_app_names "$host")"
  if [[ "$names" == "?" ]]; then
    echo "WARNING: could not read the apps mapped to $host.$CF_APPS_DOMAIN; route check skipped." >&2
    return 0
  fi
  while IFS= read -r other; do
    [[ -n "$other" && "$other" != "$expected_app" ]] && others+="$other "
  done <<< "$names"
  if [[ -n "$others" ]]; then
    echo "Error: route $host.$CF_APPS_DOMAIN is also mapped to: $others" >&2
    echo "The router would split requests between $expected_app and these apps. Retire them first:" >&2
    for other in $others; do
      echo "  cf unmap-route $other $CF_APPS_DOMAIN --hostname $host" >&2
      echo "  cf stop $other      # or: cf delete $other, once it is no longer needed" >&2
    done
    exit 1
  fi
}

# Create the XSUAA instance on first deploy, or apply xs-security.json changes
# (scopes, role templates, Role Collections) to the existing one.
sync_xsuaa_service() {
  if cf service "$XSUAA_SERVICE_NAME" > /dev/null 2>&1; then
    cf update-service "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG" --wait
  else
    cf create-service xsuaa application "$XSUAA_SERVICE_NAME" -c "$XSUAA_CONFIG" --wait
  fi
}

# Remove credential variables an earlier deployment left on an existing app.
# Only variable NAMES are matched; values are never printed.
unset_legacy_vars() {
  local app="$1"
  local names="$2"
  local env_output var_name
  if ! env_output=$(cf env "$app" 2>/dev/null); then
    return 0  # first deployment of this app
  fi
  for var_name in $names; do
    if grep -q "^${var_name}:" <<< "$env_output"; then
      echo "Removing old variable $var_name from $app"
      cf unset-env "$app" "$var_name" > /dev/null
    fi
  done
}

# Build the SPA for same-origin /api calls and stage it for the approuter.
# npm ci installs exactly the versions of the committed ui/package-lock.json.
build_ui_into_approuter() {
  (cd "$SCRIPT_DIR/ui" && npm ci --no-audit --no-fund)
  (cd "$SCRIPT_DIR/ui" && VITE_DEPLOY_TARGET="$DEPLOY_TARGET" VITE_API_BASE_URL="" npm run build)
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

# --- Main Script ---

parse_deploy_target "$@"
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  confirm_public_deployment
fi

# 1. Non-secret settings (shell value wins over api/.env).
AICORE_INSTANCE="${AICORE_INSTANCE:-$(read_env_var AICORE_INSTANCE)}"
AICORE_INSTANCE="${AICORE_INSTANCE:-$DEFAULT_AICORE_INSTANCE}"
AICORE_RESOURCE_GROUP="${AICORE_RESOURCE_GROUP:-$(read_env_var AICORE_RESOURCE_GROUP)}"
if [[ -z "$AICORE_RESOURCE_GROUP" ]]; then
  echo "Error: AICORE_RESOURCE_GROUP is empty (api/.env or shell)." >&2
  echo "Set it to the AI Core resource group that holds the model deployments." >&2
  exit 1
fi
echo "Deployment: $DEPLOY_TARGET ($(basename "$MANIFEST_FILE")), apps $UI_APP_NAME and $API_APP_NAME"

# 2. Services that must already exist, and routes that no other app may share.
check_aicore_instance
check_required_services
check_route_owners "$UI_APP_NAME" "$UI_APP_NAME"
check_route_owners "$API_APP_NAME" "$API_APP_NAME"

# 3. Services this deployment owns.
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  "$PYTHON_BIN" "$SCRIPT_DIR/scripts/setup_local_bindings.py" public-proxy
else
  sync_xsuaa_service
fi
"$PYTHON_BIN" "$SCRIPT_DIR/scripts/setup_local_bindings.py" usage-salt

# 4. Old credential variables (cf push never removes them).
unset_legacy_vars "$API_APP_NAME" "$LEGACY_API_VARS"
unset_legacy_vars "$UI_APP_NAME" "$LEGACY_UI_VARS"

# 5. Build and push (only non-secret variables are passed).
build_ui_into_approuter
cf push -f "$MANIFEST_FILE" --redact-env \
  --var aicore_instance="$AICORE_INSTANCE" \
  --var aicore_resource_group="$AICORE_RESOURCE_GROUP"

# 6. Post-deployment checks and next steps.
if [[ "$DEPLOY_TARGET" == "public" ]]; then
  verify_public_deployment
else
  echo "Private URL (SAP BTP sign-in): https://$UI_HOST"
  echo "Assign the Role Collection $ROLE_COLLECTION to each user, e.g.:"
  echo "  btp assign security/role-collection $ROLE_COLLECTION --to-user <user-email> --subaccount <subaccount-id>"
  if cf app "$LEGACY_UI_APP" > /dev/null 2>&1; then
    echo "NOTE: the former UI app $LEGACY_UI_APP still exists (its bundle holds the old API"
    echo "key). Retire it before ./deploy.sh public, which serves the same route:"
    echo "  cf unmap-route $LEGACY_UI_APP $CF_APPS_DOMAIN --hostname textile-dpp"
    echo "  cf stop $LEGACY_UI_APP      # or: cf delete $LEGACY_UI_APP"
  fi
fi
echo "Deployment finished."
