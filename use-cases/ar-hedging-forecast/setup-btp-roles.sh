#!/bin/bash
#
# Manage SAP BTP XSUAA roles and Role Collections for this application.
#
# Roles, scopes, role templates and default role collections are declared in
# xs-security.json. When you create or update the XSUAA service instance with
# that file, SAP BTP automatically provisions those roles and role collections
# in your subaccount.
#
# This script can be run standalone (to sync xs-security.json changes, inspect
# roles, create extra role collections, or assign/unassign users) and is also
# called by ./deploy.sh private.
#
# Usage:
#   ./setup-btp-roles.sh sync
#       Create or update the XSUAA service instance in Cloud Foundry from
#       xs-security.json (provisions/updates all scopes, role templates and
#       role collections automatically in BTP).
#
#   ./setup-btp-roles.sh status
#       Print the scopes, role templates and role collections declared in
#       xs-security.json and check the XSUAA service instance in CF.
#
#   ./setup-btp-roles.sh assign <email> --role-collection <name> [--subaccount <id>] [--idp <origin>]
#       Assign a Role Collection to a user via the btp CLI (--role-collection is required).
#
#   ./setup-btp-roles.sh unassign <email> --role-collection <name> [--subaccount <id>] [--idp <origin>]
#       Remove a Role Collection from a user via the btp CLI.
#
#   ./setup-btp-roles.sh create-bp-company <COMPANY_CODE> [--app-id <xsuaa-app-id>] [--subaccount <subaccount-GUID>]
#       Create the Business Partner role "BP_<CODE>" (static CompanyCode
#       attribute) and the Role Collection "<xsappname>_BP_<CODE>" for one
#       company code. Business Partners only see the company codes of the
#       role collections assigned to them.
#
#   ./setup-btp-roles.sh create-collection <name> [--role <role-name>] [--role-template <template>] [--app-id <xsuaa-app-id>] [--description <text>] [--subaccount <id>]
#       Create a new Role Collection in BTP and attach one of this app's roles
#       to it (useful when you want separate user lists per team or site).
#
# Prerequisites:
#   - For sync / status: cf CLI logged in to target org & space (cf login).
#   - For assign / unassign / create-collection / create-bp-company: btp CLI logged in (btp login --sso).
#   - Node.js or Python 3 (used to parse xs-security.json safely).
#

set -euo pipefail

# --- Configuration ---

XSUAA_INSTANCE="${XSUAA_INSTANCE:-ar-cash-forecast-xsuaa}"
XSUAA_DESCRIPTOR="${XSUAA_DESCRIPTOR:-xs-security.json}"
MANIFEST="${MANIFEST:-manifest.yaml}"

# --- Helpers ---

usage() {
  sed -n '3,43p' "$0" | sed 's/^# \{0,1\}//'
}

require_file() {
  local path="$1"
  if [ ! -f "$path" ]; then
    echo "Error: required file '$path' not found." >&2
    exit 1
  fi
}

require_cmd() {
  local cmd="$1"
  if ! command -v "$cmd" > /dev/null 2>&1; then
    echo "Error: '$cmd' CLI is not installed or not in PATH." >&2
    exit 1
  fi
}

# Run a small JSON inspection helper using python3 or node (whichever is available).
json_query() {
  local expr="$1"
  if command -v node > /dev/null 2>&1; then
    node -e "
      const fs = require('fs');
      const data = JSON.parse(fs.readFileSync(process.argv[1], 'utf8'));
      const result = (${expr})(data);
      if (result !== undefined && result !== null) console.log(result);
    " "$XSUAA_DESCRIPTOR"
  elif command -v python3 > /dev/null 2>&1; then
    python3 -c "
import json, sys
data = json.load(open(sys.argv[1], encoding='utf-8'))
mode = sys.argv[2]
if mode == 'validate':
    assert isinstance(data.get('xsappname'), str) and data['xsappname'], 'xsappname is required'
elif mode == 'xsappname':
    print(data.get('xsappname', ''))
elif mode == 'summary':
    print('xsappname:        ' + str(data.get('xsappname', '')))
    print('scopes:           ' + ', '.join(s.get('name', '') for s in data.get('scopes', [])))
    print('role-templates:   ' + ', '.join(r.get('name', '') for r in data.get('role-templates', [])))
    print('role-collections: ' + ', '.join(c.get('name', '') for c in data.get('role-collections', [])))
    uris = (data.get('oauth2-configuration') or {}).get('redirect-uris') or []
    print('redirect-uris:    ' + ', '.join(uris))
" "$XSUAA_DESCRIPTOR" "$2"
  else
    echo "Error: either 'node' or 'python3' is required to read $XSUAA_DESCRIPTOR." >&2
    exit 1
  fi
}

validate_descriptor() {
  require_file "$XSUAA_DESCRIPTOR"
  if command -v node > /dev/null 2>&1; then
    json_query 'd => { if (!d.xsappname) throw new Error("xsappname is required"); }' "validate"
  else
    json_query "" "validate"
  fi
}

get_xsappname() {
  if command -v node > /dev/null 2>&1; then
    json_query 'd => d.xsappname || ""' "xsappname"
  else
    json_query "" "xsappname"
  fi
}

print_descriptor_summary() {
  if command -v node > /dev/null 2>&1; then
    json_query 'd => [
      "xsappname:        " + (d.xsappname || ""),
      "scopes:           " + (d.scopes || []).map(s => s.name).join(", "),
      "role-templates:   " + (d["role-templates"] || []).map(r => r.name).join(", "),
      "role-collections: " + (d["role-collections"] || []).map(c => c.name).join(", "),
      "redirect-uris:    " + ((d["oauth2-configuration"] && d["oauth2-configuration"]["redirect-uris"]) || []).join(", ")
    ].join("\n")' "summary"
  else
    json_query "" "summary"
  fi
}

# Check that xs-security.json redirect-uris include the Cloud Foundry apps domain
# from manifest.yaml (if manifest.yaml is present).
check_redirect_domain() {
  if [ ! -f "$MANIFEST" ]; then
    return 0
  fi
  local first_route domain
  first_route=$(grep -m 1 -E '^[[:space:]]*-[[:space:]]*route:[[:space:]]*' "$MANIFEST" | sed -E 's/.*route:[[:space:]]*//' | tr -d '[:space:]' || true)
  if [ -z "$first_route" ]; then
    return 0
  fi
  domain="${first_route#*.}"
  if [ -n "$domain" ] && ! grep -q "https://\*\.${domain}/\*\*" "$XSUAA_DESCRIPTOR"; then
    echo "Error: $XSUAA_DESCRIPTOR has no redirect URI for the apps domain '$domain'." >&2
    echo "Set oauth2-configuration.redirect-uris to [\"https://*.${domain}/**\"]." >&2
    exit 1
  fi
}

# Print the XSUAA application ID of this app (e.g. "ar-cash-forecast!t12345").
# Usage: app_id=$(lookup_app_id "<subaccount-id or empty>")
# Progress messages go to stderr so only the ID is captured.
lookup_app_id() {
  local subaccount="$1"
  local xsappname list_args apps_json app_id
  xsappname=$(get_xsappname)
  list_args=("--format" "json" "list" "security/app")
  if [ -n "$subaccount" ]; then
    list_args+=("--subaccount" "$subaccount")
  fi
  echo "Looking up XSUAA application ID for '$xsappname'..." >&2
  # Stop with btp's own message (e.g. "Unknown session. Please log in.")
  # instead of failing later while parsing an empty answer.
  local err_file
  err_file=$(mktemp)
  if ! apps_json=$(btp "${list_args[@]}" 2>"$err_file"); then
    echo "Error: 'btp list security/app' failed:" >&2
    cat "$err_file" >&2
    printf '%s\n' "$apps_json" >&2
    rm -f "$err_file"
    echo "Log in with 'btp login --sso'. --subaccount expects the subaccount ID (GUID), not its display name." >&2
    exit 1
  fi
  rm -f "$err_file"
  # The btp CLI returns the field as "appid" (e.g. "ar-cash-forecast!t12345");
  # "appId" is accepted too for other CLI versions.
  if command -v node > /dev/null 2>&1; then
    app_id=$(printf '%s' "$apps_json" | node -e "
      const apps = JSON.parse(require('fs').readFileSync(0, 'utf8'));
      const prefix = process.argv[1] + '!t';
      const ids = (Array.isArray(apps) ? apps : []).map(a => a.appid || a.appId || '');
      const match = ids.find(id => id.startsWith(prefix));
      if (match) console.log(match);
    " "$xsappname")
  else
    app_id=$(printf '%s' "$apps_json" | python3 -c "
import json, sys
apps = json.load(sys.stdin)
prefix = sys.argv[1] + '!t'
for app in (apps if isinstance(apps, list) else []):
    aid = app.get('appid') or app.get('appId') or ''
    if aid.startswith(prefix):
        print(aid)
        break
" "$xsappname")
  fi
  if [ -z "$app_id" ]; then
    echo "Error: could not find an XSUAA application starting with '${xsappname}!t'." >&2
    echo "Run './setup-btp-roles.sh sync' first, or pass --app-id explicitly." >&2
    exit 1
  fi
  echo "Found XSUAA app ID: $app_id" >&2
  printf '%s\n' "$app_id"
}

# --- Subcommands ---

cmd_sync() {
  validate_descriptor
  check_redirect_domain
  require_cmd cf

  echo "XSUAA descriptor ($XSUAA_DESCRIPTOR):"
  print_descriptor_summary
  echo

  if cf service "$XSUAA_INSTANCE" > /dev/null 2>&1; then
    echo "Updating XSUAA service instance '$XSUAA_INSTANCE' from $XSUAA_DESCRIPTOR..."
    cf update-service "$XSUAA_INSTANCE" -c "$XSUAA_DESCRIPTOR" --wait
  else
    echo "Creating XSUAA service instance '$XSUAA_INSTANCE' from $XSUAA_DESCRIPTOR..."
    cf create-service xsuaa application "$XSUAA_INSTANCE" -c "$XSUAA_DESCRIPTOR" --wait
  fi

  echo
  echo "XSUAA roles and Role Collections are now synced in SAP BTP."
  echo "Grant access with:"
  echo "  ./setup-btp-roles.sh assign <user-email> --role-collection ar-cash-forecast_HedgeManager"
  echo "Business Partners need one role collection per company code:"
  echo "  ./setup-btp-roles.sh create-bp-company <COMPANY_CODE>"
}

cmd_status() {
  validate_descriptor
  echo "=== Local descriptor ($XSUAA_DESCRIPTOR) ==="
  print_descriptor_summary
  echo
  echo "=== Cloud Foundry XSUAA service ($XSUAA_INSTANCE) ==="
  if command -v cf > /dev/null 2>&1; then
    cf service "$XSUAA_INSTANCE" || echo "(Service '$XSUAA_INSTANCE' not found or not logged into cf.)"
  else
    echo "(cf CLI not installed)"
  fi
}

cmd_assign_or_unassign() {
  local action="$1"
  shift
  validate_descriptor
  require_cmd btp

  if [ $# -lt 1 ]; then
    echo "Error: missing user email." >&2
    echo "Usage: ./setup-btp-roles.sh $action <email> --role-collection <name> [--subaccount <id>] [--idp <origin>]" >&2
    exit 1
  fi

  local email="$1"
  shift
  # No default role collection: the descriptor lists HedgeManager first, and a
  # silent default could grant the wrong role. The caller must name it.
  local role_collection subaccount idp
  role_collection=""
  subaccount=""
  idp=""

  while [ $# -gt 0 ]; do
    case "$1" in
      --role-collection)
        role_collection="${2:-}"
        shift 2
        ;;
      --subaccount)
        subaccount="${2:-}"
        shift 2
        ;;
      --idp|--of-idp)
        idp="${2:-}"
        shift 2
        ;;
      *)
        echo "Error: unknown option '$1'." >&2
        exit 1
        ;;
    esac
  done

  if [ -z "$role_collection" ]; then
    echo "Error: --role-collection is required (e.g. ar-cash-forecast_BP_<COMPANY_CODE> or ar-cash-forecast_HedgeManager)." >&2
    exit 1
  fi

  local user_flag="--to-user"
  if [ "$action" = "unassign" ]; then
    user_flag="--from-user"
  fi

  local args=("$action" "security/role-collection" "$role_collection" "$user_flag" "$email")
  if [ -n "$subaccount" ]; then
    args+=("--subaccount" "$subaccount")
  fi
  if [ -n "$idp" ]; then
    args+=("--of-idp" "$idp")
  fi

  echo "Running: btp ${args[*]}"
  btp "${args[@]}"
}

cmd_create_collection() {
  validate_descriptor
  require_cmd btp

  if [ $# -lt 1 ]; then
    echo "Error: missing Role Collection name." >&2
    echo "Usage: ./setup-btp-roles.sh create-collection <name> [--role <role>] [--role-template <template>] [--app-id <id>] [--description <text>] [--subaccount <id>]" >&2
    exit 1
  fi

  local rc_name="$1"
  shift
  local role_name="User"
  local role_template=""
  local app_id=""
  local description="Access to $(get_xsappname)"
  local subaccount=""

  while [ $# -gt 0 ]; do
    case "$1" in
      --role)
        role_name="${2:-}"
        shift 2
        ;;
      --role-template)
        role_template="${2:-}"
        shift 2
        ;;
      --app-id)
        app_id="${2:-}"
        shift 2
        ;;
      --description)
        description="${2:-}"
        shift 2
        ;;
      --subaccount)
        subaccount="${2:-}"
        shift 2
        ;;
      *)
        echo "Error: unknown option '$1'." >&2
        exit 1
        ;;
    esac
  done

  role_template="${role_template:-$role_name}"

  # Discover the XSUAA application ID when --app-id is not supplied.
  if [ -z "$app_id" ]; then
    app_id=$(lookup_app_id "$subaccount")
  fi

  local create_args=("create" "security/role-collection" "$rc_name" "--description" "$description")
  local add_args=("add" "security/role" "$role_name" "--to-role-collection" "$rc_name" "--of-app" "$app_id" "--of-role-template" "$role_template")
  if [ -n "$subaccount" ]; then
    create_args+=("--subaccount" "$subaccount")
    add_args+=("--subaccount" "$subaccount")
  fi

  echo "Running: btp ${create_args[*]}"
  btp "${create_args[@]}"
  echo "Running: btp ${add_args[*]}"
  btp "${add_args[@]}"
  echo
  echo "Role Collection '$rc_name' created with role '$role_name' ($app_id)."
  echo "Assign users with:"
  echo "  ./setup-btp-roles.sh assign <user-email> --role-collection \"$rc_name\"${subaccount:+ --subaccount \"$subaccount\"}"
}

# Create the Business Partner role and role collection for one company code.
# The role is built from the BusinessPartner role template with a static
# CompanyCode attribute value, so users of this collection only see that code.
cmd_create_bp_company() {
  validate_descriptor
  require_cmd btp

  if [ $# -lt 1 ]; then
    echo "Error: missing company code." >&2
    echo "Usage: ./setup-btp-roles.sh create-bp-company <COMPANY_CODE> [--app-id <id>] [--subaccount <id>]" >&2
    exit 1
  fi

  local company_code
  company_code=$(printf '%s' "$1" | tr '[:lower:]' '[:upper:]')
  shift
  if ! printf '%s' "$company_code" | grep -Eq '^[A-Z0-9_]{1,10}$'; then
    echo "Error: company code '$company_code' must be 1-10 letters, digits or '_'." >&2
    exit 1
  fi

  local app_id="" subaccount=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --app-id)
        app_id="${2:-}"
        shift 2
        ;;
      --subaccount)
        subaccount="${2:-}"
        shift 2
        ;;
      *)
        echo "Error: unknown option '$1'." >&2
        exit 1
        ;;
    esac
  done

  if [ -z "$app_id" ]; then
    app_id=$(lookup_app_id "$subaccount")
  fi

  local role_name="BP_${company_code}"
  local rc_name
  rc_name="$(get_xsappname)_BP_${company_code}"

  # btp expects the role attributes in a JSON file.
  local attr_file
  attr_file=$(mktemp)
  cat > "$attr_file" <<JSON
[
  {
    "attributeName": "CompanyCode",
    "attributeValueOrigin": "static",
    "attributeValues": ["${company_code}"]
  }
]
JSON

  local sa_args=()
  if [ -n "$subaccount" ]; then
    sa_args=("--subaccount" "$subaccount")
  fi

  local role_args=("create" "security/role" "$role_name" "--of-app" "$app_id" "--of-role-template" "BusinessPartner" "--description" "Business Partner for company code ${company_code}" "--attributes" "$attr_file" ${sa_args[@]+"${sa_args[@]}"})
  local rc_args=("create" "security/role-collection" "$rc_name" "--description" "AR Cash Forecast - Business Partners of company code ${company_code}" ${sa_args[@]+"${sa_args[@]}"})
  local add_args=("add" "security/role" "$role_name" "--to-role-collection" "$rc_name" "--of-app" "$app_id" "--of-role-template" "BusinessPartner" ${sa_args[@]+"${sa_args[@]}"})

  echo "Running: btp ${role_args[*]}"
  if ! btp "${role_args[@]}"; then
    rm -f "$attr_file"
    exit 1
  fi
  rm -f "$attr_file"
  echo "Running: btp ${rc_args[*]}"
  btp "${rc_args[@]}"
  echo "Running: btp ${add_args[*]}"
  btp "${add_args[@]}"
  echo
  echo "Role '$role_name' (CompanyCode=${company_code}) and Role Collection '$rc_name' created."
  echo "Assign Business Partners of ${company_code} with:"
  echo "  ./setup-btp-roles.sh assign <user-email> --role-collection \"$rc_name\"${subaccount:+ --subaccount \"$subaccount\"}"
}

# --- Main ---

SUBCOMMAND="${1:-sync}"
case "$SUBCOMMAND" in
  sync)
    shift || true
    cmd_sync "$@"
    ;;
  status|show)
    shift || true
    cmd_status "$@"
    ;;
  assign)
    shift
    cmd_assign_or_unassign "assign" "$@"
    ;;
  unassign)
    shift
    cmd_assign_or_unassign "unassign" "$@"
    ;;
  create-collection)
    shift
    cmd_create_collection "$@"
    ;;
  create-bp-company)
    shift
    cmd_create_bp_company "$@"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    echo "Error: unknown command '$SUBCOMMAND'." >&2
    echo
    usage >&2
    exit 1
    ;;
esac
