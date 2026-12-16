#!/bin/bash
#
# Deploy the Textile DPP Knowledge Graph application to Cloud Foundry.
#
# What it does, in order:
#   1. Checks api/.env (AICORE_RESOURCE_GROUP and HANA credentials) and that the
#      SAP AI Core service instance AICORE_INSTANCE exists in the target space.
#   2. Generates a random API_KEY and reuses or generates LOG_USER_HASH_SALT.
#   3. Reads HANA credentials from api/.env and runs cf push. The manifest binds
#      the API to the AI Core instance, which provides the AI Core credentials.
#   4. Removes old AI Core credential variables from the API (they would hide
#      the binding), binds the API to SAP Cloud Logging, and restarts it.
#
# Prerequisites:
#   - You must be logged into Cloud Foundry before running this script.
#   - An SAP AI Core service instance (offering "aicore") in the target space
#     whose resource group has the model deployments the app uses. Its name is
#     AICORE_INSTANCE, taken from the shell (AICORE_INSTANCE=my-ai-core
#     ./deploy.sh), else from api/.env, else the default "aicore".
#   - The file api/.env must exist with AICORE_RESOURCE_GROUP and valid HANA
#     credentials (see api/.env.example). The AI Core client id and secret in
#     api/.env are only for local runs; deployments use the binding.
#
# Usage (from the repository root):
#   ./deploy.sh
#   AICORE_INSTANCE=my-ai-core ./deploy.sh
#

set -euo pipefail

# --- Configuration ---

ENV_FILE="api/.env"
APP_NAME=$(grep -m 1 '\- name:' manifest.yaml | awk '{print $3}')
# SAP AI Core service instance the API binds to (offering "aicore"). The binding
# supplies the AI Core credentials, so key rotations need no redeploy of secrets.
# A value set in the shell wins; otherwise step 1 reads it from api/.env and
# falls back to DEFAULT_AICORE_INSTANCE.
AICORE_INSTANCE="${AICORE_INSTANCE:-}"
DEFAULT_AICORE_INSTANCE="aicore"
# Credential variables of the old setup (copied service key). cf push does not
# remove env variables that were dropped from the manifest, and the AI Core SDK
# prefers them over the binding, so step 5 unsets them on the API.
LEGACY_AICORE_VARS="AICORE_AUTH_URL AICORE_CLIENT_ID AICORE_CLIENT_SECRET AICORE_BASE_URL"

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

# --- Main Script ---

# 1. Verify inputs
if [ ! -f "$ENV_FILE" ]; then
  echo "Error: $ENV_FILE not found. Please create it with the required credentials."
  echo "See api/.env.example for the expected format."
  exit 1
fi

AICORE_RESOURCE_GROUP=$(read_env_var "AICORE_RESOURCE_GROUP")
if [ -z "$AICORE_RESOURCE_GROUP" ]; then
  echo "Error: AICORE_RESOURCE_GROUP is empty in $ENV_FILE."
  echo "Set it to the AI Core resource group that holds the model deployments."
  exit 1
fi

# Resolve the AI Core instance name: shell variable, then api/.env, then default.
if [ -z "$AICORE_INSTANCE" ]; then
  AICORE_INSTANCE=$(read_env_var "AICORE_INSTANCE")
fi
AICORE_INSTANCE="${AICORE_INSTANCE:-$DEFAULT_AICORE_INSTANCE}"

# The API gets its AI Core credentials only from this binding: stop early when
# the instance is missing or is not an AI Core instance. The cf output is stored
# first and grep reads the variable: piping cf straight into "grep -q" lets grep
# close the pipe at the first match, cf then exits with SIGPIPE (141) and, under
# "set -o pipefail", the check fails although the offering is correct.
if ! AICORE_SERVICE_INFO=$(cf service "$AICORE_INSTANCE" 2>&1); then
  echo "Error: SAP AI Core service instance '$AICORE_INSTANCE' not found in the target space."
  echo "Create it (offering aicore), or set AICORE_INSTANCE=<instance name> in $ENV_FILE"
  echo "or run with AICORE_INSTANCE=<instance name> ./deploy.sh"
  exit 1
fi
if ! grep -Eq "^offering:[[:space:]]+aicore[[:space:]]*$" <<< "$AICORE_SERVICE_INFO"; then
  echo "Error: service instance '$AICORE_INSTANCE' is not an SAP AI Core instance (offering aicore)."
  exit 1
fi
echo "AI Core credentials come from the binding to '$AICORE_INSTANCE' (resource group from $ENV_FILE)."

# 2. Generate a secure, random API key
API_KEY=$(openssl rand -hex 32)
echo "Generated temporary API key for this deployment."

# 2b. Use the salt from api/.env for hashing user ids in persisted LLM usage
#     events, or generate one when absent so the deployed app never uses an
#     empty salt.
LOG_USER_HASH_SALT=$(read_env_var "LOG_USER_HASH_SALT")
if [ -z "$LOG_USER_HASH_SALT" ]; then
  LOG_USER_HASH_SALT=$(openssl rand -hex 16)
  echo "Generated a user-hash salt for this deployment."
fi

# 3. Read HANA credentials from api/.env. AICORE_RESOURCE_GROUP was read in
#    step 1; the AI Core credentials come from the binding to $AICORE_INSTANCE
#    declared in manifest.yaml.
echo "Reading credentials from $ENV_FILE..."

HANA_ADDRESS=$(read_env_var "HANA_ADDRESS")
HANA_PORT=$(read_env_var "HANA_PORT")
HANA_USER=$(read_env_var "HANA_USER")
HANA_PASSWORD=$(read_env_var "HANA_PASSWORD")
HANA_ENCRYPT=$(read_env_var "HANA_ENCRYPT")
# Optional; an empty value keeps the HANA_USER's own schema.
HANA_SCHEMA=$(read_env_var "HANA_SCHEMA")

# 4. Deploy the application
echo "Deploying application..."
cf push \
  --var api_key="$API_KEY" \
  --var log_user_hash_salt="$LOG_USER_HASH_SALT" \
  --var aicore_instance="$AICORE_INSTANCE" \
  --var aicore_resource_group="$AICORE_RESOURCE_GROUP" \
  --var hana_address="$HANA_ADDRESS" \
  --var hana_port="$HANA_PORT" \
  --var hana_user="$HANA_USER" \
  --var hana_password="$HANA_PASSWORD" \
  --var hana_encrypt="$HANA_ENCRYPT" \
  --var hana_schema="$HANA_SCHEMA"

# 5. Remove the old AI Core credential variables (left on the app by earlier
#    deployments; they would take precedence over the binding), bind the API to
#    SAP Cloud Logging, and restart it to pick up both changes.
echo "Removing old AI Core credential variables from $APP_NAME (if any)..."
for var_name in $LEGACY_AICORE_VARS; do
  if ! cf unset-env "$APP_NAME" "$var_name" > /dev/null; then
    echo "WARNING: could not unset $var_name on $APP_NAME. Check 'cf env $APP_NAME'"
    echo "and remove it by hand; while it is set it hides the AI Core binding."
  fi
done
echo "Binding $APP_NAME to Cloud Logging..."
cf bind-service "$APP_NAME" "Cloud Logging"

# 6. Restart the application to pick up the new service binding and env cleanup
echo "Restarting $APP_NAME..."
cf restart "$APP_NAME"

echo "Deployment finished."
