#!/usr/bin/env bash
# Check deploy.sh without contacting Cloud Foundry: fake cf and npm binaries
# record what the script does.
#
# Run from the repository root:
#   bash tests/test_deploy_ui_build.sh
#
# Verifies that the script
#   - private (default): checks every service of services.json, syncs XSUAA
#     and pushes manifest.yaml with --redact-env, in that order,
#   - public: refuses without confirmation, creates the proxy credential
#     through setup_local_bindings.py, never touches XSUAA, pushes
#     manifest-public.yaml and verifies that the direct API call answers 403,
#   - builds the UI for same-origin calls (VITE_API_BASE_URL="") and copies it
#     into approuter/resources before the push,
#   - never passes a key or vars-file to cf push,
#   - stops before pushing when a service is missing or the UI build fails.

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
fixture="$(mktemp -d)"
trap 'rm -rf "$fixture"' EXIT
mkdir -p "$fixture/ui" "$fixture/approuter" "$fixture/bin" "$fixture/scripts"
cp "$repo_root/deploy.sh" "$repo_root/manifest.yaml" "$repo_root/manifest-public.yaml" \
  "$repo_root/services.json" "$repo_root/xs-security.json" "$fixture/"
# Stand-in for the credential helper: records the call, creates nothing.
cat > "$fixture/scripts/setup_local_bindings.py" <<'EOF'
import os, sys
with open(os.environ["CF_TEST_LOG"], "a", encoding="utf-8") as log:
    log.write("setup_local_bindings " + " ".join(sys.argv[1:]) + "\n")
EOF
cat > "$fixture/bin/curl" <<'EOF'
#!/usr/bin/env bash
# Direct API call: 403 (proxy credential missing); router call: public identity.
for argument in "$@"; do
  case "$argument" in
    *-api-new.*/api/me) printf '403'; exit 0 ;;
    https://*/api/me) printf '{"user_id":"public"}'; exit 0 ;;
  esac
done
EOF

cat > "$fixture/bin/npm" <<'EOF'
#!/usr/bin/env bash
if [ "${FAIL_BUILD:-}" = 1 ]; then exit 1; fi
mkdir -p dist
printf '%s|%s\n' "${VITE_API_BASE_URL-unset}" "${VITE_DEPLOY_TARGET-unset}" > dist/index.html
EOF
cat > "$fixture/bin/cf" <<'EOF'
#!/usr/bin/env bash
set -e
printf '%s\n' "$*" >> "$CF_TEST_LOG"
if [ "$1" = service ] && [ "${MISSING_SERVICE:-}" = "$2" ]; then exit 1; fi
if [ "$1" = push ]; then
  case " $* " in *" --redact-env "*) ;; *) echo "push without --redact-env" >&2; exit 1 ;; esac
  case " $* " in *"--var"*) echo "push with vars" >&2; exit 1 ;; esac
  grep -Fxq "|${EXPECT_TARGET:-private}" approuter/resources/index.html
fi
EOF
chmod +x "$fixture/bin/npm" "$fixture/bin/cf" "$fixture/bin/curl"

export PATH="$fixture/bin:$PATH" CF_TEST_LOG="$fixture/cf.log"

# Fail when the cf log contains a pattern. ("! grep" would not stop the script:
# set -e ignores commands negated with "!".)
refute_log() {
  if grep -q "$1" "$CF_TEST_LOG"; then
    echo "Unexpected cf call matching '$1':" >&2
    cat "$CF_TEST_LOG" >&2
    exit 1
  fi
}
cd "$fixture"

# 1. Successful private deployment.
bash deploy.sh > "$fixture/deploy.log"
grep -q '^service ai-core-internal-ai4u$' "$CF_TEST_LOG"
grep -q '^service ecn-impact-analysis-dashboard-hana$' "$CF_TEST_LOG"
grep -q '^update-service ecn-impact-analysis-dashboard-xsuaa -c ' "$CF_TEST_LOG"
tail -n 1 "$CF_TEST_LOG" | grep -q "^push -f $fixture/manifest.yaml --redact-env$"
refute_log 'public-proxy'

# 2. A missing service stops the deployment before the push.
: > "$CF_TEST_LOG"
if MISSING_SERVICE=ecn-impact-analysis-dashboard-hana bash deploy.sh > "$fixture/missing.log" 2>&1; then
  echo "Expected a missing service to stop deployment" >&2
  exit 1
fi
refute_log '^push'

# 3. A failed UI build stops the deployment before the push.
: > "$CF_TEST_LOG"
if FAIL_BUILD=1 bash deploy.sh > "$fixture/failure.log" 2>&1; then
  echo "Expected the failed local build to stop deployment" >&2
  exit 1
fi
refute_log '^push'

# 4. Public target: refused without a terminal confirmation or --yes.
: > "$CF_TEST_LOG"
if bash deploy.sh public < /dev/null > "$fixture/public-refused.log" 2>&1; then
  echo "Expected the public deployment to require confirmation" >&2
  exit 1
fi
[ ! -s "$CF_TEST_LOG" ]

# 5. Public target with --yes: proxy credential, no XSUAA, public manifest, 403 check.
: > "$CF_TEST_LOG"
EXPECT_TARGET=public bash deploy.sh public --yes > "$fixture/public.log" 2>&1
grep -q '^setup_local_bindings public-proxy$' "$CF_TEST_LOG"
refute_log 'xsuaa'
refute_log '^service ecn-impact-analysis-dashboard-public-proxy$'
tail -n 1 "$CF_TEST_LOG" | grep -q "^push -f $fixture/manifest-public.yaml --redact-env$"
grep -q 'Public URL (no sign-in): https://ecn-impact-analysis-dashboard-new.cfapps.eu10-005.hana.ondemand.com' "$fixture/public.log"

# 6. Unknown arguments are rejected before anything runs.
: > "$CF_TEST_LOG"
if bash deploy.sh staging > /dev/null 2>&1; then
  echo "Expected an unknown target to be rejected" >&2
  exit 1
fi
[ ! -s "$CF_TEST_LOG" ]
echo "Deployment script checks passed."
