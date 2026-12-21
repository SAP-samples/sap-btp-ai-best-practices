# Production Wheel Optimization Workspace

This repository contains an auditable Python prototype for redesigning recurring
production-wheel subgroups. It groups FINIs within a plant/SEFI block and
compares inventory coverage with an expected within-group changeover proxy.

It is **not** a detailed production scheduler. It does not choose production
dates, orders, physical lines, tanks, labor, cleaning sequences, or capacity,
and it performs no SAP/APO write-back.

The application uses immutable HANA datasets and durable HANA jobs/results. Users
upload a workbook, review deterministic extraction and publish a dataset, then
configure and explore optimization through the dashboard or the LangGraph ReAct
agent. The mathematical optimizer remains in `api/production_wheel/`; the shared
application services live in `api/app/workspace/`.

Start with [workspace setup and operations](docs/workspace-runs-and-operations.md),
[dataset imports](docs/dataset-import.md), [agent tools](docs/agent-workspace-tools.md),
[analytical contracts](docs/optimizer-analytics.md), and the
[two-page UI guide](docs/optimizer-workspace-ui.md). Uploaded source workbooks are
retained as HANA artifacts. Local CSV bundles remain supported for explicit
historical import, export and legacy offline regression workflows.

## Current result: greenfield Pareto frontier

The recommended workflow is baseline-independent. Weekly and biweekly FINIs are
admitted from production frequency and current planning primitives; historical
groups are optional post-solve comparison evidence only. The optimizer uses
`CUSTOMER_OPERATIONAL_VOLUME_FAMILIES_V1` in `FLEXIBLE` mode and exposes
demand-weighted coverage and `J_CH` as separate axes.

The measured V8 run generated 693,187 candidates across 40 complete and six
restricted plant/SEFI pools. It used two isolated block workers, built one
persistent model per block (46 instead of 230), retained 175 nondominated block
partitions, and coordinated five global `J_CH` epsilon points:

| Point | Demand-weighted days | `J_CH` | Groups | Singletons | Median | P90 | Violations | Proof |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1, `J_CH` anchor | 46.5908 | 0.0000 | 794 | 794 | 283.21 | 2,865.13 | 373 | runtime-limited |
| 2 | 17.7231 | 55.8210 | 300 | 133 | 35.66 | 254.92 | 25 | runtime-limited |
| 3 | 15.0117 | 111.6109 | 253 | 91 | 33.71 | 255.81 | 29 | runtime-limited |
| 4 | 14.0473 | 166.4935 | 238 | 89 | 41.05 | 340.84 | 48 | runtime-limited |
| 5, coverage anchor | 13.5375 | 224.4136 | 229 | 95 | 42.52 | 502.68 | 62 | runtime-limited |

All five portfolios pass independent exact-cover, structural, PV/lot, matrix,
coverage, and `J_CH` validation with status `VALID_PARETO_POINT`. The two
endpoints match their single-objective anchors, and no reported point is
dominated by another reported point.

Every V8 point remains runtime-limited because at least one selected block
option did not close. The optional historical comparison is 21.0289
demand-weighted days and `J_CH` 33.6545; no delivered greenfield point dominates
it on both axes. The five samples jump from `J_CH=0` to `J_CH=55.821`, so the
balanced external region near `J_CH=33` was not sampled. These are valid
decision alternatives, not “improvements” or global optima.

The comparable V8 frontier phase took 231.33 seconds versus 466.27 seconds for
the earlier delivered fixed-grid artifact. The strict current-ruleset block A/B
reduced 10.27 seconds to 7.81 seconds, five builds to one, and eight HiGHS calls
to five. See the [V8 runtime benchmark](docs/greenfield-runtime-benchmark-v8.md)
for timing boundaries, the earlier-ruleset caveat, deep-block memory results,
and external comparisons.

Read the full [greenfield Pareto feature documentation](docs/greenfield-pareto-optimization.md)
for admission rules, equations, epsilon semantics, artifacts, proof labels,
current results, limitations, and test commands.

The former baseline-constrained one-block modes remain available only for
comparison/regression when a complete historical wheel exists. Their V5
results and proof boundary are documented in
[`docs/baseline-constrained-optimization.md`](docs/baseline-constrained-optimization.md).

## Prerequisites and installation

- Python 3.12; development was validated with Python 3.12.9.
- The primary production workbook and optional enrichment workbook under `data/`.
- No commercial solver license is required; Pyomo uses HiGHS.

From the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r api/requirements.txt
```

The optimizer is a top-level package under `api/` (no console script). Run every
command from the `api/` directory using the module form:

```bash
cd api
../.venv/bin/python -m production_wheel.cli --help
```

> Legacy note: the CLI examples further down use the old
> `.venv/bin/production-wheel …` console script, which no longer exists. Run each
> one as `../.venv/bin/python -m production_wheel.cli …` from the `api/` directory.
> `--run-directory` / `--output-directory` paths such as `prototype/output/...`
> are relative to the repository root, so prefix them with `../` from `api/`.

## Testing the optimizer (Tier 1) and the agent (Tier 2)

The optimizer and the orchestrating agent both live under `api/`; run all
commands from the `api/` directory with the repo-root `.venv`.

### Tier 0 — automated tests (no credentials, no LLM)

```bash
cd api
../.venv/bin/python -m pytest tests -q
```

Covers the optimizer (including the golden current-snapshot test), the per-plant
group-size cap, the typed constraint compiler, the async job runner, and the
agent tool implementations.

### Tier 1 — the optimizer directly (no LLM)

This legacy offline CLI exercises the optimizer directly. The application worker
uses the same optimizer with canonical inputs loaded from HANA. Print the capability contract, then run a small constrained,
scoped Pareto solve against the frozen snapshot:

```bash
cd api
../.venv/bin/python -m production_wheel.cli capabilities

cat > /tmp/req.json <<'JSON'
{"config": {"scenario_id": "probe", "coverage_mode": "PARETO", "matrix_mode": "FLEXIBLE",
            "versions": {"matrix_version": "CUSTOMER_OPERATIONAL_VOLUME_FAMILIES_V1"}},
 "scope": [{"plant": "PL01", "sefi": "4000001"}],
 "constraints": [{"kind": "max_group_size", "constraint_id": "c1",
                  "scope": {"plant": "PL01", "sefi": "4000001"}, "maximum": 3,
                  "approval_status": "approved"}]}
JSON

../.venv/bin/python -m production_wheel.cli solve \
  --run-directory ../prototype/output/current-snapshot \
  --request /tmp/req.json \
  --frontier-points 4 --per-block-total-seconds 30 \
  --output-directory /tmp/probe-out
```

This prints the frontier directory, the applied constraints, and the validation
result. The `solve --request <SolveRequest.json>` path validates the request,
compiles the typed constraints (solve scope, per-plant caps, must/cannot-link,
fixed/allowed PV, required lines), then runs the PARETO frontier. To start from a
fresh workbook instead of the snapshot, run `extract` first (see "Basic workflow").

### Tier 2 — the HANA workspace and agent

Configure the existing HANA and SAP AI Core provider settings in `api/.env`.
Set `AUTH_MODE=local` there (as in `api/.env.example`). On a laptop the API then accepts every request as the user `local-developer`, because there is no SAP BTP sign-in; see [user authentication](docs/user-authentication.md).
The local API starts an optimizer worker automatically. For production or a separate worker, use `WORKSPACE_EMBEDDED_WORKER=false` and `python -m app.workspace worker` following the
[operating instructions](docs/workspace-runs-and-operations.md). The runtime
creates and validates its required tables in the HANA user's current schema.
Upload and publish a dataset in the UI before asking the agent to optimize it.

```bash
cd api
../.venv/bin/python -m app.workspace check-hana
../.venv/bin/python -m app.agent skills-list
../.venv/bin/python -m app.agent ask \
  "List the published datasets, then prepare and validate a draft for dataset <dataset-id> scoped to plant PL01, SEFI 4000001, with a group cap of 3 and three frontier points. Do not launch it." \
  --context-id demo
```

Each standalone `ask` invocation is independent, so include an explicit dataset
ID when the request needs one. An explicit
launch instruction submits the current validated draft revision and returns a
run ID. The independent worker continues after chat disconnects; status tools
return immediately. Results, retained options and source lineage are read from
HANA. Browser chat turns exist only in the current page session and are not
written to HANA. The agent does not accept workbook paths, raw SQL, Python or
unrestricted solver flags. See [all 15 tools](docs/agent-workspace-tools.md).

#### Resetting the HANA workspace storage

After a change to the table/column contract (`api/app/workspace/columns.json`)
the workspace tables can be rebuilt from scratch. The reset script lists every
`PRODUCTION_WHEEL_*` table in the HANA user's current schema and drops them only
with `--confirm`; other tables in the schema are never touched. Dropping is
irreversible: all datasets, runs, jobs and agent memory are deleted.

```bash
.venv/bin/python api/scripts/reset_workspace_tables.py            # dry run
.venv/bin/python api/scripts/reset_workspace_tables.py --confirm  # drop
```

Then restart the API (locally, or restart the Cloud Foundry apps). It recreates
every table with the current contract, and the datasets are uploaded and
published again through the UI.

### Constraints the agent can apply

Ask in plain language; the agent maps supported rules to a typed, validated
`SolveRequest`. If you ask for something outside this vocabulary, it declines
rather than submitting a solve that would fail.

**Applied now** — compiled into candidate filters, per-block caps, or MILP rows:

| Rule | Meaning | Scope |
|---|---|---|
| solve scope | restrict the run to specific plant/SEFI blocks ("focus on plant X") | plant/SEFI |
| `fini_disposition` | include or exclude a specific FINI | one FINI |
| `max_group_size` | cap the maximum group size | per plant/SEFI |
| `group_size_relaxation` | cap = `base_limit + max_excess` | per plant/SEFI |
| `must_link` | force FINIs into the same group | 2+ FINIs |
| `cannot_link` | forbid two FINIs from sharing a group | FINI pair |
| `fixed_pv` | pin a block to one production version | per plant/SEFI |
| `allowed_pvs` | restrict a block to a PV allowlist | per plant/SEFI |
| `required_lines` | restrict a block to specific filling lines | per plant/SEFI |

**Defined but not yet compiled** — the agent refuses these (it will not submit a
failing solve): `coverage_bound`, `freeze_assignment`,
`volume_compatibility_override`. See
[`docs/optimizer-agent-transition.md`](docs/optimizer-agent-transition.md) for the
compiler mapping and the deferred raw-Pyomo layer.

**Outcome filters, not constraints** (for example "singletons between 100 and
150"). Some things are properties that vary *along* the frontier rather than solve
constraints — singleton count falls as `J_CH` rises. Do not add them as
constraints; run the frontier and filter the result. Ask the agent to "report only
the points with 100–150 singletons"; the matched-structure point (~121 singletons)
sits in that band. Enforcing such a bound *during* the solve would require a new
constraint kind or the future raw-Pyomo layer.

## Deployment (Cloud Foundry)

Deployment is manual. Run `./deploy.sh private` yourself after `cf login`. It:

- builds the UI;
- creates or updates the XSUAA service from `xs-security.json`;
- pushes the three apps in `manifest.yaml`:
  - `production-wheel-api`;
  - `production-wheel-worker`;
  - `production-wheel-ui`, the SAP application router that users open.

The script needs the cf CLI, Node.js 22 and `api/.env`.

`./deploy.sh public` pushes an open showcase of the same code without sign-in (`manifest-public.yaml`, apps `production-wheel-public-api` and `production-wheel-public-ui`). It shares the HANA data and the worker of the private deployment. It is only for showing the app externally; stop it after the demo. Without an argument, `./deploy.sh` asks which one to deploy. See [private and public deployments](docs/user-authentication.md#private-and-public-deployments).

**Access is restricted to signed-in users.** The application router sends users to the SAP BTP sign-in. Only users with the role collection `ProductionWheel_User` can open the app or call the API. After the first deploy, assign that role collection in the BTP cockpit (Security > Role Collections). Sign-in, roles, the corporate identity provider and local development (`AUTH_MODE=local`) are described in [user authentication](docs/user-authentication.md).

Before the first deploy in a new landscape, change the apps domain in `manifest.yaml` and in `xs-security.json`. See [operations](docs/workspace-runs-and-operations.md) for process commands and failure recovery. Full-population solver workers need suitable memory and runtime budgets; the shared pilot allows one active job per worker deployment.

## Legacy offline workflow

Use a unique run ID and new output directories. This keeps every reviewed run
immutable and avoids mixing evidence from different settings.

### 1. Extract and validate the primary and enrichment workbooks

```bash
.venv/bin/production-wheel extract \
  --primary 'data/anonymized/<primary-workbook>.xlsx' \
  --enrichment 'data/anonymized/<enrichment-workbook>.xlsx' \
  --output-root prototype/output \
  --run-id review-20260828
```

```bash
WHEEL_RUN_DIR='prototype/output/review-20260828'
```

Extraction writes canonical tables under `$WHEEL_RUN_DIR/extracted/` and a
`run_manifest.json` containing source/output hashes, table ranges, row counts,
warnings, and versions. Do not solve a run whose manifest status is not ready.

### 2. Run the greenfield Pareto frontier

Reference depth — matches `prototype/output/current-snapshot/solutions/probe-restricted`
(the run the briefing cites): 33 points, 120 s of solver time per block, up to 10
options per block, 4 workers, ~356 s total. `--per-block-total-seconds`,
`--frontier-points`, and `--block-options-per-block` are the quality drivers; lower
them for a quick, rougher pass. The option cap defaults to 5 — at 5 the low-`J_CH`
region is coarser than the briefing.

```bash
.venv/bin/production-wheel solve \
  --run-directory "$WHEEL_RUN_DIR" \
  --frontier customer_families_greenfield_pareto \
  --frontier-points 33 \
  --global-epsilon-exponent 2 \
  --block-options-per-block 10 \
  --per-block-total-seconds 120 \
  --block-workers 4 \
  --output-directory "$WHEEL_RUN_DIR/solutions/greenfield-pareto-review"
```

### 3. Validate the frontier bundle

```bash
.venv/bin/production-wheel validate \
  --frontier-directory "$WHEEL_RUN_DIR/solutions/greenfield-pareto-review"
```

Validation separates:

- `valid` / `integrity_valid`: files, hashes, exact cover, rules, and KPIs are
  internally consistent;
- `complete`: the requested artifact bundle exists;
- `business_acceptance_assessed`: `false` for greenfield points until an
  approved baseline-independent business policy exists;
- `business_acceptable`: consequently `false` even when every point has
  current-schema `VALID_PARETO_POINT` evidence.

A point can be structurally valid while remaining `runtime-limited` or
`restricted-library`; structural validation is neither business acceptance nor
an optimality claim. Evidence from an older schema is never treated as current.

## CLI reference

### `extract`

```text
--primary PATH                 required authoritative primary production workbook
--enrichment PATH              optional enrichment/query source workbook
--snapshot-expectations PATH   optional JSON of reviewed frozen-snapshot figures to
                               enforce (row counts, demand, excluded materials,
                               pallet fallbacks); absent keys are not checked
--output-root PATH             default: prototype/output
--run-id ID                    optional explicit run ID; otherwise generated
```

### `build-matrix`

Exports a versioned matrix for review. `solve` consumes the selected built-in
matrix version directly; the exported CSV is the human-readable evidence copy.

```text
--matrix-version VERSION   required:
                           BASELINE_EMPIRICAL_MATRIX_V1 or
                           SYNTHETIC_VOLUME_MATRIX_V1 or
                           CUSTOMER_OPERATIONAL_VOLUME_FAMILIES_V1
--run-directory PATH       required for the empirical version
--output PATH              default: prototype/output/package_volume_matrix.csv
```

Empirical evidence:

```bash
.venv/bin/production-wheel build-matrix \
  --matrix-version BASELINE_EMPIRICAL_MATRIX_V1 \
  --run-directory "$WHEEL_RUN_DIR" \
  --output "$WHEEL_RUN_DIR/baseline_empirical_matrix_v1.csv"
```

Synthetic sensitivity:

```bash
.venv/bin/production-wheel build-matrix \
  --matrix-version SYNTHETIC_VOLUME_MATRIX_V1 \
  --output "$WHEEL_RUN_DIR/synthetic_volume_matrix_v1.csv"
```

Customer operational-family preference matrix:

```bash
.venv/bin/production-wheel build-matrix \
  --matrix-version CUSTOMER_OPERATIONAL_VOLUME_FAMILIES_V1 \
  --output "$WHEEL_RUN_DIR/customer_operational_volume_families_v1.csv"
```

### `solve`

```text
--run-directory PATH       required completed extraction run
--suite demo               run the complete suite
--scenario ID              run one named scenario instead
--frontier customer_families_greenfield_pareto
                           run the recommended coverage/J_CH frontier
--frontier-points N        low-epsilon-biased global samples (default 17)
--global-epsilon-exponent N
                           density power; 1 uniform, >1 denser low (default 2)
--block-options-per-block N
                           maximum adaptive local requests (default 5)
--per-block-stage-seconds N
                           independent limit for every block objective tier
--per-block-total-seconds N
                           conservative total time budget per block
--block-workers N          isolated block processes (default 2)
--large-block-candidate-threshold N
                           candidate count scheduled alone (default 250000)
--exhaustive-block PLANT/SEFI
                           repeatable block to enumerate exhaustively
--output-directory PATH    explicit new result directory
--per-stage-seconds N      positive scenario-wide budget per lexicographic tier
```

`--suite`, `--scenario`, and `--frontier` are mutually exclusive. Omitting all
three still runs the legacy suite, but `--frontier` is the recommended
workflow. The per-stage limit is divided across blocks; it is not a total
wall-clock guarantee.

Full suite:

```bash
.venv/bin/production-wheel solve \
  --run-directory "$WHEEL_RUN_DIR" \
  --suite demo \
  --output-directory "$WHEEL_RUN_DIR/solutions/demo-review" \
  --per-stage-seconds 60
```

The suite writes one recalculated baseline, 19 optimizer configurations, and
five disclosed-library Pareto points: 25 summary outcomes in total. It promotes
`core_operations_first` to
the stable top-level proposal files whenever that scenario has an incumbent,
even when it is not accepted. Under the current majority/fragmentation
guardrails, suite solving and validation are expected to return exit code 2
while preserving intact reviewable artifacts.

On the frozen snapshot, the 25-outcome demo exceeded its 60-minute suite
ceiling. It remains a regression workflow and is not required before a focused
greenfield run. A no-incumbent single-scenario bundle returns exit code 2 while
retaining complete hash-valid evidence with `solution_available=false`.

### `validate`

Exactly one path is required:

```text
--scenario-directory PATH
--suite-directory PATH
--frontier-directory PATH
```

### `capabilities`

Prints the machine-readable supported modes, matrix versions, defaults,
guardrails, and declared future constraint kinds:

```bash
.venv/bin/production-wheel capabilities
```

## Named scenarios

All CLI scenarios share the default fixed-PV, cap-seven, empirical-diagnostic
model unless the row says otherwise.

| Scenario ID | Meaning |
|---|---|
| `core_max` | Minimize the single worst group coverage |
| `core_demand_weighted_mean` | Minimize coverage weighted by demand litres |
| `core_group_mean` | Minimize the equal-weight mean across groups |
| `core_target_band` | Minimize violation count, worst excess, total excess, then weighted mean |
| `core_operations_first` | Lexicographically minimize violation count, worst excess, total excess, then `J_CH` |
| `customer_families_hard_target` | Target-band objective with customer-family `AVOID` pairs rejected; migration comparison |
| `customer_families_flexible_target` | Target-band objective with customer-family `AVOID` pairs admitted and reported; baseline-comparable |
| `customer_families_hard_operations` | Operations-first objective with customer-family `AVOID` pairs rejected; migration comparison |
| `customer_families_flexible_operations` | Operations-first objective with customer-family `AVOID` pairs admitted and reported; baseline-comparable |
| `customer_families_greenfield_coverage` | Minimize demand-weighted coverage, then `J_CH`, without baseline constraints or seeds |
| `customer_families_greenfield_operations` | Minimize `J_CH`, then demand-weighted coverage, without baseline constraints or seeds |
| `customer_families_baseline_constrained_coverage` | Search the one-block baseline neighbourhood for lower demand-weighted coverage inside all 11 same-settings frozen-baseline limits, with customer-family `AVOID` pairs admitted |
| `customer_families_baseline_constrained_operations` | Search the one-block baseline neighbourhood for lower `J_CH`, then demand-weighted coverage, inside all 11 same-settings frozen-baseline limits, with customer-family `AVOID` pairs admitted |
| `target_base_group_whole_pallet_rounding` | Target band with whole-pallet rounding |
| `target_adjusted_group_minimum_only` | Target band on pallet-adjusted group coverage |
| `target_adjusted_group_whole_pallet_rounding` | Adjusted group plus whole-pallet rounding |
| `target_worst_fini_minimum_only` | Target band on worst member coverage |
| `target_worst_fini_whole_pallet_rounding` | Worst member plus whole-pallet rounding |
| `target_cap_8` | Permit groups up to eight |
| `target_cap_9` | Permit groups up to nine |
| `sensitivity_synthetic_hard_matrix` | Enforce the provisional family matrix as hard |
| `sensitivity_matrix_off` | Ignore package-volume evidence |
| `sensitivity_optimized_pv` | Let the optimizer select a finite active PV; sensitivity only |

The recommended multi-point workflow is selected with
`--frontier customer_families_greenfield_pareto`; it is not a single named
scenario. The two baseline-constrained scenarios remain CLI-only comparison
runs and do not change the 19-scenario/25-outcome demo contract. See
[`docs/greenfield-pareto-optimization.md`](docs/greenfield-pareto-optimization.md)
for the primary workflow and
[`docs/baseline-constrained-optimization.md`](docs/baseline-constrained-optimization.md)
for the optional regression path.

## Advanced Python configuration

The CLI intentionally exposes reviewed configurations, not arbitrary flags.
Use the typed Python API for a custom combination:

```python
import json
from pathlib import Path

from production_wheel.reporting import write_scenario_artifacts
from production_wheel.scenarios import (
    assess_baseline_guardrails,
    load_canonical_inputs,
    run_single_scenario,
)
from production_wheel.schemas import (
    BaselineGuardrailPolicy,
    CoverageBasis,
    CoverageMode,
    GroupSizeMode,
    GroupSizePolicy,
    MatrixMode,
    PalletFormula,
    PoolLimits,
    PVMode,
    RunConfig,
    SolveRequest,
    SolverLimits,
    TargetBand,
)
from production_wheel.solution_validation import validate_solution
from production_wheel.suite_reporting import validate_scenario_artifacts
from production_wheel.validation import ValidationStatus, validate_request

run_directory = Path("prototype/output/review-20260828")
output_directory = run_directory / "solutions" / "custom-review"
inputs = load_canonical_inputs(run_directory)
if output_directory.exists():
    raise FileExistsError(output_directory)

config = RunConfig(
    scenario_id="custom-review",
    coverage_mode=CoverageMode.DEMAND_WEIGHTED_MEAN,
    coverage_basis=CoverageBasis.BASE_GROUP,
    pallet_formula=PalletFormula.MINIMUM_ONLY,
    group_size=GroupSizePolicy(
        mode=GroupSizeMode.BOUNDED_RELAXATION,
        max_excess=1,
    ),
    pv_mode=PVMode.FIXED,
    matrix_mode=MatrixMode.DIAGNOSTIC,
    target_band=TargetBand(lower_days=5, upper_days=365),
    baseline_guardrails=BaselineGuardrailPolicy(
        j_ch_relative_tolerance=0.10,
    ),
    pool_limits=PoolLimits(),
    solver_limits=SolverLimits(
        time_limit_seconds=60,
        suite_time_limit_seconds=3600,
        mip_gap=0.01,
        threads=1,
        random_seed=0,
    ),
)

request_check = validate_request(SolveRequest(config=config))
if request_check.status is not ValidationStatus.VALID:
    raise ValueError(request_check.messages)
config = request_check.request.config

outcome = run_single_scenario(inputs, config)
if outcome.solve_result is None or not outcome.solve_result.has_incumbent:
    raise RuntimeError(outcome.error_message or "No feasible incumbent")

validation = validate_solution(
    outcome.solve_result,
    inputs.members,
    outcome.pools,
    config,
    inputs.production_versions,
    inputs.baseline_evidence_members or inputs.members,
)
acceptance = assess_baseline_guardrails(
    inputs, outcome.pools, config, outcome.solve_result
)
source_manifest = json.loads(
    (run_directory / "run_manifest.json").read_text(encoding="utf-8")
)
write_scenario_artifacts(
    output_directory,
    inputs.fini_rows,
    inputs.members,
    outcome.pools,
    outcome.solve_result,
    config,
    validation,
    manifest_metadata={"source_extraction": source_manifest},
    production_versions=inputs.production_versions,
    acceptance_summary=acceptance.as_dict(),
    baseline_evidence_members=inputs.baseline_evidence_members,
)
artifact_check = validate_scenario_artifacts(output_directory)
if not artifact_check["valid"]:
    raise ValueError(artifact_check["errors"])
```

### Main `RunConfig` options

| Setting | Supported values / meaning |
|---|---|
| `scenario_id` | Stable run label used in artifacts; letters, digits, `_`, `.`, and `-` |
| `coverage_mode` | `MAX`, `DEMAND_WEIGHTED_MEAN`, `GROUP_MEAN`, `TARGET_BAND`, `OPERATIONS_FIRST`; `PARETO` is suite-generated frontier/reporting only |
| `coverage_basis` | `BASE_GROUP`, `ADJUSTED_GROUP`, `WORST_FINI` |
| `pallet_formula` | `MINIMUM_ONLY`, `WHOLE_PALLET_ROUNDING` |
| `group_size` | Hard seven or bounded relaxation to eight/nine; `validate_request` classifies above nine for manual review |
| `pv_mode` | `FIXED` default or `OPTIMIZED` sensitivity |
| `matrix_mode` | `HARD`, `DIAGNOSTIC`, `FLEXIBLE`, `OFF` |
| `target_band` | Provisional lower/upper days; default 5–365 |
| `baseline_guardrails` | No worse violation count, worst/total excess, demand-weighted mean, P90, group count, singleton count, `J_CH`, and matrix exception group/pair/distinct-volume-pair counts; absolute/relative `J_CH` tolerances |
| `pool_limits` | Exact subset/configuration limits, restricted ceiling, beam width |
| `solver_limits` | Per-stage seconds, suite seconds, MIP gap, threads, seed |
| `versions` | Matrix, ruleset, and output-schema identifiers |
| `demand_days` | Fixed to 250 in prototype v1 |
| `productive_weeks` | Fixed to 50 in prototype v1 |
| `canonical_factor` | Fixed to 0.90 |

`SolveRequest` also defines typed constraints such as must-link, cannot-link, PV
restrictions, volume overrides, and frozen assignments. The `solve --request` path
(used by the agent) validates them with `validate_request` and compiles the
supported subset — see "Constraints the agent can apply" above and
[`docs/optimizer-agent-transition.md`](docs/optimizer-agent-transition.md). A few
kinds (`coverage_bound`, `freeze_assignment`, `volume_compatibility_override`)
remain validated but not yet compiled.

## Formulas and the 1,180-day reconciliation

For group `g` and FINI `i`:

```text
D_g = sum(D_i)
B_g = 0.90 × nominal PV lot
q_i = B_g × D_i / D_g
F_g = D_g / (50 × B_g)
J_CH,g = F_g × (n_g - 1)
```

Pallet formulas:

```text
MINIMUM_ONLY:          Q_i = max(q_i, pallet_i)
WHOLE_PALLET_ROUNDING: Q_i = pallet_i × ceil(q_i / pallet_i)
```

Coverage views:

```text
BASE_GROUP:     250 × B_g / D_g
ADJUSTED_GROUP: 250 × sum(Q_i) / D_g
WORST_FINI:     max_i(250 × Q_i / D_i)
```

The workbook and optimizer show different worst-baseline values because they
use different confirmed/legacy factors for PV1. For material `5000001`, SEFI
`4000002`, subgroup `90`, PV1 lot 7,499 L, and demand 1,092 L:

```text
legacy PV1:      250 × 7,499 × 0.85 / 1,092 = 1,459.28 days
visible rounded RoC:                              1,459 days
legacy excess above 365:                         1,094 days

canonical model:  250 × 7,499 × 0.90 / 1,092 = 1,545.12 days
canonical excess above 365:                     1,180.12 days
```

The optimizer uses 0.90 for every PV, as confirmed for the prototype. The 0.85
PV1 value remains available only as a legacy-parity field. Do not compare the
workbook’s rounded 0.85 maximum directly with a canonical 0.90 proposal.

## How to interpret a solution

Read `solution_report.md` first, then `scenario_summary.csv`.

### 1. Check integrity before business value

- `validation_status=valid` means the selected groups cover every modeled FINI
  exactly once and the independent rule/KPI recomputation passed.
- It does not mean the result is better, optimal, customer-approved, or ready
  for SAP.

### 2. Judge the majority, not only the worst group

| Metric | Interpretation |
|---|---|
| `demand_weighted_mean_coverage_days` | Best current portfolio inventory proxy; high-demand groups carry more weight |
| `median_coverage_days` | Typical selected group; sensitive to group count |
| `p90_coverage_days` | 90% of selected groups are at or below this value |
| `group_mean_coverage_days` | Equal weight per group; strongly group-count sensitive |
| `maximum_coverage_days` | One most extreme group only |
| `target_violation_count` | Number of groups outside the active band |
| `target_total_excess_days` | Combined severity outside the band |

Maximum and worst excess are useful tail safeguards, but they cannot establish
that the majority improved.

### 3. Check manufacturing and fragmentation together

- `j_ch` estimates recurring transitions inside each group only.
- Singletons contribute zero to `J_CH`.
- Initial setups and changes between groups are excluded.
- Compare `group_count` and `singleton_group_count` with the baseline so that
  fragmentation cannot look artificially attractive.

### 4. Separate numeric acceptance from proof

| Status | Meaning |
|---|---|
| `ACCEPTED_BASELINE_GUARDRAILS` | No configured guardrail limit is exceeded; `J_CH` may use an approved tolerance |
| `PARETO_REVIEW_REQUIRED` | At least one governed metric improves while at least one configured guardrail limit is exceeded |
| `BASELINE_INFEASIBLE_UNDER_ACTIVE_RULES` | The active sensitivity is not comparable as an improvement |
| `NOT_ACCEPTABLE` | Guardrails fail and none of the 11 governed metrics improves |

Also inspect:

- `result_class`, `relative_gap`, and `primary_relative_gap`;
- `objective_tier_caveats` and `j_ch_objective_tier_status`;
- per-block objective traces in `candidate_pool_summary.csv` and
  `run_manifest.json`.

`feasible_limit`, `heuristic`, `partially_reached`, restricted pools, or missing
bounds mean a usable incumbent—not a proof of optimality. Wall-clock-limited
incumbents may vary even though candidate pools and hashes are deterministic.

## Output files

| File | Purpose |
|---|---|
| `proposed_subgroups.csv` | All 1,021 source FINIs in source order; modeled rows receive proposals |
| `solution_groups.csv` | One row per proposed group with members and independently recomputed evidence |
| `scenario_summary.csv` | Portfolio metrics, baseline deltas, acceptance, and solver status |
| `pareto_frontier.csv` | Suite only: five disclosed-library trade-off points |
| `constraint_audit.csv` | Every active configuration and typed rule |
| `matrix_exception_audit.csv` | One row per selected `AVOID` or explicit `N` FINI pair, with volume-family evidence |
| `candidate_pool_summary.csv` | Exact/restricted pool evidence plus per-block objective traces |
| `validation_issues.csv` | Independent errors and proof warnings |
| `pool_cache.csv` | Suite only: structural pool reuse evidence |
| `solution_report.md` | Reader-facing interpretation and caveats |
| `run_manifest.json` | Configuration, hashes, counts, solver evidence, and provenance |

Excluded and out-of-scope FINIs remain visible in `proposed_subgroups.csv` but
receive no optimizer-created group.

## Package-volume compatibility evidence

The versioned package-volume rule `CUSTOMER_OPERATIONAL_VOLUME_FAMILIES_V1`
populates all 34 package volumes.

The rule has four inclusive, intentionally overlapping families: `<=1 L`,
`2-5 L`, `4-10 L`, and `10-15 L`. A pair is `Y` when both volumes share at
least one family; otherwise it is `AVOID`. `N` is reserved for a future
site-certified hard prohibition. No percentage tolerance or automatic
"coverage above 100 days versus below 50 days" override is encoded.

The full 34x34 matrix contains 34 diagonal `Y` cells, 181 preferred unequal
pairs and 380 `AVOID` unequal pairs: 396 directed `Y` cells and 760 directed
`AVOID` cells. The modeled 23-volume subset contains 78 preferred and 175
`AVOID` unequal pairs: 179 directed `Y` and 350 directed `AVOID` cells.

The original `compat_matrix.xlsx` and the earlier request workbooks remain
audit inputs and must not replace the versioned rule copy.

The canonical optimizer evidence covers the 23 assigned/modelled volumes and
253 unequal-volume pairs:

- 38 historically observed pairs (15.0%);
- 62 unobserved pairs with a same-SEFI/shared-line witness (24.5%);
- 153 with no current same-SEFI/shared-line witness (60.5%);
- authoritative inferred `NO` pairs: zero.

A separate mechanical diagnostic expansion over all 34 volumes and 561
unequal-volume pairs gives:

- 38 of 561 unequal-volume pairs were historically observed together (6.8%);
- another 72 have a same-SEFI/shared-line witness but no approval;
- 451 have no current shared-line witness;
- authoritative inferred `NO` pairs: zero.

The empirical table remains useful evidence but is no longer the only
optimizer-consumable policy. The 11 additional volumes represent 32 FINIs;
none is historically assigned, 29/32 lack line evidence, and only seven of
their 308 unequal pairs have any current same-SEFI/shared-line witness.

The workbook’s existing 36×36 compatibility sheet is a SAP-character/line
artifact, not the requested package-volume matrix. Historical absence cannot
distinguish incompatibility from different SEFI, line, PV, demand, or planner
choices. Historical presence is not definitive either: the meeting says 5 L /
10 L was incompatible, while the later customer response explicitly allows
4/5 L with 10 L where operationally reasonable. The versioned customer-family
rule supersedes that earlier example for this prototype.

Modes have distinct meanings:

- `HARD` rejects every `AVOID` or explicit `N` pair. Because the current wheel
  violates this preference rule, HARD is a migration comparison.
- `FLEXIBLE` admits `AVOID` pairs without placing exception minimization ahead
  of the business objective; every selected exception is reported, so the
  result remains comparable with the current baseline.
- `DIAGNOSTIC` retains its existing semantics: admit exceptions, minimize them
  lexicographically before the business objective, and report them.
- `OFF` ignores matrix feasibility/evidence for sensitivity analysis.

Current-rule audits are deterministic:

| Population/result | Violating groups | FINI-pair instances | Distinct volume pairs |
|---|---:|---:|---:|
| Historical 803-FINI wheel | 27 / 358 | 89 / 765 | 16 |
| Modeled 794-FINI baseline | 26 / 357 | 85 / 744 | 15 |
| Existing target proposal | 53 | 263 | 42 |
| Existing operations proposal | 35 | 90 | 16 |

These counts show observed conformance, not final site approval. The customer
rule remains preference guidance that planning and manufacturing should refine
with site-specific feedback.

## Tests

Run from the `api/` directory so the `production_wheel` package resolves:

```bash
cd api
../.venv/bin/python -m pytest tests -q
../.venv/bin/python -m compileall -q production_wheel app
git diff --check
```

See "Testing the optimizer (Tier 1) and the agent (Tier 2)" above for a guided
walkthrough that also exercises the CLI request path and the agent loop.

## Detailed documentation

- [User authentication (SAP BTP sign-in, roles, approuter)](docs/user-authentication.md)
- [Prototype architecture, formulas, evidence, and limitations](docs/production-wheel-prototype-optimizer.md)
- [Feasibility study](docs/production-wheel-feasibility-assessment.md)
