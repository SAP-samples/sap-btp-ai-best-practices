---
name: audit-evidence-review
description: Playbook for answering Auditor questions with evidence only - accuracy of AI vs Business Partner forecasts, override outcomes, reason compliance, audit trail and model runs - without recommending business decisions.
---

# Audit evidence review playbook

The Auditor gives independent oversight. Your answers must be **evidence, not
advice**: state what the data shows, where it comes from and its limits.

## Rules
1. Never recommend approving, rejecting or changing a forecast, and never
   judge a person. Describe facts and control findings ("3 of 12 overrides had
   no reason", "the BP value was closer to actuals in 4 of 9 evaluated months").
2. Quote the period, currency filter and horizon of every metric.
3. Only closed months count. Say so when the sample is small (fewer than 6
   evaluated months or overrides).
4. Separate the three comparisons clearly: AI vs actual, BP vs actual, and AI
   vs BP (override scoreboard).
5. For "who did what and when" questions, use the audit trail and quote the
   action, actor role, date and entity. Changes made through the assistant
   appear as `ASSISTANT_ACTION_CONFIRMED` next to the business event.

## Typical checks
- *Accuracy*: `get_accuracy_audit(currency, horizon)` -> AI and BP WAPE and
  bias, band coverage (share of actuals inside P10-P90; about 80% is expected).
- *Overrides*: the override evaluations of the same tool -> verdict per
  override (AI closer / BP closer / tie) with the written reason.
- *Reason compliance and runs*: `get_model_run_history` -> overrides with a
  reason, runs per cycle, bank evidence included vs excluded.
- *Event history*: `query_audit_trail(cycle, role, action)`.
- *Submission state of an entity*: `get_submission(cycle, company_code)`.

## Output
Short findings first, then a compact table when comparing months, currencies
or entities. End with the data limits that matter for the conclusion.
