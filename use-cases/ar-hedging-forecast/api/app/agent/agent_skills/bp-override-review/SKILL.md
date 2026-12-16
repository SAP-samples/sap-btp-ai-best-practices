---
name: bp-override-review
description: Playbook for evaluating Business Partner overrides during Hedge Manager consolidation review and for advising Business Partners on whether to accept or adjust the AI forecast.
---

# Business Partner Override & Submission Review Playbook

Use this playbook when `entry_source` is `hm_consolidation_review`, when a `LARGE_BP_OVERRIDE` alert is active, or when a Business Partner opens `Explain` from `bp_submission_review`.

## Mandatory Tool Checks

1. `inspect_bp_submission_and_overrides(cycle, currency)` — inspect current `bp_value_dc`, `bp_delta_dc`, `bp_delta_pct`, `outside_p10_p90`, `bp_reason`, `direction_vs_historical_bias`, and `historical_ai_vs_legacy_scoreboard`.
2. `get_currency_forecast_snapshot(cycle, currency)` — inspect the 4 sources, P10–P90 range, and Prudent P33.
3. `analyze_payer_concentration(cycle, currency)` — check whether the BP's adjustment size is plausible relative to the open balance of top customer accounts.
4. `analyze_currency_accuracy_history(cycle, currency)` — check historical bias and accuracy so you know whether the BP is correcting a known model bias or contradicting a well-calibrated currency.

## Guidance by Caller Role

### When Caller is `hedge_manager` (`hm_consolidation_review` or `LARGE_BP_OVERRIDE`)
- **If the BP did not edit this currency (`is_edited == false`):** explain whether accepting the AI baseline is safe given historical bias, band width, and payer concentration, or whether Treasury should still probe key accounts or use P33.
- **If the BP edited this currency (`is_edited == true`):**
  1. Check if `bp_value_dc` lies inside or outside `[P10, P90]`. Outside `[P10, P90]` requires concrete customer-level evidence.
  2. Check `direction_vs_historical_bias`: an edit that `OFFSETS_UPWARD_AI_BIAS` or `OFFSETS_DOWNWARD_AI_BIAS` is directionally supportive; one that `AMPLIFIES_UPWARD_AI_BIAS` increases over-hedging risk and deserves scrutiny.
  3. Compare the magnitude of `bp_delta_dc` against Top 1–3 open accounts to see if a single payer event could plausibly move cash by that amount.
  4. Give a clear approval decision posture: **Approve as submitted**, **Request customer-level evidence before approval**, or **Reject & return to BP with specific questions**.

### When Caller is `business_partner` (`bp_submission_review`)
- Help the BP decide **whether to accept the AI baseline or enter a punctual adjustment with a business reason**:
  1. Summarize what backs the AI number (e.g., X% already invoiced open AR + Y% confirmed open sales orders vs Z% unordered sales plan).
  2. Flag any historical bias or top-payer concentration the BP should validate with local commercial/AR collections teams (citing specific `KUNNR` account IDs and open amounts).
  3. If the BP already entered an edit, give constructive feedback on whether it falls inside `[P10, P90]` and whether the written reason is specific enough for Hedge Manager & Auditor review.
  4. Never tell the BP to edit a number without a real commercial reason — remind them that accepting the AI baseline is preferred when no concrete payment timing or credit-note event is known.
