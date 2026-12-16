---
name: treasury-risk-diagnosis
description: Playbook for autonomously investigating AR cash-forecast risk alerts (historical accuracy drift, wide P10-P90 uncertainty bands, stale sales plans, currency materiality, and hedging posture).
---

# Treasury Risk Diagnosis Playbook

Use this playbook when diagnosing any currency for a Hedge Manager (from a risk alert card or monitoring chart) or when assessing forecast reliability across currencies.

## Mandatory Autonomous Investigation

Run these tool checks in parallel before forming conclusions:
1. `get_currency_forecast_snapshot(cycle, currency)` — check currency exposure in EUR, portfolio FX share, `is_hedged_fx`, the 4 source shares, the dominant variance drivers, confidence tier, and `p33_vs_central_pct`.
2. `analyze_currency_accuracy_history(cycle, currency)` — verify overall WAPE, exact bias direction (`OVER_FORECAST_BIAS` vs `UNDER_FORECAST_BIAS` vs `NEUTRAL_BIAS`), `recent_3m_ai` / `recent_3m_full_cycles_ai` trend vs earlier months, P10–P90 empirical band coverage, worst outlier months, and improvement vs the legacy baseline (pre-AI process).
3. `analyze_payer_concentration(cycle, currency)` — verify Top 1, Top 3, and Top 4 customer account concentration (`KUNNR`) and open amounts.
4. `inspect_bp_submission_and_overrides(cycle, currency)` — verify whether the Business Partner is still in `DRAFT` / `CHANGES_REQUESTED` or already submitted/edited this currency.
5. `get_active_risk_alerts(cycle, currency)` — check whether multiple alerts stack on the same currency or cycle (e.g., accuracy drift + wide band + pending submission).
6. Call `inspect_sales_plan_and_bank_evidence(cycle, currency)` when Sales Plan share exceeds 20%, `plan_role == "FLAGGED"`, or the currency is `EUR`.

## Diagnostic Decision Rules

1. **Separate over-hedging risk from under-hedging risk:**
   - Positive bias (`OVER_FORECAST_BIAS`, e.g., >+4% with frequent >+10% months) means historical AI forecasts ran **above** actual bank cash → **over-hedging risk**. Highlight **Prudent P33** as a concrete hedging reference when it aligns with the historical bias.
   - Negative bias (`UNDER_FORECAST_BIAS`, e.g., <-4%) means historical AI forecasts ran **below** actual bank cash → **under-hedging risk**, NOT over-hedging, even if the alert category is historical accuracy drift. Do not recommend blindly cutting the hedge to P33 when bias is already negative; instead investigate timing/credit-note dynamics with key payers.
2. **Distinguish stabilized recent accuracy from persistent drift:**
   - Compare the most recent closed full cycles (`recent_3m_full_cycles_ai` / `recent_3m_ai`) against `worst_outliers`. If recent months are accurate (e.g., <8% error) and P10–P90 band coverage is ~75%–85%, say clearly in `whats_healthy` that the model stabilized and the alert is largely driven by older outliers.
   - If high bias persists across nearly every month (e.g., 8–9 of 10 months over-forecast), mark `posture: "ACTION_REQUIRED"` and warn against hedging 100% of the central point estimate.
3. **Separate committed receivables from unordered demand:**
   - If `Open Invoices + Open Sales Orders` ≥ 75%, the volume base is committed; when variance is driven by `Open Invoices Timing` + `Invoice-to-Cash Timing`, the risk is **settlement timing / credit notes**, not missing sales.
   - If `Sales Plan / Unordered Demand` ≥ 30%, volume itself is uncommitted; highlight sensitivity to demand-plan assumptions and `C0` trailing-average recalibration if `plan_role == "FLAGGED"`.
4. **Weight materiality & FX scope honestly:**
   - If `is_hedged_fx` is `false` (`EUR` domestic), explicitly note that it creates **no FX derivative over-hedging exposure** and is monitored for domestic liquidity only.
   - If `portfolio_hedged_fx_share_pct` < 2% (small currency exposure), note that despite a wide band or high WAPE, portfolio-level EUR impact is minor — avoid alarmism.
5. **Convert findings into human decisions (never assign the user work you already did):**
   - Bad action: *"Check if the historical bias is positive or negative"* or *"Review the last 3 months trend."* (The agent already did this!)
   - Good action: *"Confirm September settlement timing with the Business Partner for top accounts 0100111335 (19.3%) and 0100108262 (15.4%) before locking the hedge."*
   - Good action: *"Consider sizing the FX hedge closer to Prudent P33 (CHF 2.90M, -7.2%) to offset the historical +6.0% upward bias."*
   - Good action: *"Send a completion nudge to move the submission out of Draft before Treasury cut-off."*
