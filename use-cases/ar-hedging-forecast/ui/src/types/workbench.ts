/** Shared TypeScript contracts for the AR Cash Forecast & Hedging Workbench. */

export type AppRole = "business_partner" | "hedge_manager" | "auditor";

export interface CurrentUser {
  user_id: string;
  display_name: string;
  email: string | null;
  roles: AppRole[];
  active_role: AppRole;
  company_codes: string[];
  sign_in_required: boolean;
  can_switch_role: boolean;
  auth_mode: "xsuaa" | "public" | "local";
  /** Currency of the screen switches (REPORTING_CURRENCY environment variable of the API, default EUR). */
  reporting_currency?: string;
  /** True when the Reset Demo button shows: public/local mode, or DEMO_RESET_ENABLED=true on the API. */
  can_reset_demo?: boolean;
}

export interface CycleInfo {
  run_id: string;
  origin_cycle: string;
  company_code: string;
  bg: string;
  variant: string;
  band_method: string;
  with_unlinked: boolean;
  cutoff_date: string;
  download_date: string;
  plan_role: string;
  plan_snapshot_date: string | null;
  /** Messages about the data of the run, one per line (audit view only). */
  data_warnings?: string | null;
  /** Data load the run was made with (audit view only). */
  load_id?: string | null;
  run_type: string;
  status: string;
  triggered_by?: string;
  created_at: string;
  submission_status: string;
  submission_version: number;
  submission_id: string | null;
  is_historical: boolean;
}

export interface AccuracyMetrics {
  n_months: number;
  actual_total: number;
  forecast_total: number;
  wape_pct: number | null;
  bias_pct: number | null;
  asym_cost: number | null;
  months_over_10pct: number;
  max_excess_pct: number;
  accuracy_band: "good" | "watch" | "poor" | "neutral";
  /** Closed months that have both compared forecasts; 0 = the AI is measured alone on all closed months. */
  matched_months: number;
  /** Error without netting the currencies (large number on screen). */
  wape_by_currency_pct: number | null;
  /** Same, with too much cash counting double. */
  asym_cost_by_currency: number | null;
  accuracy_band_by_currency: "good" | "watch" | "poor" | "neutral";
}

export interface TimeSeriesPoint {
  origin_cycle: string;
  target_month: string;
  actual: number | null;
  ai_forecast: number;
  bp_forecast: number | null;
  fbl5n_baseline: number | null;
  p10: number | null;
  p90: number | null;
  is_future?: boolean;
  /** The total has no range of its own: P10 and P90 add up the ranges of the currencies, which is too wide. */
  band_is_approximate?: boolean;
  /** Older model that forecast from the last day of the month; drawn, and left out of every indicator. */
  is_month_end_model?: boolean;
  /** How the P10-P90 range was calibrated (utils/bandCalibration.ts). */
  band_k_source?: string | null;
  band_n_past?: number | null;
  band_n_donor?: number | null;
  /**
   * Units of reporting currency per unit of document currency, at the rate of the run that produced the
   * point (null = no rate). Used by the reporting-currency switch (utils/reportingCurrency.ts).
   */
  fx_rate_to_reporting?: number | null;
}

export interface CurrencyHorizonCard {
  horizon: number;
  target_month: string;
  ai_total_dc: number;
  ai_total_eur: number;
  p10_dc: number | null;
  p33_dc: number | null;
  p90_dc: number | null;
  confidence_tier: "High" | "Medium" | "Low";
  confidence_reason: string;
  band_k_source?: string | null;
  band_n_past?: number | null;
  band_n_donor?: number | null;
}

export interface CurrencyMonitoringItem {
  currency: string;
  is_hedged_fx: boolean;
  next_month_ai_dc: number;
  next_month_ai_eur: number;
  next_month_bp_dc: number;
  bp_is_edited: boolean;
  bp_delta_pct: number;
  confidence_tier: "High" | "Medium" | "Low";
  confidence_reason: string;
  p10_dc: number | null;
  p90_dc: number | null;
  fx_rate_to_eur: number;
  /** Rate of the reporting-currency switch for the selected cycle (null = no rate). */
  fx_rate_to_reporting?: number | null;
  ai_accuracy: AccuracyMetrics;
  fbl5n_accuracy: AccuracyMetrics;
  sparkline: number[];
  series: TimeSeriesPoint[];
  /** Invoice-posting view (open item exposure): AI invoices (B + C) vs BP expected invoice postings vs actual invoices posted, per month. */
  invoice_series: TimeSeriesPoint[];
  horizons: CurrencyHorizonCard[];
}

export interface RiskAlert {
  id: string;
  severity: "HIGH" | "MEDIUM" | "LOW";
  category: string;
  currency: string;
  company_code: string;
  title: string;
  signal: string;
  exposure_dc: number;
  exposure_eur: number;
  baseline_vs_current: string;
  sparkline: number[];
  recommended_action: string;
  action_target: "nudge" | "consolidation" | "drilldown" | "recalculate";
  has_ai_guidance?: boolean;
}

export interface MonitoringData {
  cycle: string;
  segment: "hedged_fx" | "all_incl_eur";
  run: CycleInfo;
  submission_status: string;
  submission_version: number;
  kpis: {
    next_month_ai_eur: number;
    next_month_bp_eur: number;
    bp_delta_eur: number;
    ai_accuracy: AccuracyMetrics;
    fbl5n_accuracy: AccuracyMetrics;
    edited_lines: number;
    total_lines: number;
    high_risk_alerts: number;
  };
  portfolio_series: TimeSeriesPoint[];
  /** Invoice-posting view summed in EUR over the segment (a total only when every currency has the value). */
  portfolio_invoice_series: TimeSeriesPoint[];
  portfolio_horizons: Array<{
    horizon: number;
    target_month: string;
    ai_total_eur: number;
    p10_eur: number;
    p90_eur: number;
    /** See TimeSeriesPoint.band_is_approximate. */
    band_is_approximate: boolean;
    confidence_tier: "High" | "Medium" | "Low";
  }>;
  currencies: CurrencyMonitoringItem[];
  alerts: RiskAlert[];
  /** Currency of the reporting-currency switch. */
  reporting_currency?: string;
}

export interface SubmissionLine {
  sub_line_id: string;
  submission_id: string;
  ar_ap: string;
  bg: string;
  ica_third: string;
  company_code: string;
  currency: string;
  horizon: number;
  target_month: string;
  is_hedged_fx: boolean;
  fx_rate_to_eur: number;
  /** Units of reporting currency per unit of document currency (null = no rate; the switch is disabled). */
  fx_rate_to_reporting?: number | null;
  ai_open_invoices: number;
  ai_open_orders: number;
  ai_sales_plan: number;
  ai_unlinked_cash: number;
  ai_baseline_dc: number;
  ai_total_eur: number;
  bp_value_dc: number;
  bp_value_eur: number;
  bp_delta_dc: number;
  bp_delta_eur: number;
  bp_delta_pct: number;
  is_edited: boolean;
  bp_reason: string | null;
  edit_source: string;
  edited_by: string | null;
  edited_at: string | null;
  p10_dc: number | null;
  p33_dc: number | null;
  p90_dc: number | null;
  confidence_tier: "High" | "Medium" | "Low";
  confidence_reason: string;
  outside_p10_p90: boolean;
  // Open item exposure: the BP's expected invoice postings for next month.
  // AI value prefilled from the forecast run; BP value is the final value the BP commits.
  ai_invoices_dc: number | null;
  ai_invoices_eur: number | null;
  bp_invoices_dc: number | null;
  bp_invoices_eur: number | null;
  invoices_is_edited: boolean;
  bp_invoices_reason: string | null;
  invoices_edit_source: string | null;
  invoices_edited_by: string | null;
  invoices_edited_at: string | null;
  /** Calibrated P10-P90 range of the AI invoice postings (null for runs made before it existed). */
  inv_p10_dc?: number | null;
  inv_p33_dc?: number | null;
  inv_p90_dc?: number | null;
  inv_confidence_tier?: ConfidenceTier | null;
  inv_confidence_reason?: string | null;
  /** True when the BP invoice postings edit falls outside the AI invoice range. */
  invoices_outside_p10_p90?: boolean;
}

export interface ApprovalRecord {
  approval_id: string;
  submission_id: string;
  origin_cycle: string;
  company_code: string;
  status: "APPROVED" | "EXPORTED" | "ACKNOWLEDGED";
  approved_by: string;
  approved_at: string;
  exported_at: string | null;
  export_format: string | null;
  acknowledged_at: string | null;
  acknowledged_by: string | null;
  snapshot?: {
    rows: Array<{
      company_code: string;
      bg: string;
      currency: string;
      is_hedged_fx: boolean;
      target_month: string;
      ai_baseline_dc: number;
      approved_amount_dc: number;
      bp_delta_dc: number;
      bp_delta_pct: number;
      fx_rate_to_eur: number;
      approved_amount_eur: number;
      ai_baseline_eur: number;
      is_edited: boolean;
      bp_reason: string;
      // Approved expected invoice postings (open item exposure); absent on approvals made before it was stored.
      ai_invoices_dc?: number | null;
      bp_invoices_dc?: number | null;
      bp_invoices_eur?: number | null;
      invoices_is_edited?: boolean;
      bp_invoices_reason?: string;
    }>;
  };
}

export interface SubmissionData {
  submission_id: string;
  origin_cycle: string;
  company_code: string;
  bg: string;
  run_id: string;
  version_no: number;
  /** CLOSED_NOT_SUBMITTED: the month the cycle forecasts closed in the bank before the draft was sent. */
  status: string;
  /** The month the cycle forecasts is closed in the bank. */
  cycle_closed: boolean;
  owner_user: string;
  submitted_at: string | null;
  reviewed_by: string | null;
  reviewed_at: string | null;
  review_comment: string | null;
  updated_at: string;
  run: CycleInfo;
  lines: SubmissionLine[];
  summary: {
    total_ai_eur: number;
    total_bp_eur: number;
    total_delta_eur: number;
    hedged_ai_eur: number;
    hedged_bp_eur: number;
    hedged_delta_eur: number;
    edited_count: number;
    total_count: number;
  };
  version_history: Array<{
    submission_id: string;
    version_no: number;
    status: string;
    submitted_at: string | null;
    reviewed_by: string | null;
    review_comment: string | null;
    is_current: boolean;
  }>;
  approval: ApprovalRecord | null;
}

export type ConfidenceTier = "High" | "Medium" | "Low";

/** One source of forecast uncertainty and its share of the variance, in percent. */
export interface VarianceDriver {
  key: string;
  label: string;
  share_pct: number;
}

export interface DrilldownData {
  cycle: string;
  currency: string;
  company_code: string;
  target_month: string;
  fx_rate_to_eur: number;
  /** Currency of the reporting-currency switch and its rate for this line (null = no rate). */
  reporting_currency?: string;
  fx_rate_to_reporting?: number | null;
  ai_total_dc: number;
  ai_total_eur: number;
  p10_dc: number | null;
  p33_dc: number | null;
  p50_dc: number | null;
  p90_dc: number | null;
  band_k_source?: string | null;
  band_n_past?: number | null;
  band_n_donor?: number | null;
  confidence_tier: "High" | "Medium" | "Low";
  confidence_reason: string;
  bp_line: SubmissionLine | null;
  components: Array<{
    key: string;
    label: string;
    description: string;
    granularity: string;
    amount_dc: number;
    share_pct: number;
  }>;
  variance_drivers: VarianceDriver[];
  /** AI invoice postings of the next month (layers B + C before the invoice-to-cash step) and their range. */
  ai_invoices_dc?: number | null;
  ai_invoices_eur?: number | null;
  inv_p10_dc?: number | null;
  inv_p33_dc?: number | null;
  inv_p90_dc?: number | null;
  inv_confidence_tier?: ConfidenceTier | null;
  inv_confidence_reason?: string | null;
  inv_band_k_source?: string | null;
  inv_band_n_past?: number | null;
  /** What drives the invoice postings uncertainty; empty for runs made before it existed. */
  invoice_variance_drivers?: VarianceDriver[];
  horizons: Array<{
    horizon: number;
    target_month: string;
    ai_total_dc: number;
    p10_dc: number | null;
    p90_dc: number | null;
    confidence_tier: ConfidenceTier;
    ai_invoices_dc?: number | null;
    inv_p10_dc?: number | null;
    inv_p90_dc?: number | null;
    inv_confidence_tier?: ConfidenceTier | null;
    /** Cash variance shares (0-1) of this month. */
    share_var_a?: number | null;
    share_var_f_rate?: number | null;
    share_var_f_vol_b?: number | null;
    share_var_f_vol_c?: number | null;
    share_var_u?: number | null;
    /** Invoice postings variance shares (0-1) of this month. */
    inv_share_var_b?: number | null;
    inv_share_var_plan?: number | null;
    inv_share_var_c0?: number | null;
  }>;
  sales_org_plan_detail: Array<{
    sales_org: string;
    horizon_k: number;
    issue_month: string;
    plan_eur: number;
    alpha: number;
    expected_eur: number;
    b_eur: number;
    c_eur: number;
    unsplit_eur: number | null;
    forecast_c_eur: number;
    snapshot_date: string | null;
    snapshot_age_days: number | null;
  }>;
  open_item_accounts: Array<{
    account_id: string;
    /** Customer name (SAP KNA1.NAME1) for display; null/absent when not loaded. */
    account_name?: string | null;
    layer: string;
    item_count: number;
    open_amount_dc: number;
    open_amount_eur: number;
    predicted_h1_dc: number;
    share_of_layer_pct: number | null;
  }>;
  /** Customer account -> customer name, used to name the accounts quoted in the AI guidance text. */
  account_names?: Record<string, string>;
  granularity_note: string;
}

export type DrilldownEntrySource =
  | "hm_alert_card"
  | "hm_monitoring_chart"
  | "hm_consolidation_review"
  | "bp_submission_review"
  | "auditor_review";

export interface DrilldownEntryContext {
  entry_source: DrilldownEntrySource;
  focus_alert_id?: string | null;
  focus_alert_category?: string | null;
  focus_alert_title?: string | null;
}

export interface RecommendedAction {
  action: string;
  target_tab: "horizons" | "sales_plan" | "top_accounts" | "workflow" | "none";
  priority: "high" | "medium" | "low";
}

export interface DrilldownAiGuidance {
  posture: "ACTION_REQUIRED" | "CAUTION" | "HEALTHY";
  headline: string;
  trigger_explanation: string;
  whats_healthy: string[];
  whats_at_risk: string[];
  root_cause_diagnosis: string[];
  recommended_actions: RecommendedAction[];
  role_recommendation: string;
}

export interface AiGuidanceResponse {
  guidance_id: string;
  guidance: DrilldownAiGuidance;
  model: string;
  from_store: boolean;
  trigger_source: "EVENT_PRECOMPUTE" | "ON_DEMAND" | "MANUAL_REGENERATE" | string;
  generated_at: string;
  latency_ms: number | null;
  tools_used: string[];
  skills_used: string[];
  context: {
    cycle: string;
    company_code: string;
    currency: string;
    role: string;
    entry_source: DrilldownEntrySource;
    focus_alert_id: string | null;
    focus_alert_title: string | null;
    active_alerts_count: number;
  };
}

export interface ExcelImportPreview {
  changes: Array<{
    currency: string;
    ai_baseline_dc: number;
    current_bp_dc: number;
    proposed_bp_dc: number;
    delta_vs_ai_dc: number;
    delta_vs_ai_pct: number;
    outside_p10_p90: boolean;
    existing_reason: string;
  }>;
  unchanged_currencies: string[];
  warnings: string[];
  // Expected invoice postings read from the Excel (open item exposure); never part of `changes` (cash).
  invoice_postings: ExcelInvoicePostingRow[];
  requires_reason: boolean;
}

export interface ExcelInvoicePostingRow {
  currency: string;
  bp_expected_invoices_dc: number;
  ai_invoices_dc: number | null;
  current_bp_invoices_dc: number | null;
  changed: boolean;
  requires_reason: boolean;
  existing_reason: string;
}

// One currency of a confirmed Excel import: cash (settlement exposure) and/or invoice postings.
export interface ExcelConfirmItem {
  currency: string;
  bp_value_dc?: number;
  reason?: string;
  bp_invoices_dc?: number;
  invoices_reason?: string;
}

export interface ConsolidationEntitySummary {
  submission_id: string;
  company_code: string;
  bg: string;
  version_no: number;
  status: string;
  owner_user: string;
  submitted_at: string | null;
  updated_at: string;
  review_comment: string | null;
  edited_count: number;
  total_count: number;
  total_ai_eur: number;
  total_bp_eur: number;
  total_delta_eur: number;
  hedged_ai_eur: number;
  hedged_bp_eur: number;
  hedged_delta_eur: number;
  edited_reasons: Array<{ currency: string; delta_pct: number; reason: string }>;
  approval: ApprovalRecord | null;
}

export interface ConsolidationData {
  cycle: string;
  submitted_count: number;
  pending_count: number;
  total_entities: number;
  review_summary: string;
  entities: ConsolidationEntitySummary[];
  currency_comparison: Array<{
    currency: string;
    is_hedged_fx: boolean;
    ai_dc: number;
    bp_dc: number;
    delta_dc: number;
    ai_eur: number;
    bp_eur: number;
    delta_eur: number;
    fx_rate_to_eur: number;
    edited: boolean;
  }>;
  alerts: RiskAlert[];
  approval: ApprovalRecord | null;
}

export interface NotificationItem {
  notification_id: string;
  origin_cycle: string;
  company_code: string;
  submission_id: string | null;
  target_role: string;
  kind: string;
  title: string;
  message: string;
  sender_user: string;
  sender_role: string;
  is_read: boolean;
  reply_text: string | null;
  created_at: string;
  read_at: string | null;
}

export interface AuditAccuracyData {
  currency_filter: string;
  unit: string;
  /** Currency of the reporting-currency switch (points carry fx_rate_to_reporting in single-currency views). */
  reporting_currency?: string;
  horizon: number;
  ai_metrics: AccuracyMetrics;
  bp_metrics: AccuracyMetrics;
  override_scoreboard: {
    total_evaluated: number;
    ai_closer: number;
    bp_closer: number;
    tie: number;
    ai_win_rate_pct: number | null;
  };
  band_coverage_pct: number | null;
  monthly_series: TimeSeriesPoint[];
  override_evaluations: Array<{
    origin_cycle: string;
    target_month: string;
    company_code: string;
    currency: string;
    actual_dc: number | null;
    ai_forecast_dc: number;
    bp_forecast_dc: number;
    delta_dc: number;
    ai_error_pct: number | null;
    bp_error_pct: number | null;
    reason: string;
    edit_source: string;
    verdict: "AI_CLOSER" | "BP_CLOSER" | "TIE" | "PENDING_ACTUAL";
  }>;
}

export interface AuditRunsData {
  integrity_summary: {
    latest_run_id: string | null;
    latest_run_at: string | null;
    latest_cycle: string | null;
    total_runs_recorded: number;
    ai_baselines_overwritten: number;
    total_overrides: number;
    justified_overrides: number;
    override_reason_compliance_pct: number;
    audit_events_count: number;
  };
  bank_evidence_summary: {
    total_records: number;
    excluded_gl_only_count: number;
    excluded_gl_only_eur: number;
    included_linked_count: number;
    included_linked_eur: number;
  };
  runs: CycleInfo[];
  bank_evidence: Array<{
    evidence_id: string;
    company_code: string;
    value_date: string;
    value_month: string;
    currency: string;
    amount_dc: number;
    house_bank: string | null;
    account_id: string | null;
    gl_account: string | null;
    statement_no: number | null;
    bank_posting_doc: string | null;
    customer_doc_in_bank: string | null;
    evidence_class: string;
    included_in_actuals: boolean;
    notes: string | null;
  }>;
}

export interface AuditTrailEvent {
  audit_id: string;
  created_at: string;
  origin_cycle: string;
  company_code: string;
  actor_user: string;
  actor_role: string;
  action: string;
  entity_type: string;
  entity_id: string;
  payload: Record<string, unknown>;
}

export interface RecalcJobStatus {
  job_id: string;
  origin_cycle: string;
  company_code: string;
  mode: string;
  variant: string;
  band_method: string;
  with_unlinked: boolean;
  status: "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED";
  current_step: string;
  progress_pct: number;
  result_run_id: string | null;
  error_message: string | null;
  triggered_by: string;
  started_at: string;
  finished_at: string | null;
}
