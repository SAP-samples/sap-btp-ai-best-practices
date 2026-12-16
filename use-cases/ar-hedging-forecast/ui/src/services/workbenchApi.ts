/** Typed API wrapper for all AR Cash Forecast Workbench endpoints. */

import { downloadFile, request } from "./api";
import type {
  AiGuidanceResponse,
  ApprovalRecord,
  AuditAccuracyData,
  AuditRunsData,
  AuditTrailEvent,
  ConsolidationData,
  CurrentUser,
  CycleInfo,
  DrilldownData,
  DrilldownEntryContext,
  ExcelConfirmItem,
  ExcelImportPreview,
  MonitoringData,
  NotificationItem,
  RecalcJobStatus,
  SubmissionData
} from "../types/workbench";

export const api = {
  getMe: () => request<CurrentUser>("/api/me"),
  getCycles: () => request<{ cycles: CycleInfo[]; default_cycle: string | null }>("/api/cycles"),

  getMonitoring: (cycle: string, segment: "hedged_fx" | "all_incl_eur" = "hedged_fx") =>
    request<MonitoringData>(`/api/cycles/${encodeURIComponent(cycle)}/monitoring?segment=${segment}`),

  getDrilldown: (cycle: string, currency: string) =>
    request<DrilldownData>(
      `/api/cycles/${encodeURIComponent(cycle)}/lines/${encodeURIComponent(currency)}/drilldown`
    ),

  getDrilldownAiGuidance: (
    cycle: string,
    currency: string,
    payload: DrilldownEntryContext & { force_refresh?: boolean }
  ) =>
    request<AiGuidanceResponse>(
      `/api/cycles/${encodeURIComponent(cycle)}/lines/${encodeURIComponent(currency)}/ai-guidance`,
      "POST",
      payload
    ),

  getSubmission: (cycle: string) =>
    request<SubmissionData>(`/api/cycles/${encodeURIComponent(cycle)}/submission`),

  editSubmissionLine: (submissionId: string, currency: string, bpValueDc: number, reason: string) =>
    request<SubmissionData>(
      `/api/submissions/${encodeURIComponent(submissionId)}/lines/${encodeURIComponent(currency)}`,
      "PATCH",
      { bp_value_dc: bpValueDc, reason }
    ),

  resetSubmissionLine: (submissionId: string, currency: string) =>
    request<SubmissionData>(
      `/api/submissions/${encodeURIComponent(submissionId)}/lines/${encodeURIComponent(currency)}/reset`,
      "POST"
    ),

  // Expected invoice postings for next month (open item exposure), separate from cash.
  editSubmissionInvoices: (submissionId: string, currency: string, bpInvoicesDc: number, reason: string) =>
    request<SubmissionData>(
      `/api/submissions/${encodeURIComponent(submissionId)}/lines/${encodeURIComponent(currency)}/invoices`,
      "PATCH",
      { bp_invoices_dc: bpInvoicesDc, reason }
    ),

  resetSubmissionInvoices: (submissionId: string, currency: string) =>
    request<SubmissionData>(
      `/api/submissions/${encodeURIComponent(submissionId)}/lines/${encodeURIComponent(currency)}/invoices/reset`,
      "POST"
    ),

  downloadBpTemplate: (submissionId: string, cycle: string) =>
    downloadFile(
      `/api/submissions/${encodeURIComponent(submissionId)}/export-bp-template`,
      `AR_Forecast_Template_${cycle}.xlsx`,
      "GET"
    ),

  previewBpExcelImport: (submissionId: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<ExcelImportPreview>(
      `/api/submissions/${encodeURIComponent(submissionId)}/import-preview`,
      "POST",
      fd
    );
  },

  confirmBpExcelImport: (
    submissionId: string,
    items: ExcelConfirmItem[]
  ) =>
    request<SubmissionData>(
      `/api/submissions/${encodeURIComponent(submissionId)}/import-confirm`,
      "POST",
      { items }
    ),

  submitForecast: (submissionId: string) =>
    request<SubmissionData>(`/api/submissions/${encodeURIComponent(submissionId)}/submit`, "POST"),

  startRevision: (submissionId: string) =>
    request<SubmissionData>(
      `/api/submissions/${encodeURIComponent(submissionId)}/start-revision`,
      "POST"
    ),

  getConsolidation: (cycle: string) =>
    request<ConsolidationData>(`/api/cycles/${encodeURIComponent(cycle)}/consolidation`),

  getConsolidationDetail: (cycle: string, companyCode: string) =>
    request<SubmissionData>(
      `/api/cycles/${encodeURIComponent(cycle)}/consolidation/${encodeURIComponent(companyCode)}`
    ),

  rejectSubmission: (submissionId: string, comment: string, flaggedCurrencies: string[]) =>
    request<SubmissionData>(`/api/submissions/${encodeURIComponent(submissionId)}/reject`, "POST", {
      comment,
      flagged_currencies: flaggedCurrencies
    }),

  approveSubmission: (submissionId: string) =>
    request<ApprovalRecord>(`/api/submissions/${encodeURIComponent(submissionId)}/approve`, "POST"),

  exportTreasuryPackage: (approvalId: string, format: "xlsx" | "csv", cycle: string) =>
    downloadFile(
      `/api/approvals/${encodeURIComponent(approvalId)}/export?format=${format}`,
      `Treasury_Handoff_${cycle}.${format}`,
      "POST"
    ),

  acknowledgeApproval: (approvalId: string) =>
    request<ApprovalRecord>(
      `/api/approvals/${encodeURIComponent(approvalId)}/acknowledge`,
      "POST"
    ),

  getNotifications: () =>
    request<{ notifications: NotificationItem[]; unread_count: number }>("/api/notifications"),

  sendNudge: (originCycle: string, companyCode: string, message: string, submissionId?: string) =>
    request<NotificationItem>("/api/notifications/nudge", "POST", {
      origin_cycle: originCycle,
      company_code: companyCode,
      message,
      submission_id: submissionId ?? null
    }),

  readOrReplyNotification: (notificationId: string, replyText?: string) =>
    request<NotificationItem>(
      `/api/notifications/${encodeURIComponent(notificationId)}/read`,
      "POST",
      replyText ? { reply_text: replyText } : {}
    ),

  getAuditAccuracy: (currency = "ALL_FX", horizon = 1) =>
    request<AuditAccuracyData>(
      `/api/audit/accuracy?currency=${encodeURIComponent(currency)}&horizon=${horizon}`
    ),

  exportAuditOverridesXlsx: (currency = "ALL_FX", horizon = 1) =>
    downloadFile(
      `/api/audit/accuracy/export.xlsx?currency=${encodeURIComponent(currency)}&horizon=${horizon}`,
      `Override_Evaluations_${currency}_H${horizon}.xlsx`,
      "GET"
    ),

  getAuditRuns: () => request<AuditRunsData>("/api/audit/runs"),

  getAuditTrail: (params?: { cycle?: string; role?: string; action?: string }) => {
    const q = new URLSearchParams();
    if (params?.cycle) q.set("cycle", params.cycle);
    if (params?.role) q.set("role", params.role);
    if (params?.action) q.set("action", params.action);
    const qs = q.toString();
    return request<{ events: AuditTrailEvent[]; total: number }>(
      `/api/audit/trail${qs ? `?${qs}` : ""}`
    );
  },

  exportAuditTrailCsv: (cycle?: string) =>
    downloadFile(
      `/api/audit/trail/export.csv${cycle ? `?cycle=${encodeURIComponent(cycle)}` : ""}`,
      "AR_Forecast_Audit_Trail.csv",
      "GET"
    ),

  triggerRecalculate: (payload: {
    origin_cycle: string;
    company_code?: string;
    mode: "recalibrate" | "full_pipeline";
    variant: "PLAN_ORG" | "C0";
    band_method: "rms_student_t" | "rms_normal" | "conformal_abs_z";
    with_unlinked: boolean;
    cutoff_date?: string;
    use_rpt_cache?: boolean;
  }) =>
    request<{
      status: string;
      mode: string;
      run_id?: string;
      job?: RecalcJobStatus;
    }>("/api/predictions/recalculate", "POST", payload),

  getRecalcJob: (jobId: string) =>
    request<RecalcJobStatus>(`/api/predictions/jobs/${encodeURIComponent(jobId)}`),

  resetDemoCycle: (originCycle: string) =>
    request<{ reset: boolean }>("/api/demo/reset", "POST", { origin_cycle: originCycle })
};
