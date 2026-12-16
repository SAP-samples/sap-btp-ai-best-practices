/**
 * Plain-language "Data source" explanations for AI numbers (Phase 2 of
 * docs/ui-presentation-refresh.md).
 *
 * Each builder turns fields the API already returns into a short explanation of where a
 * number comes from. Nothing is estimated or made up here: when a field is missing (for
 * example an older run without a stored range) the text says so.
 *
 * The functions are pure (no React) so they can be unit-tested (tests/data_sources.test.ts)
 * and are rendered by components/DataSourceButton.tsx.
 */
import type { ConfidenceTier, SubmissionLine } from "../types/workbench";
import { bandCalibrationLabel, type BandCalibrationInfo } from "./bandCalibration.ts";
import { fmtAmount, fmtMonth } from "./format.ts";

/** Content of one data-source popover: a title and a list of paragraphs. */
export interface DataSourceContent {
  /** Popover title, e.g. "AI Forecast". The component prefixes it with "Data source:". */
  title: string;
  /** Paragraphs, in reading order. */
  paragraphs: string[];
  /** Optional list of "label: value" rows (the source split). */
  rows?: Array<{ label: string; value: string }>;
}

/** One forecast source with its amount (same shape as DrilldownData.components). */
export interface ForecastSourcePart {
  label: string;
  amount_dc: number;
}

/** Run details shown as the last paragraph of every popover. */
export interface RunProvenance {
  run_id?: string | null;
  cutoff_date?: string | null;
}

/**
 * Source labels of a submission line, in the same words the drill-down API uses
 * (DrilldownData.components[].label), so the popover and the review page agree.
 */
export const SOURCE_LABELS = {
  open_invoices: "Open Invoices",
  open_orders: "Open Sales Orders",
  sales_plan: "Sales Plan / Unordered Demand",
  unlinked_cash: "Unlinked Cash Receipts"
} as const;

/**
 * Last paragraph of a popover: which model run and data cut-off produced the number.
 *
 * @param run run id and cut-off date (either may be missing).
 * @returns the sentence, or null when neither is known.
 */
export function provenanceText(run: RunProvenance | null | undefined): string | null {
  const id = run?.run_id ? run.run_id.slice(0, 8) : null;
  const cutoff = run?.cutoff_date ?? null;
  if (!id && !cutoff) return null;
  if (id && cutoff) return `Model run ${id}, using data up to the cut-off date ${cutoff}.`;
  return id ? `Model run ${id}.` : `Data up to the cut-off date ${cutoff}.`;
}

/**
 * The four AI sources of a submission line, labelled like the drill-down API.
 *
 * @param line submission line.
 * @returns the parts in a fixed order (open invoices, orders, sales plan, unlinked cash).
 */
export function lineSourceParts(line: SubmissionLine): ForecastSourcePart[] {
  return [
    { label: SOURCE_LABELS.open_invoices, amount_dc: line.ai_open_invoices },
    { label: SOURCE_LABELS.open_orders, amount_dc: line.ai_open_orders },
    { label: SOURCE_LABELS.sales_plan, amount_dc: line.ai_sales_plan },
    { label: SOURCE_LABELS.unlinked_cash, amount_dc: line.ai_unlinked_cash }
  ];
}

/**
 * Where the AI cash-receipts forecast of one currency comes from: the sum of its sources.
 *
 * @param input currency, forecast value, target month, source parts and run details.
 * @returns the popover content.
 */
export function forecastSource(input: {
  currency: string;
  value: number | null | undefined;
  targetMonth?: string | null;
  parts: ForecastSourcePart[];
  run?: RunProvenance | null;
}): DataSourceContent {
  const { currency, value, targetMonth, parts, run } = input;
  const month = targetMonth ? ` for ${fmtMonth(targetMonth)}` : "";
  const paragraphs: string[] = [];
  if (value == null) {
    paragraphs.push("No AI forecast is stored for this currency in this run.");
  } else if (parts.length === 0) {
    paragraphs.push(
      `The AI forecast${month} is ${fmtAmount(value, currency)}. The split by source is not stored for this run.`
    );
  } else {
    paragraphs.push(
      `The AI forecast${month} is ${fmtAmount(value, currency)}: the cash the model expects to reach the bank, added up from ${parts.length} sources.`
    );
  }
  const total = parts.reduce((s, p) => s + Math.max(0, p.amount_dc), 0);
  const rows =
    value != null && parts.length > 0
      ? parts.map((p) => ({
          label: p.label,
          value: `${fmtAmount(p.amount_dc, currency)}${total > 0 ? ` (${((Math.max(0, p.amount_dc) / total) * 100).toFixed(1)} %)` : ""}`
        }))
      : undefined;
  const prov = provenanceText(run);
  if (prov) paragraphs.push(prov);
  return { title: "AI Forecast", paragraphs, rows };
}

/**
 * What the P10-P90 range and the prudent P33 mean, and how the range was calibrated.
 *
 * @param input currency, P10/P33/P90 (any may be missing), calibration fields, run details.
 * @param title popover title (default "AI Range (P10–P90)").
 * @returns the popover content.
 */
export function rangeSource(
  input: {
    currency: string;
    p10: number | null | undefined;
    p33?: number | null;
    p90: number | null | undefined;
    calibration?: BandCalibrationInfo | null;
    run?: RunProvenance | null;
  },
  title = "AI Range (P10–P90)"
): DataSourceContent {
  const { currency, p10, p33, p90, calibration, run } = input;
  const paragraphs: string[] = [];
  if (p10 == null || p90 == null) {
    paragraphs.push("No P10–P90 range is stored for this forecast in this run.");
  } else {
    paragraphs.push(
      `P10 is ${fmtAmount(p10, currency)} and P90 is ${fmtAmount(p90, currency)}. The actual result is expected to fall between them in about 8 of 10 months: below P10 about 1 time in 10, above P90 about 1 time in 10.`
    );
    if (p33 != null) {
      paragraphs.push(
        `Prudent P33 is ${fmtAmount(p33, currency)}: the actual result is expected to be at least this high in about 2 of 3 months.`
      );
    }
  }
  const calib = bandCalibrationLabel(calibration);
  if (calib) paragraphs.push(`${calib}.`);
  const prov = provenanceText(run);
  if (prov) paragraphs.push(prov);
  return { title, paragraphs };
}

/**
 * The confidence tier and the reason the model stored for it.
 *
 * @param tier High / Medium / Low (or missing).
 * @param reason stored reason text (or missing).
 * @param title popover title (default "AI Confidence").
 * @returns the popover content.
 */
export function confidenceSource(
  tier: ConfidenceTier | null | undefined,
  reason: string | null | undefined,
  title = "AI Confidence"
): DataSourceContent {
  if (!tier) return { title, paragraphs: ["No confidence tier is stored for this forecast in this run."] };
  return {
    title,
    paragraphs: [
      `Confidence is ${tier}. It mainly reflects how wide the P10–P90 range is compared with the forecast (High up to ±20 %, Medium up to ±35 %, Low beyond); an outdated sales plan or a missing calibration history can also set it.`,
      reason ? `Reason stored with the forecast: ${reason}` : "No reason text is stored for this run."
    ]
  };
}

/**
 * Where the AI invoice-postings forecast comes from.
 *
 * @param input currency, value, target month and run details.
 * @returns the popover content.
 */
export function postingsSource(input: {
  currency: string;
  value: number | null | undefined;
  targetMonth?: string | null;
  run?: RunProvenance | null;
}): DataSourceContent {
  const { currency, value, targetMonth, run } = input;
  const month = targetMonth ? ` in ${fmtMonth(targetMonth)}` : "";
  const paragraphs =
    value == null
      ? ["No AI invoice postings forecast is stored for this run."]
      : [
          `The model expects ${fmtAmount(value, currency)} of new invoices to be posted${month}.`,
          "It adds up invoices expected from open sales orders and from the sales plan, before the step that turns invoices into cash receipts."
        ];
  const prov = provenanceText(run);
  if (prov) paragraphs.push(prov);
  return { title: "AI Invoice Postings", paragraphs };
}

/**
 * How an AI total in EUR is built from the currency lines (for example "AI Baseline
 * (6 Hedged FX)"): the EUR value of each line, added up.
 *
 * @param lines submission lines.
 * @param hedgedOnly true to keep only the hedged foreign currencies (EUR excluded).
 * @param run run details.
 * @param cycle origin cycle of the exchange rates (shown in the text when given).
 * @returns the popover content with one row per currency.
 */
export function aiTotalSource(
  lines: SubmissionLine[],
  hedgedOnly: boolean,
  run?: RunProvenance | null,
  cycle?: string | null
): DataSourceContent {
  const kept = lines.filter((l) => !hedgedOnly || l.is_hedged_fx);
  const total = kept.reduce((s, l) => s + l.ai_total_eur, 0);
  const scope = hedgedOnly ? "hedged foreign currencies" : "currencies";
  const rates = cycle ? ` at the exchange rates of cycle ${cycle}` : "";
  const paragraphs = [
    kept.length === 0
      ? `No ${scope} in this submission.`
      : `${fmtAmount(total, "EUR")} is the sum of the AI forecasts of the ${kept.length} ${scope}, each converted to EUR${rates}.`
  ];
  const prov = provenanceText(run);
  if (prov) paragraphs.push(prov);
  return {
    title: hedgedOnly ? "AI Baseline (Hedged FX)" : "AI Baseline",
    paragraphs,
    rows: kept.map((l) => ({
      label: l.currency,
      value: `${fmtAmount(l.ai_baseline_dc, l.currency)} = ${fmtAmount(l.ai_total_eur, "EUR")}`
    }))
  };
}

/**
 * What one AI column of the submission table shows (a description of the column, not of
 * one row). Used by the column headers.
 */
export const COLUMN_SOURCES: Record<"ai_forecast" | "ai_range" | "confidence" | "ai_postings" | "ai_postings_range", DataSourceContent> = {
  ai_forecast: {
    title: "AI Forecast column",
    paragraphs: [
      "Cash the model expects to receive from customers in the target month, in the document currency (DC), with the EUR value below.",
      "It adds up four sources: open invoices, open sales orders, the sales plan and unlinked cash receipts. Open the Review page of a currency to see its split."
    ]
  },
  ai_range: {
    title: "AI Range column",
    paragraphs: [
      "P10 to P90: the range the actual cash is expected to fall in about 8 of 10 months. Its width is learned from the errors of earlier forecasts. Hover a cell for the exact values."
    ]
  },
  confidence: {
    title: "Confidence column",
    paragraphs: [
      "High, Medium or Low: mainly how wide the P10–P90 range is compared with the forecast (High up to ±20 %, Medium up to ±35 %). Hover a value for the reason stored with the forecast."
    ]
  },
  ai_postings: {
    title: "AI Postings column",
    paragraphs: [
      "New invoices the model expects to be posted in the target month, from open sales orders and the sales plan, before they are turned into cash receipts."
    ]
  },
  ai_postings_range: {
    title: "AI Postings Range column",
    paragraphs: [
      "P10 to P90 of the AI invoice postings: the range the actual postings are expected to fall in about 8 of 10 months. Empty for runs made before this range existed."
    ]
  }
};
