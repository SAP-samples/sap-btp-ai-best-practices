/**
 * Plain-language description of how a forecast's P10-P90 range was calibrated
 * (docs/band-calibration-backfill.md).
 *
 * The range width is the model's own uncertainty, scaled by a factor learned from
 * the errors of earlier forecasts whose month had already closed. The API sends
 * per forecast line:
 *  - band_k_source: PRIOR (no earlier forecasts: default width), SHRUNK_* (a few
 *    earlier forecasts, pulled toward the default width), EXACT (at least 4 earlier
 *    forecasts of the same currency and horizon), EOM_ROLLING (month-end model run)
 *    or APP_RECALIBRATE (recalculated in the app with its simpler rule);
 *  - band_n_past: earlier forecasts of the same currency and horizon used;
 *  - band_n_donor: of which borrowed from the forecast version without sales plan
 *    (for months before the first sales-plan snapshot, January 2026).
 */

export interface BandCalibrationInfo {
  band_k_source?: string | null;
  band_n_past?: number | null;
  band_n_donor?: number | null;
}

/**
 * One sentence that says how the range of a forecast was calibrated.
 *
 * @param info calibration fields of a forecast line or series point.
 * @returns text for a tooltip or caption; empty when the line has no range.
 */
export function bandCalibrationLabel(info: BandCalibrationInfo | null | undefined): string {
  const src = info?.band_k_source ?? null;
  if (!src) return "";
  const n = info?.band_n_past ?? 0;
  const donor = info?.band_n_donor ?? 0;
  const borrowed = donor > 0 ? ` (${donor} of them from the forecast without sales plan)` : "";
  switch (src) {
    case "PRIOR":
      return "Default width: no earlier forecasts to calibrate on yet";
    case "EXACT":
      return `Calibrated on ${n} earlier forecasts${borrowed}`;
    case "EOM_ROLLING":
      return "Calibrated on earlier month-end forecasts of the same model";
    case "APP_RECALIBRATE":
      return `Recalculated in the app from ${n} earlier forecasts`;
    default:
      // SHRUNK_EXACT, SHRUNK_SEG, SHRUNK_H, SHRUNK_FAMILY
      return n > 0
        ? `Partly calibrated: ${n} earlier forecasts${borrowed}, pulled toward the default width`
        : "Partly calibrated: earlier forecasts of other currencies or horizons, pulled toward the default width";
  }
}
