/**
 * Choice of the forecast cycle that a page opens with.
 */
import type { CycleInfo } from "../types/workbench";

/**
 * Cycle to open by default: the newest one that is still open, or the newest one when all are closed.
 *
 * @param cycles cycles of the company code, newest first.
 * @returns cycle (YYYY-MM), or an empty text without cycles.
 */
export function defaultCycle(cycles: Pick<CycleInfo, "origin_cycle" | "is_historical">[]): string {
  return (cycles.find((c) => !c.is_historical) ?? cycles[0])?.origin_cycle ?? "";
}

/**
 * Cycle to show after the list changes: the one already on screen if it is still in the list, else the default one.
 *
 * @param current cycle on screen.
 * @param cycles  cycles of the company code, newest first.
 * @returns cycle (YYYY-MM).
 */
export function keepOrDefaultCycle(current: string, cycles: Pick<CycleInfo, "origin_cycle" | "is_historical">[]): string {
  return cycles.some((c) => c.origin_cycle === current) ? current : defaultCycle(cycles);
}
