/** Build deterministic Chart.js specifications for estimated EUR cost. */

import { tokenCostEur, usageCostEur } from "./usage-cost.js";

export const COST_TYPES = [
  { key: "input_tokens", label: "Raw input", color: "#0a6ed1" },
  { key: "cache_read_input_tokens", label: "Cache read", color: "#7f56d9" },
  { key: "cache_write_input_tokens", label: "Cache write", color: "#e76500" },
  { key: "output_tokens", label: "Output", color: "#256f3a" }
];

/** Return all models reported by HANA in a stable, deterministic order. */
export function usageModels(rows) {
  const seen = new Set(rows.map((row) => row.model || "unknown"));
  return [...seen].sort((left, right) => left.localeCompare(right));
}

/** Return estimated EUR for one sparse usage category. */
function cost(row, key) {
  return tokenCostEur(row?.[key], key);
}

/** Turn a snake-case operation identifier into a concise chart label. */
export function humanizeOperation(key) {
  if (!key) return "unknown";
  const words = String(key).replace(/_/g, " ").trim();
  const sentence = words.charAt(0).toUpperCase() + words.slice(1);
  return sentence.replace(/\bKg\b/g, "KG").replace(/\bQa\b/g, "QA");
}

/** Build model-labelled input and output bars for every usage day. */
export function usageTimeseriesChartSpec(points) {
  const days = [...new Set(points.map((point) => point.day))];
  const models = usageModels(points);
  const values = new Map(points.map((point) => [
    `${point.day}\u0000${point.model || "unknown"}`,
    point
  ]));
  const bars = days.flatMap((day) => models.flatMap((model) => [
    { day, model, kind: "Input" },
    { day, model, kind: "Output" }
  ]));
  const labels = bars.map((bar) => [bar.day, bar.model, bar.kind]);
  const datasets = COST_TYPES.map((type) => ({
    label: type.label,
    data: bars.map((bar) => {
      const point = values.get(`${bar.day}\u0000${bar.model}`);
      const isOutput = type.key === "output_tokens";
      return bar.kind === (isOutput ? "Output" : "Input")
        ? cost(point, type.key)
        : 0;
    }),
    backgroundColor: type.color,
    stack: "cost"
  }));

  return { labels, datasets, stacked: true, currency: "EUR" };
}

/** Build horizontal operation bars with the four cost categories stacked. */
export function usageOperationChartSpec(groups) {
  const labels = groups.map((group) => humanizeOperation(group.group));
  return {
    labels,
    datasets: COST_TYPES.map((type) => ({
      label: type.label,
      data: groups.map((group) => cost(group, type.key)),
      backgroundColor: type.color,
      stack: "cost"
    })),
    horizontal: true,
    stacked: true,
    currency: "EUR"
  };
}

/** Build model-labelled stacked bars for every product, zero-filling gaps. */
export function usageProductChartSpec(groups) {
  const totals = new Map();
  for (const group of groups) {
    const label = group.group || "unattributed";
    totals.set(label, (totals.get(label) || 0) + usageCostEur(group));
  }
  const labels = [...totals.keys()].sort((left, right) => (
    totals.get(right) - totals.get(left) || left.localeCompare(right)
  ));
  const models = usageModels(groups);
  const values = new Map(groups.map((group) => [
    `${group.group || "unattributed"}\u0000${group.model || "unknown"}`,
    group
  ]));
  const bars = labels.flatMap((label) => models.map((model) => ({ label, model })));
  const datasets = COST_TYPES.map((type) => ({
    label: type.label,
    data: bars.map((bar) => cost(values.get(`${bar.label}\u0000${bar.model}`), type.key)),
    backgroundColor: type.color
  }));

  return {
    labels: bars.map((bar) => [bar.label, bar.model]),
    datasets,
    horizontal: true,
    stacked: true,
    modelCount: models.length,
    productCount: labels.length,
    currency: "EUR"
  };
}

/** Return a legible product-chart height for all discovered model/cost bars. */
export function usageProductChartHeight(productCount, modelCount) {
  return Math.max(320, productCount * Math.max(1, modelCount) * 44);
}
