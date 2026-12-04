/**
 * Thin Chart.js wrappers used across the cockpit dashboards.
 *
 * Chart.js is already a project dependency. Each factory owns the lifecycle of
 * one chart bound to a <canvas>: it destroys any previous chart on that canvas
 * before drawing, so re-rendering a page (the router re-injects HTML on every
 * navigation) never leaks Chart instances or throws "canvas already in use".
 */
import Chart from "chart.js/auto";

// One chart per canvas element; replaced on redraw.
const _charts = new WeakMap();

function _mount(canvas, config) {
  if (!canvas) return null;
  const existing = _charts.get(canvas);
  if (existing) existing.destroy();
  const chart = new Chart(canvas, config);
  _charts.set(canvas, chart);
  return chart;
}

/**
 * Render a horizontal or vertical bar chart from complete Chart.js datasets.
 * @param {HTMLCanvasElement} canvas
 * @param {{labels:(string|string[])[],datasets:object[],horizontal?:boolean,stacked?:boolean,currency?:string|null}} spec
 */
export function barDatasets(
  canvas,
  { labels, datasets, horizontal = false, stacked = false, currency = null }
) {
  const currencyFormatter = currency
    ? new Intl.NumberFormat(undefined, {
        style: "currency",
        currency,
        minimumFractionDigits: 2,
        maximumFractionDigits: 6
      })
    : null;
  const categoryScale = {
    type: "category",
    stacked,
    ticks: {
      autoSkip: !horizontal,
      callback(value) {
        return this.getLabelForValue(value);
      }
    }
  };
  const valueScale = {
    type: "linear",
    beginAtZero: true,
    stacked,
    ticks: currencyFormatter
      ? { callback: (value) => currencyFormatter.format(value) }
      : undefined
  };
  return _mount(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: datasets.map((dataset) => ({ borderRadius: 4, ...dataset }))
    },
    options: {
      indexAxis: horizontal ? "y" : "x",
      plugins: {
        legend: {
          display: datasets.some((dataset) => Boolean(dataset.label)),
          position: "top"
        },
        tooltip: currencyFormatter ? {
          callbacks: {
            label: (context) =>
              `${context.dataset.label || "Cost"}: ${currencyFormatter.format(context.raw || 0)}`
          }
        } : undefined
      },
      scales: horizontal
        ? { x: valueScale, y: categoryScale }
        : { x: categoryScale, y: valueScale },
      responsive: true,
      maintainAspectRatio: false
    }
  });
}
