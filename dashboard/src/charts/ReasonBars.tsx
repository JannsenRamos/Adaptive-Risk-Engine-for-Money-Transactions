import { fixed } from "../format";
import { useWidth } from "./common";

export type ReasonRow = { feature: string; label: string; value: string; shap: number };

const ROW = 30;
const BAR = 14;
const LABEL_W = 170;
const VALUE_W = 56;

/**
 * Diverging bars from a centre line: right = raises risk (series 2),
 * left = lowers risk (series 1). Direction is also written out, so it
 * never rests on colour alone.
 */
export function ReasonBars({ rows }: { rows: ReasonRow[] }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const plotW = Math.max(0, width - LABEL_W - VALUE_W * 2);
  const half = plotW / 2;
  const max = Math.max(1e-9, ...rows.map((r) => Math.abs(r.shap)));
  const height = rows.length * ROW + 22;
  const bar = (v: number, y: number) => {
    const w = (Math.abs(v) / max) * half;
    const r = Math.min(4, w / 2);
    // Rounded at the data end only, square at the centre line
    return v >= 0
      ? `M${half},${y}H${half + w - r}Q${half + w},${y} ${half + w},${y + r}V${y + BAR - r}Q${half + w},${y + BAR} ${half + w - r},${y + BAR}H${half}Z`
      : `M${half},${y}H${half - w + r}Q${half - w},${y} ${half - w},${y + r}V${y + BAR - r}Q${half - w},${y + BAR} ${half - w + r},${y + BAR}H${half}Z`;
  };
  return (
    <div className="chart" ref={ref}>
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label="Top reasons for this score">
          <text x={LABEL_W + VALUE_W + half - 6} y={10} textAnchor="end">← lowers risk</text>
          <text x={LABEL_W + VALUE_W + half + 6} y={10}>raises risk →</text>
          {rows.map((r, i) => {
            const y = 22 + i * ROW;
            const tipX = LABEL_W + VALUE_W + half + (r.shap >= 0 ? 1 : -1) * ((Math.abs(r.shap) / max) * half + 6);
            return (
              <g key={r.feature}>
                <title>{`${r.label} = ${r.value}: ${r.shap >= 0 ? "raises" : "lowers"} the score by ${fixed(Math.abs(r.shap), 2)} log-odds`}</title>
                <text x={0} y={y + BAR / 2} dy="0.32em" className="label-strong">{r.label}</text>
                <text x={LABEL_W + VALUE_W - 8} y={y + BAR / 2} dy="0.32em" textAnchor="end" className="tick">{r.value}</text>
                <path d={bar(r.shap, y)} transform={`translate(${LABEL_W + VALUE_W},0)`}
                      fill={r.shap >= 0 ? "var(--series-2)" : "var(--series-1)"} />
                <text x={tipX} y={y + BAR / 2} dy="0.32em" textAnchor={r.shap >= 0 ? "start" : "end"} className="tick">
                  {r.shap >= 0 ? "+" : "−"}{fixed(Math.abs(r.shap), 2)}
                </text>
              </g>
            );
          })}
          <line x1={LABEL_W + VALUE_W + half} x2={LABEL_W + VALUE_W + half} y1={16} y2={height - 4} stroke="var(--axis)" />
        </svg>
      )}
    </div>
  );
}
