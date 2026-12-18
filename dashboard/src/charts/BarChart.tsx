import { useState } from "react";
import { RectKey, Tooltip, useWidth, type TooltipRow } from "./common";
import { linear, niceMax, niceTicks } from "./scales";

export type BarRow = {
  id: string;
  label: string;
  value: number;
  ci?: [number, number];
  emphasis?: boolean;
  tooltip?: TooltipRow[];
};

const BAR = 18;     // ≤ 24px: never fill the slot
const ROW = 34;

/**
 * Horizontal bars from one baseline: 4px rounded data-end, square at the
 * baseline, value at the tip. One series: emphasised rows take series 1,
 * the rest recede. Optional 95% interval whiskers.
 */
export function BarChart({ rows, format, tickFormat, labelWidth = 200, xLabel }: {
  rows: BarRow[]; format: (v: number) => string; tickFormat: (v: number) => string;
  labelWidth?: number; xLabel?: string;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const tipRoom = 70;
  const plotW = Math.max(0, width - labelWidth - tipRoom);
  const max = niceMax(Math.max(...rows.map((r) => Math.max(r.value, r.ci?.[1] ?? 0))), 4);
  const sx = linear([0, max], [0, plotW]);
  const height = rows.length * ROW + (xLabel ? 40 : 24);
  const plotH = rows.length * ROW;
  const anyEmph = rows.some((r) => r.emphasis);

  const barPath = (w: number, y: number) => {
    const r = Math.min(4, w / 2);
    return `M0,${y}H${w - r}Q${w},${y} ${w},${y + r}V${y + BAR - r}Q${w},${y + BAR} ${w - r},${y + BAR}H0Z`;
  };

  return (
    <div className="chart" ref={ref}>
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label={rows.map((r) => `${r.label}: ${format(r.value)}`).join("; ")}>
          <g transform={`translate(${labelWidth},0)`}>
            {niceTicks(0, max, 4).map((t) => (
              <g key={t}>
                <line x1={sx(t)} x2={sx(t)} y1={0} y2={plotH} stroke="var(--grid)" />
                <text className="tick" x={sx(t)} y={plotH + 14} textAnchor="middle">{tickFormat(t)}</text>
              </g>
            ))}
            <line x1={0} x2={0} y1={0} y2={plotH} stroke="var(--axis)" />
            {xLabel && <text x={plotW / 2} y={plotH + 32} textAnchor="middle">{xLabel}</text>}
          </g>
          {rows.map((r, i) => {
            const y = i * ROW + (ROW - BAR) / 2;
            const w = Math.max(0, sx(r.value));
            const color = !anyEmph || r.emphasis ? "var(--series-1)" : "var(--muted-mark)";
            const tipX = Math.max(w, r.ci ? sx(r.ci[1]) : 0) + 8;
            return (
              <g key={r.id}>
                {hover === i && <rect x={0} y={i * ROW} width={width} height={ROW} fill="var(--accent-wash)" />}
                <text className={r.emphasis ? "label-strong" : undefined} x={labelWidth - 10} y={y + BAR / 2}
                      dy="0.32em" textAnchor="end">{r.label}</text>
                <g transform={`translate(${labelWidth},0)`}>
                  <path d={barPath(w, y)} fill={color} />
                  {r.ci && (
                    <g stroke="var(--text-secondary)" strokeWidth={1.5}>
                      <line x1={sx(r.ci[0])} x2={sx(r.ci[1])} y1={y + BAR / 2} y2={y + BAR / 2} />
                      <line x1={sx(r.ci[0])} x2={sx(r.ci[0])} y1={y + 4} y2={y + BAR - 4} />
                      <line x1={sx(r.ci[1])} x2={sx(r.ci[1])} y1={y + 4} y2={y + BAR - 4} />
                    </g>
                  )}
                  <text className="label-strong tick" x={tipX} y={y + BAR / 2} dy="0.32em">{format(r.value)}</text>
                </g>
                <rect x={0} y={i * ROW} width={width} height={ROW} fill="transparent" tabIndex={0}
                      aria-label={`${r.label}: ${format(r.value)}${r.ci ? `, 95% interval ${format(r.ci[0])} to ${format(r.ci[1])}` : ""}`}
                      onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)}
                      onFocus={() => setHover(i)} onBlur={() => setHover(null)} />
              </g>
            );
          })}
        </svg>
      )}
      {hover !== null && rows[hover] && (
        <Tooltip x={labelWidth + sx(rows[hover].value)} y={hover * ROW} width={width} title={rows[hover].label}
                 rows={rows[hover].tooltip ?? [{
                   key: <RectKey color="var(--series-1)" />, value: format(rows[hover].value), name: "",
                 }]} />
      )}
    </div>
  );
}
