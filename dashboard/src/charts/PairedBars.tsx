import { useState } from "react";
import { Legend, RectKey, Tooltip, useWidth } from "./common";
import { linear } from "./scales";

export type PairedRow = { id: string; label: string; a: number; b: number; detail?: string };

const BAR = 14;
const GAP = 2;          // surface gap between the pair
const ROW = 50;

/**
 * Two horizontal bars per category on a 0–100% scale: `a` recedes (muted),
 * `b` is emphasised. Values sit at the bar tips; one row hovers as a unit.
 */
export function PairedBars({ rows, aName, bName, format, labelWidth = 150 }: {
  rows: PairedRow[]; aName: string; bName: string; format: (v: number) => string; labelWidth?: number;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const tipRoom = 52;
  const plotW = Math.max(0, width - labelWidth - tipRoom);
  const sx = linear([0, 1], [0, plotW]);
  const height = rows.length * ROW + 28;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const path = (w: number, y: number) => {
    if (w <= 0) return "";
    const r = Math.min(4, w / 2);
    return `M0,${y}H${w - r}Q${w},${y} ${w},${y + r}V${y + BAR - r}Q${w},${y + BAR} ${w - r},${y + BAR}H0Z`;
  };

  return (
    <div className="chart" ref={ref}>
      <Legend items={[
        { key: <RectKey color="var(--muted-mark)" />, name: aName },
        { key: <RectKey color="var(--text-primary)" />, name: bName },
      ]} />
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label={`${aName} and ${bName} by category`}>
          <g transform={`translate(${labelWidth},4)`}>
            {ticks.map((t) => (
              <g key={t}>
                <line x1={sx(t)} x2={sx(t)} y1={0} y2={rows.length * ROW} stroke="var(--grid)" />
                <text className="tick" x={sx(t)} y={rows.length * ROW + 16} textAnchor="middle">{format(t)}</text>
              </g>
            ))}
            {hover !== null && <rect x={-labelWidth} y={hover * ROW} width={width} height={ROW} fill="var(--accent-wash)" />}
            {rows.map((r, i) => {
              const y = i * ROW + (ROW - (BAR * 2 + GAP)) / 2;
              return (
                <g key={r.id}>
                  <text x={-10} y={y + BAR + GAP / 2} dy="0.32em" textAnchor="end" className="label-strong">{r.label}</text>
                  <path d={path(sx(r.a), y)} fill="var(--muted-mark)" />
                  <text x={sx(r.a) + 6} y={y + BAR / 2} dy="0.32em" className="tick">{format(r.a)}</text>
                  <path d={path(sx(r.b), y + BAR + GAP)} fill="var(--text-primary)" />
                  <text x={sx(r.b) + 6} y={y + BAR + GAP + BAR / 2} dy="0.32em" className="tick">{format(r.b)}</text>
                  <rect x={-labelWidth} y={i * ROW} width={width} height={ROW} fill="transparent" tabIndex={0}
                        aria-label={`${r.label}: ${aName} ${format(r.a)}, ${bName} ${format(r.b)}`}
                        onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)}
                        onFocus={() => setHover(i)} onBlur={() => setHover(null)} />
                </g>
              );
            })}
            <line x1={0} x2={0} y1={0} y2={rows.length * ROW} stroke="var(--axis)" />
          </g>
        </svg>
      )}
      {hover !== null && rows[hover] && (
        <Tooltip x={labelWidth + sx(Math.max(rows[hover].a, rows[hover].b))} y={hover * ROW + 4} width={width}
                 title={rows[hover].label + (rows[hover].detail ? ` · ${rows[hover].detail}` : "")}
                 rows={[
                   { key: <RectKey color="var(--muted-mark)" />, value: format(rows[hover].a), name: aName },
                   { key: <RectKey color="var(--text-primary)" />, value: format(rows[hover].b), name: bName },
                 ]} />
      )}
    </div>
  );
}
