import { useState } from "react";
import { DotKey, Legend, Tooltip, useWidth } from "./common";
import { log, logTickLabel, logTicks } from "./scales";

export type DotSeries = { id: string; name: string; color: string; values: number[] };

const M = { top: 12, right: 16, bottom: 44, left: 56 };

/**
 * Categories along x, values on a log y-axis, one dot per series per
 * category. Zeros can't sit on a log axis: they are drawn hollow on the
 * floor and say "0" in the tooltip.
 */
export function DotPlot({ categories, series, yDomain, yLabel, xLabel, format, height = 260, detail }: {
  categories: string[]; series: DotSeries[]; yDomain: [number, number]; yLabel: string; xLabel: string;
  format: (v: number) => string; height?: number; detail?: (i: number) => string;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const plotW = Math.max(0, width - M.left - M.right);
  const plotH = height - M.top - M.bottom;
  const band = categories.length ? plotW / categories.length : 0;
  const sy = log(yDomain, [plotH, 0]);
  const cx = (i: number) => band * (i + 0.5);
  // Offset series sideways so dots at similar values don't hide each other
  const off = (k: number) => (k - (series.length - 1) / 2) * 10;
  const anyZero = series.some((s) => s.values.some((v) => v <= 0));

  return (
    <div className="chart" ref={ref}>
      <Legend items={[
        ...series.map((s) => ({ key: <DotKey color={s.color} />, name: s.name })),
        ...(anyZero ? [{ key: <DotKey color="" hollow />, name: "No frauds observed (0)" }] : []),
      ]} />
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label={`${yLabel} by ${xLabel}`}>
          <g transform={`translate(${M.left},${M.top})`}>
            {logTicks(...yDomain).map((t) => (
              <g key={t}>
                <line x1={0} x2={plotW} y1={sy(t)} y2={sy(t)} stroke="var(--grid)" />
                <text className="tick" x={-8} y={sy(t)} dy="0.32em" textAnchor="end">{logTickLabel(t)}</text>
              </g>
            ))}
            <line x1={0} x2={plotW} y1={plotH} y2={plotH} stroke="var(--axis)" />
            {categories.map((c, i) => (
              <text key={c} className="tick" x={cx(i)} y={plotH + 16} textAnchor="middle">{c}</text>
            ))}
            <text x={plotW / 2} y={plotH + 36} textAnchor="middle">{xLabel}</text>
            <text transform={`translate(${-44},${plotH / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>

            {hover !== null && (
              <rect x={band * hover} width={band} height={plotH} fill="var(--accent-wash)" />
            )}
            {series.map((s, k) =>
              s.values.map((v, i) => v > 0 ? (
                <circle key={`${s.id}${i}`} cx={cx(i) + off(k)} cy={sy(v)} r={4.5} fill={s.color}
                        stroke="var(--surface-1)" strokeWidth={2} />
              ) : (
                <circle key={`${s.id}${i}`} cx={cx(i) + off(k)} cy={plotH} r={4}
                        fill="var(--surface-1)" stroke="var(--text-secondary)" strokeWidth={2} />
              )),
            )}
            {categories.map((c, i) => (
              <rect key={`hit${c}`} x={band * i} width={band} height={plotH} fill="transparent"
                    tabIndex={0} aria-label={`${xLabel} ${c}: ${series.map((s) => `${s.name} ${format(s.values[i] ?? 0)}`).join(", ")}`}
                    onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)}
                    onFocus={() => setHover(i)} onBlur={() => setHover(null)} />
            ))}
          </g>
        </svg>
      )}
      {hover !== null && (
        <Tooltip x={M.left + cx(hover)} y={M.top + 8} width={width}
                 title={`${xLabel} ${categories[hover]}${detail ? ` · ${detail(hover)}` : ""}`}
                 rows={series.map((s) => {
                   const v = s.values[hover] ?? 0;
                   return { key: <DotKey color={s.color} hollow={v <= 0} />, value: format(v), name: s.name };
                 })} />
      )}
    </div>
  );
}
