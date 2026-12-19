import { useMemo, useState, type KeyboardEvent, type PointerEvent } from "react";
import { DashKey, Legend, LineKey, Tooltip, useWidth } from "./common";
import { linear, log, logTickLabel, logTicks, nearestIndex, niceTicks, type Scale } from "./scales";

export type Pt = { x: number; y: number };
export type LineSeries = { id: string; name: string; color: string; points: Pt[] };
export type RefLine = { id: string; name: string; points: Pt[] };

type Axis = { type: "linear" | "log"; domain: [number, number]; label: string; format: (v: number) => string };

const M = { top: 12, right: 16, bottom: 44, left: 56 };

/**
 * Multi-series line chart: 2px lines, hairline grid, dashed reference lines,
 * and a crosshair that snaps to the nearest x and lists every series.
 */
export function LineChart({ series, refs = [], x, y, height = 280, title }: {
  series: LineSeries[]; refs?: RefLine[]; x: Axis; y: Axis; height?: number;
  title: (x: number) => string;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hoverX, setHoverX] = useState<number | null>(null);
  const plotW = Math.max(0, width - M.left - M.right);
  const plotH = height - M.top - M.bottom;

  const sx: Scale = (x.type === "log" ? log : linear)(x.domain, [0, plotW]);
  const sy: Scale = (y.type === "log" ? log : linear)(y.domain, [plotH, 0]);
  const xt = x.type === "log" ? logTicks(...x.domain) : niceTicks(...x.domain, 5);
  const yt = y.type === "log" ? logTicks(...y.domain) : niceTicks(...y.domain, 5);

  const sorted = useMemo(
    () => series.map((s) => {
      const pts = [...s.points].sort((a, b) => a.x - b.x);
      return { ...s, pts, xs: pts.map((p) => p.x) };
    }),
    [series],
  );

  const path = (pts: Pt[]) =>
    pts.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("");

  const invertX = (px: number) => {
    const t = Math.min(1, Math.max(0, px / plotW));
    if (x.type === "log") {
      const [a, b] = x.domain.map(Math.log10) as [number, number];
      return Math.pow(10, a + t * (b - a));
    }
    return x.domain[0] + t * (x.domain[1] - x.domain[0]);
  };

  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    setHoverX(invertX(e.clientX - box.left));
  };
  const onKey = (e: KeyboardEvent<SVGRectElement>) => {
    const span = x.domain[1] - x.domain[0];
    const cur = hoverX ?? x.domain[0];
    if (e.key === "ArrowRight") setHoverX(Math.min(x.domain[1], cur + span / 20));
    else if (e.key === "ArrowLeft") setHoverX(Math.max(x.domain[0], cur - span / 20));
    else if (e.key === "Escape") setHoverX(null);
    else return;
    e.preventDefault();
  };

  const hits = hoverX === null ? [] : sorted.map((s) => {
    const p = s.pts[nearestIndex(s.xs, hoverX)] as Pt;
    return { s, p };
  });
  const snapX = hits[0]?.p.x ?? hoverX;

  return (
    <div className="chart" ref={ref}>
      <Legend items={[
        ...series.map((s) => ({ key: <LineKey color={s.color} />, name: s.name })),
        ...refs.map((r) => ({ key: <DashKey />, name: r.name })),
      ]} />
      {width > 0 && (
        <svg width={width} height={height} role="img"
             aria-label={`${y.label} by ${x.label}: ${series.map((s) => s.name).join(", ")}`}>
          <g transform={`translate(${M.left},${M.top})`}>
            {yt.map((t) => (
              <g key={`y${t}`}>
                <line x1={0} x2={plotW} y1={sy(t)} y2={sy(t)} stroke="var(--grid)" strokeWidth={1} />
                <text className="tick" x={-8} y={sy(t)} dy="0.32em" textAnchor="end">
                  {y.type === "log" ? logTickLabel(t) : y.format(t)}
                </text>
              </g>
            ))}
            <line x1={0} x2={plotW} y1={plotH} y2={plotH} stroke="var(--axis)" strokeWidth={1} />
            {xt.map((t) => (
              <text key={`x${t}`} className="tick" x={sx(t)} y={plotH + 16} textAnchor="middle">
                {x.type === "log" ? logTickLabel(t) : x.format(t)}
              </text>
            ))}
            <text x={plotW / 2} y={plotH + 36} textAnchor="middle">{x.label}</text>
            <text transform={`translate(${-44},${plotH / 2}) rotate(-90)`} textAnchor="middle">{y.label}</text>

            {refs.map((r) => (
              <path key={r.id} d={path(r.points)} fill="none" stroke="var(--text-secondary)"
                    strokeWidth={1.5} strokeDasharray="6 4" />
            ))}
            {sorted.map((s) => (
              <path key={s.id} d={path(s.pts)} fill="none" stroke={s.color} strokeWidth={2}
                    strokeLinejoin="round" strokeLinecap="round" />
            ))}

            {snapX !== null && (
              <line x1={sx(snapX)} x2={sx(snapX)} y1={0} y2={plotH} stroke="var(--axis)" strokeWidth={1} />
            )}
            {hits.map(({ s, p }) => (
              <circle key={s.id} cx={sx(p.x)} cy={sy(p.y)} r={4.5} fill={s.color}
                      stroke="var(--surface-1)" strokeWidth={2} />
            ))}
            <rect width={plotW} height={plotH} fill="transparent" tabIndex={0}
                  aria-label="Chart area: use left and right arrows to read values"
                  onPointerMove={onMove} onPointerLeave={() => setHoverX(null)}
                  onKeyDown={onKey} onBlur={() => setHoverX(null)} />
          </g>
        </svg>
      )}
      {hits.length > 0 && snapX !== null && (
        <Tooltip x={M.left + sx(snapX)} y={M.top + 48} width={width} title={title(snapX)}
                 rows={hits.map(({ s, p }) => ({
                   key: <LineKey color={s.color} />, value: y.format(p.y), name: s.name,
                 }))} />
      )}
    </div>
  );
}
