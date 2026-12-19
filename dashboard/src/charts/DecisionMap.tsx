import { useMemo, useState, type KeyboardEvent, type PointerEvent } from "react";
import { ACTION_NAMES, boundary, decide, type Action, type Costs } from "../policy";
import { prob } from "../format";
import { DashKey, DotKey, Legend, RectKey, Tooltip, useWidth, type TooltipRow } from "./common";
import { log, logTickLabel, logTicks } from "./scales";

export type MapPoint = { amount: number; p: number; fraud: boolean };
export type FixedRule = { t_block: number; t_stepup?: number | null };

export const ACTION_COLORS: Record<Action, string> = {
  approve: "var(--act-approve)",
  step_up: "var(--act-stepup)",
  block: "var(--act-block)",
};

export const X_MIN = 0.1;    // smallest amount on the axis; €0 rows sit here
export const Y_MIN = 1e-6;   // smallest P(fraud) on the axis
const M = { top: 12, right: 16, bottom: 46, left: 62 };
const N = 160;               // boundary samples along the amount axis
const HIT = 12;              // px: pointer distance that picks a point

function fixedDecision(p: number, f: FixedRule): Action {
  if (p >= f.t_block) return "block";
  if (f.t_stepup != null && p >= f.t_stepup) return "step_up";
  return "approve";
}

/**
 * Amount (log x) against P(fraud) (log y), shaded by the action the cost
 * policy picks. Boundaries come from the closed-form rule in policy.ts, so
 * they move as the costs change; the dots (real test transactions) stay put.
 */
export function DecisionMap({ costs, points, xMax, fixed, money, moneyTick, genuineNote, height = 440 }: {
  costs: Costs; points: MapPoint[]; xMax: number; fixed: FixedRule | null;
  money: (v: number) => string; moneyTick: (v: number) => string; genuineNote: string; height?: number;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<{ x: number; y: number; idx: number | null } | null>(null);
  const plotW = Math.max(0, width - M.left - M.right);
  const plotH = height - M.top - M.bottom;
  const sx = useMemo(() => log([X_MIN, xMax], [0, plotW]), [xMax, plotW]);
  const sy = useMemo(() => log([Y_MIN, 1], [plotH, 0]), [plotH]);
  const invX = (px: number) => Math.pow(10, Math.log10(X_MIN) + (px / plotW) * (Math.log10(xMax) - Math.log10(X_MIN)));

  // Boundary curves in pixels
  const grid = useMemo(() => Array.from({ length: N }, (_, i) =>
    Math.pow(10, Math.log10(X_MIN) + (i / (N - 1)) * (Math.log10(xMax) - Math.log10(X_MIN)))), [xMax]);
  const curve = grid.map((a) => {
    const [lo, hi] = boundary(a, costs);
    return { x: sx(a), lo: sy(Math.max(lo, Y_MIN)), hi: sy(Math.max(hi, Y_MIN)) };
  });
  const line = (k: "lo" | "hi") => curve.map((c, i) => `${i ? "L" : "M"}${c.x},${c[k]}`).join("");
  const back = (k: "lo" | "hi") => [...curve].reverse().map((c) => `L${c.x},${c[k]}`).join("");
  const approvePath = `${line("lo")}L${plotW},${plotH}L0,${plotH}Z`;
  const blockPath = `${line("hi")}L${plotW},0L0,0Z`;
  const stepupPath = `${line("hi")}${back("lo")}Z`;
  const hasStepup = curve.some((c) => c.lo - c.hi > 0.5);

  // Region labels go where each region is tallest, away from the edges
  const inner = curve.slice(Math.floor(N * 0.08), Math.ceil(N * 0.92));
  const best = (f: (c: (typeof curve)[number]) => number) =>
    inner.reduce((b, c) => (f(c) > f(b) ? c : b), inner[0]!);
  const labels: { action: Action; x: number; y: number }[] = [];
  if (inner.length) {
    const ap = best((c) => plotH - c.lo);
    if (plotH - ap.lo > 18) labels.push({ action: "approve", x: ap.x, y: (plotH + ap.lo) / 2 });
    const bl = best((c) => c.hi);
    if (bl.hi > 18) labels.push({ action: "block", x: bl.x, y: bl.hi / 2 });
    const su = best((c) => c.lo - c.hi);
    if (su.lo - su.hi > 18) labels.push({ action: "step_up", x: su.x, y: (su.lo + su.hi) / 2 });
  }

  // Dots don't depend on the costs, so they are drawn once per size
  const px = useMemo(() => points.map((p) => ({ x: sx(Math.max(p.amount, X_MIN)), y: sy(Math.max(p.p, Y_MIN)) })),
    [points, sx, sy]);
  const dots = useMemo(() => (
    <g>
      {points.map((p, i) => p.fraud ? null : (
        <circle key={i} cx={px[i]!.x} cy={px[i]!.y} r={2.5} className="dot-genuine" />
      ))}
      {points.map((p, i) => p.fraud ? (
        <circle key={i} cx={px[i]!.x} cy={px[i]!.y} r={4} className="dot-fraud" />
      ) : null)}
    </g>
  ), [points, px]);

  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - box.left;
    const y = e.clientY - box.top;
    let idx: number | null = null;
    let bestD = HIT * HIT;
    px.forEach((q, i) => {
      const d = (q.x - x) ** 2 + (q.y - y) ** 2;
      // Prefer frauds: they are drawn on top
      if (d < bestD || (d <= bestD && points[i]!.fraud)) { bestD = d; idx = i; }
    });
    setHover({ x, y, idx });
  };
  const onKey = (e: KeyboardEvent<SVGRectElement>) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const step = plotW / 40;
    const x0 = hover?.x ?? plotW / 2;
    const x = Math.min(plotW, Math.max(0, x0 + (e.key === "ArrowRight" ? step : -step)));
    setHover({ x, y: plotH / 2, idx: null });
  };

  let tip: { title: string; rows: TooltipRow[]; x: number; y: number } | null = null;
  if (hover && hover.idx !== null) {
    const p = points[hover.idx]!;
    const q = px[hover.idx]!;
    const act = decide(p.p, p.amount, costs);
    tip = {
      x: q.x, y: q.y, title: `${p.fraud ? "Fraud" : "Genuine"} · ${money(p.amount)}`,
      rows: [
        { key: <span />, value: prob(p.p), name: "P(fraud)" },
        { key: <RectKey color={ACTION_COLORS[act]} />, value: ACTION_NAMES[act], name: "cost policy" },
        ...(fixed ? [{ key: <RectKey color={ACTION_COLORS[fixedDecision(p.p, fixed)]} />,
                       value: ACTION_NAMES[fixedDecision(p.p, fixed)], name: "best fixed rule" }] : []),
      ],
    };
  } else if (hover) {
    const a = invX(hover.x);
    const [lo, hi] = boundary(a, costs);
    tip = {
      x: hover.x, y: hover.y, title: `Amount ${money(a)}`,
      rows: hi > lo ? [
        { key: <RectKey color={ACTION_COLORS.approve} />, value: `below ${prob(lo)}`, name: "approve" },
        { key: <RectKey color={ACTION_COLORS.step_up} />, value: `${prob(lo)} to ${prob(hi)}`, name: "step-up" },
        { key: <RectKey color={ACTION_COLORS.block} />, value: `${prob(hi)} and above`, name: "block" },
      ] : [
        { key: <RectKey color={ACTION_COLORS.approve} />, value: `below ${prob(lo)}`, name: "approve" },
        { key: <RectKey color={ACTION_COLORS.block} />, value: `${prob(hi)} and above`, name: "block" },
      ],
    };
  }

  // Dashed lines for the best fixed rule; one label when the two lines sit close together
  const fy = (p: number) => sy(Math.max(p, Y_MIN));
  const fixedLines = fixed ? [fixed.t_block, ...(fixed.t_stepup != null ? [fixed.t_stepup] : [])] : [];
  const fixedLabels: { y: number; text: string }[] = [];
  if (fixed) {
    const tb = fixed.t_block, ts = fixed.t_stepup;
    if (ts == null) fixedLabels.push({ y: fy(tb) + 14, text: `Fixed rule: block above ${prob(tb)}` });
    else if (Math.abs(fy(ts) - fy(tb)) < 16)
      fixedLabels.push({ y: Math.max(fy(ts), fy(tb)) + 14,
                         text: `Fixed rule: step-up above ${prob(ts)}, block above ${prob(tb)}` });
    else {
      fixedLabels.push({ y: fy(tb) + 14, text: `Fixed rule: block above ${prob(tb)}` });
      fixedLabels.push({ y: fy(ts) + 14, text: `Fixed rule: step-up above ${prob(ts)}` });
    }
  }
  const xTicks = logTicks(X_MIN, xMax).filter((t) => t >= X_MIN && t <= xMax);

  return (
    <div className="chart" ref={ref}>
      <Legend items={[
        { key: <RectKey color={ACTION_COLORS.approve} />, name: "Approve" },
        ...(hasStepup ? [{ key: <RectKey color={ACTION_COLORS.step_up} />, name: "Step-up" }] : []),
        { key: <RectKey color={ACTION_COLORS.block} />, name: "Block" },
        { key: <DotKey color="var(--text-primary)" />, name: "Fraud (all test frauds)" },
        { key: <DotKey color="var(--text-secondary)" />, name: genuineNote },
        ...(fixed ? [{ key: <DashKey />, name: "Best fixed rule" }] : []),
      ]} />
      {width > 0 && (
        <svg width={width} height={height} role="img"
             aria-label="Decision map: amount against probability of fraud, shaded by the cheapest action">
          <g transform={`translate(${M.left},${M.top})`}>
            <path d={approvePath} fill={ACTION_COLORS.approve} className="region" />
            {hasStepup && <path d={stepupPath} fill={ACTION_COLORS.step_up} className="region" />}
            <path d={blockPath} fill={ACTION_COLORS.block} className="region" />

            {logTicks(Y_MIN, 1).map((t) => (
              <g key={t}>
                <line x1={0} x2={plotW} y1={sy(t)} y2={sy(t)} className="grid-soft" />
                <text className="tick" x={-8} y={sy(t)} dy="0.32em" textAnchor="end">{logTickLabel(t)}</text>
              </g>
            ))}
            {xTicks.map((t) => (
              <g key={t}>
                <line x1={sx(t)} x2={sx(t)} y1={0} y2={plotH} className="grid-soft" />
                <text className="tick" x={sx(t)} y={plotH + 16} textAnchor="middle">{moneyTick(t)}</text>
              </g>
            ))}
            <line x1={0} x2={plotW} y1={plotH} y2={plotH} stroke="var(--axis)" />
            <text x={plotW / 2} y={plotH + 38} textAnchor="middle">Amount (log scale)</text>
            <text transform={`translate(${-48},${plotH / 2}) rotate(-90)`} textAnchor="middle">P(fraud), log scale</text>

            <path d={line("lo")} className="boundary" />
            {hasStepup && <path d={line("hi")} className="boundary" />}

            {dots}

            {fixedLines.map((p) => (
              <line key={p} x1={0} x2={plotW} y1={fy(p)} y2={fy(p)} className="fixed-line" />
            ))}
            {fixedLabels.map((l) => (
              <text key={l.text} x={plotW - 6} y={l.y} textAnchor="end" className="halo">{l.text}</text>
            ))}

            {labels.map((l) => (
              <text key={l.action} x={Math.min(plotW - 40, Math.max(40, l.x))} y={l.y} dy="0.32em"
                    textAnchor="middle" className="region-label halo">{ACTION_NAMES[l.action]}</text>
            ))}

            {hover && hover.idx === null && (
              <line x1={hover.x} x2={hover.x} y1={0} y2={plotH} className="crosshair" />
            )}
            {hover && hover.idx !== null && (
              <circle cx={px[hover.idx]!.x} cy={px[hover.idx]!.y} r={7} className="dot-ring" />
            )}

            <rect width={plotW} height={plotH} fill="transparent" tabIndex={0}
                  aria-label="Decision map. Use the left and right arrow keys to read the thresholds at an amount. The table view lists them."
                  onPointerMove={onMove} onPointerLeave={() => setHover(null)}
                  onKeyDown={onKey} onBlur={() => setHover(null)} />
          </g>
        </svg>
      )}
      {tip && (
        <Tooltip x={M.left + tip.x} y={M.top + tip.y + 16} width={width} title={tip.title} rows={tip.rows} />
      )}
    </div>
  );
}
