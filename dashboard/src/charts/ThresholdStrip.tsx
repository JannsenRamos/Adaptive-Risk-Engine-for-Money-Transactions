import { prob } from "../format";
import { ACTION_NAMES, type Action } from "../policy";
import { useWidth } from "./common";
import { ACTION_COLORS, Y_MIN } from "./DecisionMap";
import { log, logTickLabel, logTicks } from "./scales";

const M = { left: 8, right: 8 };
const BAND_Y = 26;
const BAND_H = 22;

/**
 * One transaction's P(fraud) against the thresholds at its amount, on the
 * same log scale as the decision map: approve | step-up | block bands and a
 * marker for this transaction.
 */
export function ThresholdStrip({ p, lo, hi, decision }: { p: number; lo: number; hi: number; decision: Action }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const plotW = Math.max(0, width - M.left - M.right);
  const sx = log([Y_MIN, 1], [0, plotW]);
  const x = (v: number) => sx(Math.max(v, Y_MIN));
  const bands: { action: Action; x0: number; x1: number }[] = [
    { action: "approve", x0: 0, x1: x(lo) },
    ...(hi > lo ? [{ action: "step_up" as Action, x0: x(lo), x1: x(hi) }] : []),
    { action: "block", x0: x(hi), x1: plotW },
  ];
  const px = x(p);
  const anchor = px < 60 ? "start" : px > plotW - 60 ? "end" : "middle";

  return (
    <div className="chart" ref={ref}>
      {width > 0 && (
        <svg width={width} height={86} role="img"
             aria-label={`P(fraud) ${prob(p)}: ${ACTION_NAMES[decision]}. Approve below ${prob(lo)}, block at or above ${prob(hi)}.`}>
          <g transform={`translate(${M.left},0)`}>
            <text x={px} y={12} textAnchor={anchor} className="label-strong">
              This transaction: {prob(p)} → {ACTION_NAMES[decision]}
            </text>
            {bands.map((b, i) => (
              // 2px surface gap between neighbouring bands
              <rect key={b.action} x={b.x0 + (i ? 1 : 0)} y={BAND_Y} height={BAND_H} rx={3}
                    width={Math.max(0, b.x1 - b.x0 - (i ? 1 : 0) - (i < bands.length - 1 ? 1 : 0))}
                    fill={ACTION_COLORS[b.action]} className="band" />
            ))}
            {bands.map((b) => b.x1 - b.x0 > 64 && (
              <text key={`l${b.action}`} x={(b.x0 + b.x1) / 2} y={BAND_Y + BAND_H / 2} dy="0.32em"
                    textAnchor="middle" className="band-label">{ACTION_NAMES[b.action]}</text>
            ))}
            <line x1={px} x2={px} y1={18} y2={BAND_Y + BAND_H + 4} className="marker" />
            <circle cx={px} cy={BAND_Y + BAND_H / 2} r={5} className="dot-fraud" />
            {logTicks(Y_MIN, 1).map((t) => (
              <text key={t} className="tick" x={sx(t)} y={BAND_Y + BAND_H + 16}
                    textAnchor={t === Y_MIN ? "start" : t === 1 ? "end" : "middle"}>{logTickLabel(t)}</text>
            ))}
            <text x={plotW / 2} y={BAND_Y + BAND_H + 32} textAnchor="middle">P(fraud), log scale</text>
          </g>
        </svg>
      )}
    </div>
  );
}
