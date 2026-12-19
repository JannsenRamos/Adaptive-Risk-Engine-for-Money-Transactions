// Policy comparison pieces shared by the Results and Policy pages.
import type { Interval, Outcome } from "../api/client";
import type { BarRow } from "../charts/BarChart";
import { RectKey } from "../charts/common";
import { POLICY_NAMES, int, pct, prob } from "../format";

export const POLICY_ORDER = ["cost_policy", "fixed_two_thresholds", "fixed_threshold", "rule_block", "approve_all"];

export function significance(ci: number[], shareCheaper: number) {
  const lo = ci[0] ?? 0;
  if (lo > 0) return "Clear of zero: the saving holds at 95%.";
  return `Includes zero: the fixed rule was cheaper in ${pct(shareCheaper, 0)} of resamples.`;
}

export function policyRows(res: Record<string, Outcome>, intervals: Record<string, Interval> | null | undefined,
                    m$: (v: number) => string): BarRow[] {
  return POLICY_ORDER.filter((k) => res[k]).map((k) => {
    const o = res[k]!;
    const ci = intervals?.[k]?.total_cost_ci95;
    return {
      id: k, label: POLICY_NAMES[k] ?? k, value: o.total_cost, emphasis: k === "cost_policy",
      ci: ci ? [ci[0]!, ci[1]!] as [number, number] : undefined,
      tooltip: [
        { key: <RectKey color="var(--series-1)" />, value: m$(o.total_cost), name: "total" },
        { key: <span />, value: m$(o.provider_fraud_loss), name: "fraud loss" },
        { key: <span />, value: m$(o.friction_cost), name: "step-up friction" },
        { key: <span />, value: m$(o.wrong_block_cost), name: "wrongly blocked" },
        ...(ci ? [{ key: <span />, value: `${m$(ci[0]!)} to ${m$(ci[1]!)}`, name: "95% interval" }] : []),
      ],
    };
  });
}

export function PolicyTable({ res, m$ }: { res: Record<string, Outcome>; m$: (v: number) => string }) {
  return (
    <table className="data">
      <thead>
        <tr>
          <th>Policy</th><th className="num">Total cost</th><th className="num">Fraud loss</th>
          <th className="num">Friction</th><th className="num">Wrong blocks</th><th className="num">Fraud stopped</th>
          <th className="num">Stepped up</th><th className="num">Blocked</th><th className="num">Genuine affected</th>
        </tr>
      </thead>
      <tbody>
        {POLICY_ORDER.filter((k) => res[k]).map((k) => {
          const o = res[k]!;
          return (
            <tr key={k} className={k === "cost_policy" ? "emph" : undefined}>
              <td>{POLICY_NAMES[k] ?? k}{o.t_block != null && <span className="note"> (block ≥ {prob(o.t_block)}{o.t_stepup != null ? `, step-up ≥ ${prob(o.t_stepup)}` : ""})</span>}</td>
              <td className="num">{m$(o.total_cost)}</td><td className="num">{m$(o.provider_fraud_loss)}</td>
              <td className="num">{m$(o.friction_cost)}</td><td className="num">{m$(o.wrong_block_cost)}</td>
              <td className="num">{pct(o.fraud_pesos_stopped_share, 1)}</td><td className="num">{int(o.stepped_up)}</td>
              <td className="num">{int(o.blocked)}</td><td className="num">{int(o.genuine_stepped_up + o.genuine_blocked)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

