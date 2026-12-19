// The cost policy's decision rule, mirrored from policy/costs.py so the
// Policy page can move the boundaries while a slider is dragged. Totals on
// the test period still come from the API. policy.test.ts checks this file
// against values produced by the Python code.

export type Costs = {
  liability: number;          // L: share of a missed fraud the provider absorbs
  stepup_friction: number;    // F: cost of stepping up a genuine customer
  stepup_catch_rate: number;  // c: share of fraud step-up stops
  investigation_cost: number;
  churn_prob: number;
  clv: number;
};

export type Action = "approve" | "step_up" | "block";
export const ACTIONS: Action[] = ["approve", "step_up", "block"];
export const ACTION_NAMES: Record<Action, string> = { approve: "Approve", step_up: "Step-up", block: "Block" };

export const COST_KEYS: (keyof Costs)[] = [
  "liability", "stepup_friction", "stepup_catch_rate", "investigation_cost", "churn_prob", "clv",
];

/** B: cost of blocking a genuine customer. */
export function blockCost(c: Costs): number {
  return c.investigation_cost + c.churn_prob * c.clv;
}

/** Expected cost of approve, step-up and block. */
export function expectedCosts(p: number, a: number, c: Costs): [number, number, number] {
  const L = c.liability, F = c.stepup_friction, k = c.stepup_catch_rate, B = blockCost(c);
  return [p * L * a, (1 - p) * F + p * (1 - k) * L * a, (1 - p) * B];
}

/** Cheapest action; ties go to the milder action, like numpy's argmin. */
export function decide(p: number, a: number, c: Costs): Action {
  const e = expectedCosts(p, a, c);
  let best = 0;
  for (let i = 1; i < 3; i++) if ((e[i] as number) < (e[best] as number)) best = i;
  return ACTIONS[best] as Action;
}

/**
 * P(fraud) where the decision changes at amount a: approve below `lo`,
 * block at or above `hi`, step-up in between. lo === hi when step-up is
 * never the cheapest action.
 */
export function boundary(a: number, c: Costs): [number, number] {
  const L = c.liability, F = c.stepup_friction, k = c.stepup_catch_rate, B = blockCost(c);
  const div = (n: number, d: number) => {
    const v = n / d;
    return Number.isNaN(v) ? 1 : v;   // 0/0, matching np.nan_to_num(nan=1.0)
  };
  const p1 = div(F, F + k * L * a);
  const p2 = div(B - F, B - F + (1 - k) * L * a);
  const p3 = div(B, B + L * a);
  const stepup = B > F && k > 0 && p1 < p2;
  return stepup ? [p1, p2] : [p3, p3];
}

/** Read cost settings from the URL, falling back to the defaults. */
export function costsFromSearch(search: URLSearchParams, defaults: Costs, limits: Record<keyof Costs, [number, number]>): Costs {
  const out = { ...defaults };
  for (const k of COST_KEYS) {
    const raw = search.get(k);
    if (raw === null) continue;
    const v = Number(raw);
    if (Number.isFinite(v)) out[k] = Math.min(limits[k][1], Math.max(limits[k][0], v));
  }
  return out;
}

/** What a decision actually cost once the label is known (row_costs in policy/costs.py). */
export function rowCost(action: Action, fraud: boolean, a: number, c: Costs): number {
  if (action === "approve") return fraud ? c.liability * a : 0;
  if (action === "step_up") return fraud ? (1 - c.stepup_catch_rate) * c.liability * a : c.stepup_friction;
  return fraud ? 0 : blockCost(c);
}

/** Decision of a fixed rule: block at or above t_block, step-up at or above t_stepup. */
export function fixedAction(p: number, t_block: number, t_stepup?: number | null): Action {
  if (p >= t_block) return "block";
  if (t_stepup != null && p >= t_stepup) return "step_up";
  return "approve";
}
