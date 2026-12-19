import { describe, expect, it } from "vitest";
import fixture from "./policy.fixture.json";
import { ACTIONS, blockCost, boundary, costsFromSearch, decide, fixedAction, rowCost, type Costs } from "./policy";

// Fixture written by dashboard/scripts/policy_fixture.py from policy/costs.py
describe("policy.ts matches policy/costs.py", () => {
  for (const [n, c] of fixture.cases.entries()) {
    const costs = c.costs as Costs;
    it(`decisions and boundaries, setting ${n + 1}`, () => {
      fixture.p.forEach((p, i) => {
        const a = fixture.amount[i]!;
        expect(decide(p, a, costs)).toBe(ACTIONS[c.decision[i]!]);
        const [lo, hi] = boundary(a, costs);
        expect(lo).toBeCloseTo(c.lo[i]!, 12);
        expect(hi).toBeCloseTo(c.hi[i]!, 12);
        const fraud = fixture.y[i] === 1;
        expect(rowCost(decide(p, a, costs), fraud, a, costs)).toBeCloseTo(c.row_cost[i]!, 9);
        const f = fixedAction(p, 0.3, 0.01);
        expect(f).toBe(ACTIONS[c.fixed_decision[i]!]);
        expect(rowCost(f, fraud, a, costs)).toBeCloseTo(c.fixed_row_cost[i]!, 9);
      });
    });
  }

  it("decision agrees with the boundaries", () => {
    const costs = fixture.cases[0]!.costs as Costs;
    for (const a of [1, 20, 300, 5000]) {
      const [lo, hi] = boundary(a, costs);
      expect(decide(lo * 0.99, a, costs)).toBe("approve");
      expect(decide(hi * 1.01, a, costs)).toBe("block");
      if (hi > lo) expect(decide(Math.sqrt(lo * hi), a, costs)).toBe("step_up");
    }
  });
});

describe("costs from the URL", () => {
  const d: Costs = { liability: 1, stepup_friction: 1, stepup_catch_rate: 0.85, investigation_cost: 10, churn_prob: 0.05, clv: 200 };
  const lim = { liability: [0, 1], stepup_friction: [0, 20], stepup_catch_rate: [0, 1],
                investigation_cost: [0, 100], churn_prob: [0, 0.5], clv: [0, 2000] } as Record<keyof Costs, [number, number]>;
  it("keeps defaults, reads values, clamps and ignores junk", () => {
    const c = costsFromSearch(new URLSearchParams("stepup_friction=4&clv=99999&churn_prob=abc"), d, lim);
    expect(c).toEqual({ ...d, stepup_friction: 4, clv: 2000 });
    expect(blockCost(d)).toBe(20);
  });
});
