"""
Write src/policy.fixture.json: decisions and boundaries from policy/costs.py,
which src/policy.test.ts checks the TypeScript copy against.

    python dashboard/scripts/policy_fixture.py      (from the repo root)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from policy.costs import CostParams, boundaries, decide, fixed_actions, row_costs  # noqa: E402

rng = np.random.default_rng(7)
p = np.concatenate([10 ** rng.uniform(-6, 0, 300), [0.0, 1.0]])
a = np.concatenate([10 ** rng.uniform(-1, 4.5, 300), [0.0, 25_000.0]])
y = (rng.uniform(size=len(p)) < 0.3).astype(int)
settings = [
    CostParams(1.0, 1.0, 0.85, 10.0, 0.05, 200.0),     # creditcard defaults
    CostParams(0.5, 5.0, 0.6, 50.0, 0.2, 1000.0),
    CostParams(1.0, 30.0, 0.85, 10.0, 0.05, 200.0),    # friction above block cost: no step-up
    CostParams(1.0, 1.0, 0.0, 10.0, 0.05, 200.0),      # step-up never stops fraud
    CostParams(0.0, 0.0, 0.85, 0.0, 0.0, 0.0),         # everything free: 0/0 cases
]
cases = []
for s in settings:
    lo, hi = boundaries(a, s)
    act = decide(p, a, s)
    fixed = fixed_actions(p, 0.3, 0.01)
    cases.append({
        "row_cost": row_costs(y, act, a, s).tolist(),
        "fixed_decision": fixed.tolist(),
        "fixed_row_cost": row_costs(y, fixed, a, s).tolist(),
        "costs": {k: v for k, v in s.to_dict().items() if k != "block_cost"},
        "decision": decide(p, a, s).tolist(),
        "lo": lo.tolist(), "hi": hi.tolist(),
    })
out = ROOT / "dashboard" / "src" / "policy.fixture.json"
out.write_text(json.dumps({"p": p.tolist(), "amount": a.tolist(), "y": y.tolist(), "cases": cases}), encoding="utf-8")
print(f"wrote {out} ({len(settings)} settings x {len(p)} rows)")
