"""
policy/costs.py
───────────────
Pick the cheapest action for each transaction: approve, step-up or block.

Extended from Cost-Sensitive-Fraud-Detection/src/cost_model.py, which had
two actions and one global threshold. Here every transaction gets its own
thresholds, because the cost of a miss scales with its amount.

Expected cost of each action, for P(fraud) = p and amount = a:

    approve  = p · L · a
    step-up  = (1 − p) · F  +  p · (1 − c) · L · a
    block    = (1 − p) · B

    L  liability share: how much of a missed fraud the provider absorbs
       (0.5 if AFASA-compliant and the loss is shared, 1.0 if not)
    F  friction cost of asking a genuine customer to verify (OTP, delay,
       some abandon the payment)
    c  share of fraud that step-up stops
    B  cost of blocking a genuine customer = investigation + churn × CLV

All money values are assumptions the user sets; the UI exposes each one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

APPROVE, STEP_UP, BLOCK = 0, 1, 2
ACTIONS = ("approve", "step_up", "block")


@dataclass(frozen=True)
class CostParams:
    liability: float = 1.0           # L
    stepup_friction: float = 15.0    # F, ₱ per genuine customer stepped up
    stepup_catch_rate: float = 0.85  # c
    investigation_cost: float = 50.0 # ₱ per wrongly blocked customer
    churn_prob: float = 0.05         # chance a wrongly blocked customer leaves
    clv: float = 3_000.0             # ₱ value of a customer (see estimate_clv)

    @property
    def block_cost(self) -> float:   # B
        return self.investigation_cost + self.churn_prob * self.clv

    def to_dict(self) -> dict:
        d = asdict(self)
        d["block_cost"] = self.block_cost
        return d

    def with_(self, **kw) -> "CostParams":
        return replace(self, **kw)


def estimate_clv(sender_volume: np.ndarray, fee_rate: float = 0.015,
                 lifetime_years: float = 3.0) -> float:
    """CLV = median sender volume × fee rate × lifetime (same as cost_model.py)."""
    return float(np.median(sender_volume) * fee_rate * lifetime_years)


# ── Expected costs and decisions ─────────────────────────────────────────────

def expected_costs(p, amount, params: CostParams) -> np.ndarray:
    """Array of shape (n, 3): expected ₱ cost of approve, step-up, block."""
    p = np.asarray(p, dtype=np.float64)
    a = np.asarray(amount, dtype=np.float64)
    L, F, c, B = params.liability, params.stepup_friction, params.stepup_catch_rate, params.block_cost
    approve = p * L * a
    step_up = (1 - p) * F + p * (1 - c) * L * a
    block = (1 - p) * B
    return np.stack([approve, step_up, block], axis=-1)


def decide(p, amount, params: CostParams) -> np.ndarray:
    """Cheapest action per transaction (0 approve, 1 step-up, 2 block)."""
    return np.argmin(expected_costs(p, amount, params), axis=-1).astype(np.int8)


def boundaries(amount, params: CostParams) -> tuple[np.ndarray, np.ndarray]:
    """
    P(fraud) at which the decision changes, for each amount.

    Returns (p_low, p_high): approve below p_low, block at or above p_high,
    step-up in between. When step-up is never the cheapest action, the two
    are equal (the approve/block boundary).
    """
    a = np.asarray(amount, dtype=np.float64)
    L, F, c, B = params.liability, params.stepup_friction, params.stepup_catch_rate, params.block_cost
    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = F / (F + c * L * a)                      # approve | step-up
        p2 = (B - F) / (B - F + (1 - c) * L * a)      # step-up | block
        p3 = B / (B + L * a)                          # approve | block
    has_stepup = (B > F) & (c > 0) & (p1 < p2)
    p_low = np.where(has_stepup, p1, p3)
    p_high = np.where(has_stepup, p2, p3)
    return np.nan_to_num(p_low, nan=1.0), np.nan_to_num(p_high, nan=1.0)


# ── Outcomes against true labels ─────────────────────────────────────────────

def outcomes(y, actions, amount, params: CostParams) -> dict:
    """
    What a set of decisions actually cost, given which rows were fraud.

    Step-up on a fraud row counts as `c` of it stopped (an expected value:
    PaySim can't tell us which attempts would pass verification).
    """
    y = np.asarray(y).astype(bool)
    act = np.asarray(actions)
    a = np.asarray(amount, dtype=np.float64)
    L, F, c, B = params.liability, params.stepup_friction, params.stepup_catch_rate, params.block_cost

    appr, step, blk = act == APPROVE, act == STEP_UP, act == BLOCK
    fraud_total = a[y].sum()
    stopped = a[y & blk].sum() + c * a[y & step].sum()
    provider_loss = L * (a[y & appr].sum() + (1 - c) * a[y & step].sum())
    friction = F * (step & ~y).sum()
    block_cost = B * (blk & ~y).sum()

    return {
        "n": int(len(y)),
        "n_fraud": int(y.sum()),
        "approved": int(appr.sum()),
        "stepped_up": int(step.sum()),
        "blocked": int(blk.sum()),
        "genuine_stepped_up": int((step & ~y).sum()),
        "genuine_blocked": int((blk & ~y).sum()),
        "fraud_caught_by_block": int((blk & y).sum()),
        "fraud_sent_to_stepup": int((step & y).sum()),
        "fraud_approved": int((appr & y).sum()),
        "fraud_pesos_total": float(fraud_total),
        "fraud_pesos_stopped": float(stopped),
        "fraud_pesos_stopped_share": float(stopped / fraud_total) if fraud_total else 0.0,
        "provider_fraud_loss": float(provider_loss),
        "friction_cost": float(friction),
        "wrong_block_cost": float(block_cost),
        "total_cost": float(provider_loss + friction + block_cost),
    }


# ── Fixed-threshold comparison policies ──────────────────────────────────────

def threshold_grid(n: int = 60) -> np.ndarray:
    """Log-spaced thresholds. The old sweep stopped at 0.01, above the real optimum."""
    return np.unique(np.concatenate([np.geomspace(1e-6, 1.0, n), [0.5]]))


def fixed_actions(p, t_block: float, t_stepup: float | None = None) -> np.ndarray:
    p = np.asarray(p)
    act = np.where(p >= t_block, BLOCK, APPROVE).astype(np.int8)
    if t_stepup is not None:
        act[(p >= t_stepup) & (p < t_block)] = STEP_UP
    return act


def tune_fixed(y, p, amount, params: CostParams, with_stepup: bool = False) -> dict:
    """
    Best single (or pair of) global thresholds by realised cost on the data
    given. Call it on the calibration period, then apply to the test period.

    Rows are bucketed by the grid, so every threshold pair is scored from
    prefix sums: O(rows + grid²) instead of O(rows × grid²).
    """
    grid = threshold_grid()
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    per_action = [row_costs(y, np.full(n, act, np.int8), amount, params)
                  for act in (APPROVE, STEP_UP, BLOCK)]
    # bucket k holds rows with grid[k-1] <= p < grid[k]; "p >= grid[j]" ⇔ bucket > j
    bucket = np.searchsorted(grid, p, side="right")
    G = len(grid) + 1
    sums = [np.bincount(bucket, weights=c, minlength=G) for c in per_action]
    cum = [np.concatenate(([0.0], np.cumsum(sv))) for sv in sums]  # cum[k] = buckets < k

    def below(c, j):   # rows with p < grid[j]
        return c[j + 1]

    best = None
    if not with_stepup:
        for j, tb in enumerate(grid):
            cost = below(cum[0], j) + (cum[2][-1] - below(cum[2], j))
            if best is None or cost < best["total_cost"] - 1e-9:
                best = {"t_block": float(tb), "t_stepup": None, "total_cost": float(cost)}
        return best
    for j, tb in enumerate(grid):
        blk = cum[2][-1] - below(cum[2], j)
        for i in range(j):
            ts = grid[i]
            cost = below(cum[0], i) + (below(cum[1], j) - below(cum[1], i)) + blk
            if best is None or cost < best["total_cost"] - 1e-9:
                best = {"t_block": float(tb), "t_stepup": float(ts), "total_cost": float(cost)}
    return best


def compare_policies(y, p, amount, params: CostParams,
                     fixed: dict, fixed_stepup: dict, rule_flags=None) -> dict:
    """Outcomes of every policy on the same rows."""
    res = {
        "cost_policy": outcomes(y, decide(p, amount, params), amount, params),
        "fixed_threshold": {**outcomes(y, fixed_actions(p, fixed["t_block"]), amount, params),
                            "t_block": fixed["t_block"]},
        "fixed_two_thresholds": {**outcomes(y, fixed_actions(p, fixed_stepup["t_block"],
                                                             fixed_stepup["t_stepup"]), amount, params),
                                 "t_block": fixed_stepup["t_block"],
                                 "t_stepup": fixed_stepup["t_stepup"]},
        "approve_all": outcomes(y, np.zeros(len(p), np.int8), amount, params),
    }
    if rule_flags is not None:
        res["rule_block"] = outcomes(y, np.where(rule_flags == 1, BLOCK, APPROVE), amount, params)
    return res


# ── Uncertainty ──────────────────────────────────────────────────────────────

def row_costs(y, actions, amount, params: CostParams) -> np.ndarray:
    """Realised cost of each row's decision (sums to outcomes()['total_cost'])."""
    y = np.asarray(y).astype(bool)
    act = np.asarray(actions)
    a = np.asarray(amount, dtype=np.float64)
    L, F, c, B = params.liability, params.stepup_friction, params.stepup_catch_rate, params.block_cost
    cost = np.zeros(len(y))
    cost[(act == APPROVE) & y] = L * a[(act == APPROVE) & y]
    cost[(act == STEP_UP) & y] = (1 - c) * L * a[(act == STEP_UP) & y]
    cost[(act == STEP_UP) & ~y] = F
    cost[(act == BLOCK) & ~y] = B
    return cost


def bootstrap_costs(cost_by_policy: dict[str, np.ndarray], reference: str,
                    n_boot: int = 2000, seed: int = 0) -> dict:
    """
    95% intervals for each policy's total cost, and for its saving against
    `reference`, resampling rows with replacement (paired: same rows for
    every policy in each resample).
    """
    rng = np.random.default_rng(seed)
    names = list(cost_by_policy)
    M = np.stack([cost_by_policy[k] for k in names])      # (policies, rows)
    n = M.shape[1]
    # Rows that cost nothing under every policy add nothing to any total, so
    # draw how many of the n resampled rows land on the costly ones
    # (binomial), then which ones (uniform). Same distribution, far fewer rows.
    costly = np.flatnonzero((M != 0).any(axis=0))
    Mk, k = M[:, costly], len(costly)
    totals = np.zeros((n_boot, len(names)))
    if k:
        hits = rng.binomial(n, k / n, size=n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, k, hits[b])
            totals[b] = Mk[:, idx].sum(axis=1)
    ref = totals[:, names.index(reference)]
    out = {}
    for i, k in enumerate(names):
        saving = totals[:, i] - ref                        # >0: k costs more than reference
        out[k] = {
            "total_cost_ci95": np.percentile(totals[:, i], [2.5, 97.5]).tolist(),
            f"extra_cost_vs_{reference}_ci95": np.percentile(saving, [2.5, 97.5]).tolist(),
            f"share_of_resamples_cheaper_than_{reference}": float((saving < 0).mean()),
        }
    return out
