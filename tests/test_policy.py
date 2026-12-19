"""Three-action cost policy."""

from __future__ import annotations

import numpy as np
import pytest

from policy.costs import (APPROVE, BLOCK, STEP_UP, CostParams, boundaries, decide,
                          expected_costs, fixed_actions, outcomes, tune_fixed)

P = CostParams(liability=1.0, stepup_friction=10.0, stepup_catch_rate=0.8,
               investigation_cost=50.0, churn_prob=0.05, clv=1000.0)  # B = 100


def test_expected_costs_formula():
    c = expected_costs([0.1], [1000.0], P)[0]
    assert c[APPROVE] == pytest.approx(0.1 * 1000)
    assert c[STEP_UP] == pytest.approx(0.9 * 10 + 0.1 * 0.2 * 1000)
    assert c[BLOCK] == pytest.approx(0.9 * 100)


def test_decisions_follow_risk():
    a = np.full(3, 10_000.0)
    assert decide([1e-6, 0.01, 0.9], a, P).tolist() == [APPROVE, STEP_UP, BLOCK]


def test_bigger_amount_gets_stricter():
    # Same risk, larger amount → at least as strict an action
    p = np.full(4, 0.002)
    acts = decide(p, [100, 5_000, 50_000, 5_000_000], P)
    assert (np.diff(acts) >= 0).all()
    assert acts[0] == APPROVE and acts[-1] == BLOCK


@pytest.mark.parametrize("params", [
    P,
    P.with_(stepup_catch_rate=0.0),      # step-up useless
    P.with_(stepup_friction=500.0),      # step-up dearer than blocking
    P.with_(liability=0.5),
])
def test_boundaries_match_argmin(params):
    rng = np.random.default_rng(0)
    amount = 10 ** rng.uniform(0, 7, 20_000)
    p = 10 ** rng.uniform(-7, 0, 20_000)
    lo, hi = boundaries(amount, params)
    assert (lo <= hi + 1e-12).all()
    from_bounds = np.where(p < lo, APPROVE, np.where(p >= hi, BLOCK, STEP_UP))
    costs = expected_costs(p, amount, params)
    chosen = costs[np.arange(len(p)), from_bounds]
    assert np.allclose(chosen, costs.min(axis=1), rtol=1e-9, atol=1e-9)


def test_no_stepup_when_useless():
    lo, hi = boundaries([1_000.0], P.with_(stepup_catch_rate=0.0))
    assert lo[0] == hi[0] == pytest.approx(100 / (100 + 1000))


def test_outcomes_accounting():
    y = np.array([1, 1, 1, 0, 0, 0])
    amt = np.array([100.0, 200.0, 400.0, 50.0, 50.0, 50.0])
    act = np.array([APPROVE, STEP_UP, BLOCK, APPROVE, STEP_UP, BLOCK])
    o = outcomes(y, act, amt, P)
    assert o["fraud_pesos_total"] == 700
    assert o["fraud_pesos_stopped"] == pytest.approx(400 + 0.8 * 200)
    assert o["provider_fraud_loss"] == pytest.approx(100 + 0.2 * 200)
    assert o["friction_cost"] == 10 and o["wrong_block_cost"] == 100
    assert o["total_cost"] == pytest.approx(140 + 10 + 100)
    assert o["genuine_stepped_up"] == 1 and o["genuine_blocked"] == 1


def test_fixed_threshold_can_go_below_one_percent():
    """The old sweep's floor was 0.01; the optimum here is far below it."""
    rng = np.random.default_rng(1)
    n = 50_000
    y = (rng.random(n) < 0.002).astype(int)
    p = np.where(y == 1, rng.uniform(0.001, 0.01, n), rng.uniform(0, 0.002, n))
    amt = np.full(n, 1_000_000.0)
    best = tune_fixed(y, p, amt, P)
    assert best["t_block"] < 0.01
    assert fixed_actions([0.5], 0.4, 0.1).tolist() == [BLOCK]


def _brute_force(y, p, amt, params, with_stepup):
    from policy.costs import threshold_grid
    grid = threshold_grid()
    pairs = [(tb, None) for tb in grid] if not with_stepup else \
            [(tb, ts) for tb in grid for ts in grid if ts < tb]
    costs = [(outcomes(y, fixed_actions(p, tb, ts), amt, params)["total_cost"], tb, ts)
             for tb, ts in pairs]
    return min(costs, key=lambda c: c[0])


@pytest.mark.parametrize("with_stepup", [False, True])
def test_fast_tuning_matches_brute_force(with_stepup):
    rng = np.random.default_rng(3)
    n = 4_000
    y = (rng.random(n) < 0.02).astype(int)
    p = np.clip(np.where(y == 1, rng.beta(2, 3, n), rng.beta(1, 60, n)), 0, 1)
    amt = 10 ** rng.uniform(0, 4, n)
    fast = tune_fixed(y, p, amt, P, with_stepup=with_stepup)
    cost, tb, ts = _brute_force(y, p, amt, P, with_stepup)
    assert fast["total_cost"] == pytest.approx(cost)
    realised = outcomes(y, fixed_actions(p, fast["t_block"], fast["t_stepup"]), amt, P)
    assert realised["total_cost"] == pytest.approx(fast["total_cost"])


def test_bootstrap_shortcut_matches_plain_resampling():
    from policy.costs import bootstrap_costs
    rng = np.random.default_rng(5)
    n = 3_000
    a = np.where(rng.random(n) < 0.05, rng.uniform(1, 100, n), 0.0)
    b = np.where(rng.random(n) < 0.05, rng.uniform(1, 100, n), 0.0)
    fast = bootstrap_costs({"a": a, "b": b}, "a", n_boot=4000, seed=1)
    plain = []
    for _ in range(4000):
        idx = rng.integers(0, n, n)
        plain.append(b[idx].sum())
    lo, hi = np.percentile(plain, [2.5, 97.5])
    f_lo, f_hi = fast["b"]["total_cost_ci95"]
    assert f_lo == pytest.approx(lo, rel=0.05) and f_hi == pytest.approx(hi, rel=0.05)
