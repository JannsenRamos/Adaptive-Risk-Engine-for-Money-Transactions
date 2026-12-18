"""Policy page: re-run the cost policy and its fixed-threshold rivals for any costs."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, Depends, Query

from api.deps import check_model, get_state, params_out, resolve_params
from api.schemas import (BoundaryCurve, Interval, Outcome, PolicyEvaluateIn,
                         PolicyEvaluateOut, PolicyPoints)
from api.state import State
from policy.costs import (bootstrap_costs, boundaries, compare_policies, decide,
                          fixed_actions, row_costs, tune_fixed)

router = APIRouter(prefix="/policy", tags=["policy"])


@router.post("/evaluate", response_model=PolicyEvaluateOut,
             summary="Outcomes of every policy on the test period for these costs")
def evaluate(body: PolicyEvaluateIn, state: State = Depends(get_state)):
    check_model(state, body.model)
    params = resolve_params(state, body.params)
    s = state.scores[body.model]
    y, a, p = state.y, state.amount, s.test

    # Fixed rules are tuned on the calibration period, as in the build
    fixed = tune_fixed(state.cal_y, s.cal, state.cal_amount, params)
    fixed2 = tune_fixed(state.cal_y, s.cal, state.cal_amount, params, with_stepup=True)
    results = compare_policies(y, p, a, params, fixed, fixed2)

    intervals = None
    if body.bootstrap:
        per_row = {
            "cost_policy": row_costs(y, decide(p, a, params), a, params),
            "fixed_threshold": row_costs(y, fixed_actions(p, fixed["t_block"]), a, params),
            "fixed_two_thresholds": row_costs(
                y, fixed_actions(p, fixed2["t_block"], fixed2["t_stepup"]), a, params),
        }
        raw = bootstrap_costs(per_row, reference="cost_policy", n_boot=1000)
        intervals = {k: Interval(
            total_cost_ci95=v["total_cost_ci95"],
            extra_cost_vs_cost_policy_ci95=v["extra_cost_vs_cost_policy_ci95"],
            share_cheaper_than_cost_policy=v["share_of_resamples_cheaper_than_cost_policy"],
        ) for k, v in raw.items()}

    grid = np.geomspace(max(float(a[a > 0].min()), 0.01), float(a.max()), 80)
    lo, hi = boundaries(grid, params)
    return PolicyEvaluateOut(
        model=body.model, params=params_out(params), tuned_on="cal", evaluated_on="test",
        results={k: Outcome(**v) for k, v in results.items()},
        intervals=intervals,
        boundaries=BoundaryCurve(amount=grid.round(4).tolist(),
                                 p_low=lo.tolist(), p_high=hi.tolist()),
    )


@router.get("/points", response_model=PolicyPoints,
            summary="Every test fraud plus a sample of genuine rows, for the chart")
def points(model: str = "lgbm", genuine: int = Query(3000, ge=100, le=50_000),
           state: State = Depends(get_state)):
    check_model(state, model)
    rng = np.random.default_rng(0)
    fraud_idx = np.flatnonzero(state.y == 1)
    legit_idx = np.flatnonzero(state.y == 0)
    take = rng.choice(legit_idx, size=min(genuine, len(legit_idx)), replace=False)
    idx = np.sort(np.concatenate([fraud_idx, take]))
    return PolicyPoints(
        model=model, amount=state.amount[idx].round(2).tolist(),
        p=state.scores[model].test[idx].tolist(), is_fraud=state.y[idx].tolist(),
        sampled_genuine_share=len(take) / len(legit_idx),
    )
