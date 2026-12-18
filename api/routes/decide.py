"""Decide, transaction browser and replay."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import check_model, get_state, params_out, resolve_params
from api.schemas import (ReplayIn, ReplayOut, ReplayTotals, ScoreIn, ScoreOut, TxPage,
                         TxRow)
from api.state import State
from policy.costs import (ACTIONS, BLOCK, STEP_UP, APPROVE, boundaries, decide,
                          expected_costs, row_costs)

router = APIRouter(tags=["decide"])


@router.post("/score", response_model=ScoreOut,
             summary="P(fraud), cost of each action, decision and reasons for one transaction")
def score(body: ScoreIn, state: State = Depends(get_state)):
    params = resolve_params(state, body.params)
    ds = state.dataset
    if (body.row_id is None) == (body.transaction is None):
        raise HTTPException(422, "give exactly one of row_id or transaction")

    is_fraud = None
    if body.row_id is not None:
        pos = state.position.get(body.row_id)
        if pos is None:
            raise HTTPException(404, f"row_id {body.row_id} is not in the test period")
        X = state.features.iloc[[pos]]
        amount = float(state.amount[pos])
        is_fraud = int(state.y[pos])
    else:
        if ds.name != "creditcard":
            raise HTTPException(422, f"{ds.name} needs account history; score by row_id")
        needed = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
        missing = [k for k in needed if k not in body.transaction]
        if missing:
            raise HTTPException(422, f"missing fields: {missing}")
        raw = pd.DataFrame([{k: body.transaction[k] for k in needed}])
        X = ds.build_features(raw)
        amount = float(body.transaction["Amount"])

    p = float(state.models["lgbm"].predict_proba(X)[0])
    costs = expected_costs([p], [amount], params)[0]
    lo, hi = boundaries([amount], params)
    return ScoreOut(
        row_id=body.row_id, amount=amount, p_fraud=p,
        expected_costs={name: float(costs[i]) for i, name in enumerate(ACTIONS)},
        decision=ACTIONS[int(np.argmin(costs))], p_low=float(lo[0]), p_high=float(hi[0]),
        reasons=state.explainer.reasons(X), is_fraud=is_fraud, params=params_out(params),
    )


def _rows(state: State, idx: np.ndarray, p: np.ndarray, act: np.ndarray) -> list[TxRow]:
    return [TxRow(row_id=int(state.row_id[i]), time=float(state.time[i]),
                  amount=float(state.amount[i]), p_fraud=float(p[i]),
                  decision=ACTIONS[int(act[i])], is_fraud=int(state.y[i])) for i in idx]


@router.get("/transactions", response_model=TxPage,
            summary="Browse test-period transactions under the default costs")
def transactions(
    offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=500),
    only: Optional[Literal["fraud", "genuine"]] = None,
    decision: Optional[Literal["approve", "step_up", "block"]] = None,
    sort: Literal["time", "risk"] = "time",
    state: State = Depends(get_state),
):
    p = state.scores["lgbm"].test
    act = decide(p, state.amount, state.cost_defaults)
    keep = np.ones(len(p), bool)
    if only == "fraud":
        keep &= state.y == 1
    elif only == "genuine":
        keep &= state.y == 0
    if decision:
        keep &= act == ACTIONS.index(decision)
    idx = np.flatnonzero(keep)
    if sort == "risk":
        idx = idx[np.argsort(-p[idx], kind="stable")]
    return TxPage(total=len(idx), offset=offset,
                  rows=_rows(state, idx[offset:offset + limit], p, act))


@router.post("/replay", response_model=ReplayOut,
             summary="Test-period transactions in time order, with running totals")
def replay(body: ReplayIn, state: State = Depends(get_state)):
    check_model(state, body.model)
    params = resolve_params(state, body.params)
    p = state.scores[body.model].test
    act = decide(p, state.amount, params)
    end = min(body.offset + body.limit, len(p))
    upto = slice(0, end)
    a, y, ac = state.amount[upto], state.y[upto].astype(bool), act[upto]
    c = params.stepup_catch_rate
    totals = ReplayTotals(
        processed=end,
        approved=int((ac == APPROVE).sum()), stepped_up=int((ac == STEP_UP).sum()),
        blocked=int((ac == BLOCK).sum()), fraud_seen=int(y.sum()),
        fraud_pesos_stopped=float(a[y & (ac == BLOCK)].sum() + c * a[y & (ac == STEP_UP)].sum()),
        total_cost=float(row_costs(y, ac, a, params).sum()),
    )
    return ReplayOut(total=len(p), offset=body.offset,
                     rows=_rows(state, np.arange(body.offset, end), p, act),
                     totals_through_page=totals)
