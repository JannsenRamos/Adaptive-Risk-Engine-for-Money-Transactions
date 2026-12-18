"""Shared helpers for the routers."""

from __future__ import annotations

from fastapi import HTTPException, Request

from api.schemas import CostParamsIn, CostParamsOut
from api.state import State
from policy.costs import CostParams


def get_state(request: Request) -> State:
    return request.app.state.save


def resolve_params(state: State, given: CostParamsIn) -> CostParams:
    overrides = {k: v for k, v in given.model_dump().items() if v is not None}
    return state.cost_defaults.with_(**overrides)


def params_out(p: CostParams) -> CostParamsOut:
    return CostParamsOut(**p.to_dict())


def check_model(state: State, model: str) -> None:
    if model not in state.policy_models:
        raise HTTPException(422, f"unknown model {model!r}; use one of {state.policy_models}")
