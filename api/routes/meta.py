"""Health, dataset description and the read-only results."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from api.deps import get_state, params_out
from api.schemas import Health, Meta
from api.state import State

router = APIRouter(tags=["meta"])


@router.get("/health", response_model=Health)
def health(state: State = Depends(get_state)):
    m = state.manifest
    return Health(status="ok", dataset=m["dataset"], model_version=m["version"],
                  artifacts_created_at=m["created_at"])


@router.get("/meta", response_model=Meta)
def meta(state: State = Depends(get_state)):
    m = state.manifest
    return Meta(
        dataset=m["dataset"], dataset_title=m["dataset_title"], currency=m["currency"],
        currency_symbol=m["currency_symbol"], time_unit=m["time_unit"],
        model_version=m["version"], created_at=m["created_at"], periods=m["periods"],
        features=m["features"], feature_labels=m["feature_labels"],
        cost_defaults=params_out(state.cost_defaults), policy_models=state.policy_models,
        notes=m["notes"],
    )


class ResultsOut(BaseModel):
    model_version: str
    created_at: str
    periods: list[dict[str, Any]]
    metrics: dict[str, Any]
    curves: dict[str, Any]
    shap_global: list[dict[str, Any]]
    policy_default: dict[str, Any]


@router.get("/results", response_model=ResultsOut,
            summary="Held-out metrics, curves and the default policy comparison")
def results(state: State = Depends(get_state)):
    m = state.manifest
    return ResultsOut(model_version=m["version"], created_at=m["created_at"],
                      periods=m["periods"], metrics=state.metrics, curves=state.curves,
                      shap_global=state.shap_global, policy_default=state.policy_default)
