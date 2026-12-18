"""Health, dataset description and the read-only results."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.deps import get_state, params_out
from api.schemas import (Baselines, Health, Interval, Meta, ModelMetrics, Outcome,
                         PolicyComparison, ResultsOut)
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


def _interval(raw: dict) -> Interval:
    return Interval(
        total_cost_ci95=raw["total_cost_ci95"],
        extra_cost_vs_cost_policy_ci95=raw["extra_cost_vs_cost_policy_ci95"],
        share_cheaper_than_cost_policy=raw["share_of_resamples_cheaper_than_cost_policy"],
    )


@router.get("/results", response_model=ResultsOut,
            summary="Held-out metrics, curves and the default policy comparison")
def results(state: State = Depends(get_state)):
    m, met, pol = state.manifest, state.metrics, state.policy_default
    models = {k: ModelMetrics(**{**v, "at_half": v["at_0.5"]}) for k, v in met["models"].items()}
    policy = {
        k: PolicyComparison(
            params=v["params"], tuned_on=v["tuned_on"], evaluated_on=v["evaluated_on"],
            results={name: Outcome(**o) for name, o in v["results"].items()},
            intervals={name: _interval(b) for name, b in v["bootstrap"].items()},
        ) for k, v in pol["by_model"].items()
    }
    return ResultsOut(
        model_version=m["version"], created_at=m["created_at"],
        dataset_title=m["dataset_title"], currency=m["currency"],
        currency_symbol=m["currency_symbol"], periods=m["periods"],
        test_period=met["test_period"], models=models, baselines=Baselines(**met["baselines"]),
        pr_curves=state.curves["pr"], calibration=state.curves["calibration"],
        shap_global=state.shap_global, policy=policy, sensitivity=pol["sensitivity"],
        notes=m["notes"],
    )
