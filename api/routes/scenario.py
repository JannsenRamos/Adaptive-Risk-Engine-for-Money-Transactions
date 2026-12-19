"""Scenario mode: simulated attacks and context signals. Never feeds Results or Policy."""

from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException

from api.deps import get_state
from api.schemas import ScenarioIn, ScenarioOptions, ScenarioOut
from api.state import State
from scenario.simulate import (ATTACKS, BANNER, CURRENCY, CURRENCY_SYMBOL, SCENARIO_COSTS,
                               load_personas, run_scenario)

router = APIRouter(prefix="/scenario", tags=["scenario (simulated)"])


@lru_cache(maxsize=1)
def _personas() -> dict[str, dict]:
    return {p["persona_id"]: p for p in load_personas()}


@router.get("/options", response_model=ScenarioOptions, summary="Personas and attack types for scenario mode")
def options():
    personas = []
    for p in _personas().values():
        t = p["behavioral_traits"]
        personas.append(dict(
            persona_id=p["persona_id"], label=p["label"], income_range=p.get("income_range", ""),
            age_group=p.get("age_group", ""), platform=p.get("preferred_platform", ""),
            usage_frequency=t.get("usage_frequency", ""), avg_daily_velocity=int(t.get("avg_daily_velocity", 0)),
            avg_daily_spend=float(t.get("avg_daily_spend", 0)), primary_purposes=t.get("primary_purposes", []),
        ))
    return ScenarioOptions(
        banner=BANNER, currency=CURRENCY, currency_symbol=CURRENCY_SYMBOL, personas=personas,
        attacks=[dict(id=k, label=v.label, description=v.description) for k, v in ATTACKS.items()],
        params=SCENARIO_COSTS.to_dict(),
    )


@router.post("/run", response_model=ScenarioOut, summary="Run one simulated scenario (always synthetic)")
def run(body: ScenarioIn, state: State = Depends(get_state)):
    persona = _personas().get(body.persona_id)
    if persona is None:
        raise HTTPException(404, f"unknown persona {body.persona_id!r}")
    p, y = state.scores["lgbm"].test, state.y
    out = run_scenario(persona, list(dict.fromkeys(body.attacks)), p[y == 0], p[y == 1],
                       strength=body.strength, attack_visibility=body.attack_visibility, seed=body.seed)
    out["settings"] = body
    return out
