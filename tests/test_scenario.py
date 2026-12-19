"""
Scenario mode is simulated. These tests keep it fenced off: every response is
marked synthetic, and running scenarios never changes what Results or Policy
report (Phase 5's "done when").
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from api.state import DEFAULT_ARTIFACTS
from scenario.simulate import ATTACKS, load_personas, run_scenario

ROOT = Path(__file__).resolve().parents[1]
ART = DEFAULT_ARTIFACTS / "creditcard"
needs_artifacts = pytest.mark.skipif(not (ART / "manifest.json").exists(), reason="artifacts not built")

# Modules behind every reported number: none may touch scenario mode
REAL_METRIC_SOURCES = [
    *sorted((ROOT / "scoring").glob("*.py")), *sorted((ROOT / "policy").glob("*.py")),
    ROOT / "api" / "routes" / "meta.py", ROOT / "api" / "routes" / "policy.py",
    ROOT / "api" / "routes" / "decide.py", ROOT / "api" / "state.py",
]
REAL_PAGES = [ROOT / "dashboard" / "src" / "pages" / f for f in ("Results.tsx", "Policy.tsx", "Decide.tsx", "Replay.tsx")]


def test_real_metric_code_never_imports_scenario():
    for path in REAL_METRIC_SOURCES:
        src = path.read_text(encoding="utf-8")
        assert "import scenario" not in src and "from scenario" not in src, path


def test_real_pages_never_call_scenario_api():
    for path in REAL_PAGES:
        src = path.read_text(encoding="utf-8")
        assert "/api/scenario" not in src and "useScenario" not in src, path


def _pools():
    rng = np.random.default_rng(0)
    return rng.beta(0.5, 2000, 5000), rng.beta(5, 1, 200)


def test_simulation_is_marked_and_repeatable():
    persona = load_personas()[1]
    g, f = _pools()
    a = run_scenario(persona, list(ATTACKS), g, f, seed=3)
    b = run_scenario(persona, list(ATTACKS), g, f, seed=3)
    assert a["synthetic"] is True and "not included" in a["banner"]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert [k["kind"] for k in a["by_kind"]] == ["genuine", *ATTACKS]
    assert a["with_context"]["n_fraud"] == 50 * len(ATTACKS)


def test_no_signals_means_no_change():
    persona = load_personas()[0]
    g, f = _pools()
    r = run_scenario(persona, ["session_hijack"], g, f, strength=0.0)
    assert r["with_context"] == r["without_context"]


def test_signals_help_against_account_drain():
    persona = load_personas()[1]
    g, f = _pools()
    r = run_scenario(persona, ["account_drain"], g, f, strength=1.0)
    drain = next(k for k in r["by_kind"] if k["kind"] == "account_drain")
    assert drain["stopped_share_with"] > drain["stopped_share_without"]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import create_app
    with TestClient(create_app()) as c:
        yield c


@needs_artifacts
def test_scenario_never_changes_results_or_policy(client):
    before_results = client.get("/api/results").json()
    before_policy = client.post("/api/policy/evaluate", json={}).json()
    opts = client.get("/api/scenario/options").json()
    assert opts["synthetic"] is True
    for p in opts["personas"]:
        out = client.post("/api/scenario/run", json={"persona_id": p["persona_id"], "strength": 2.0}).json()
        assert out["synthetic"] is True and out["currency"] == "PHP"
    assert client.get("/api/results").json() == before_results
    assert client.post("/api/policy/evaluate", json={}).json() == before_policy
    assert "synthetic" not in json.dumps(before_results) and "synthetic" not in json.dumps(before_policy)


@needs_artifacts
def test_scenario_validation(client):
    assert client.post("/api/scenario/run", json={"persona_id": "nobody"}).status_code == 404
    assert client.post("/api/scenario/run", json={"persona_id": "pro_mae_02", "attacks": ["meteor"]}).status_code == 422
    assert client.post("/api/scenario/run", json={"persona_id": "pro_mae_02", "strength": 9}).status_code == 422
    out = client.post("/api/scenario/run", json={"persona_id": "pro_mae_02", "attacks": []}).json()
    assert [k["kind"] for k in out["by_kind"]] == ["genuine"]
