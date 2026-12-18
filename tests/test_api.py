"""
API endpoint tests. They run against the real artifacts in
artifacts/creditcard/ and are skipped if those haven't been built:

    python -m scoring.build_artifacts
"""

from __future__ import annotations

import gzip
import json
import time

import numpy as np
import pandas as pd
import pytest

from api.state import DEFAULT_ARTIFACTS

ART = DEFAULT_ARTIFACTS / "creditcard"
pytestmark = pytest.mark.skipif(not (ART / "manifest.json").exists(),
                                reason="artifacts not built")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import create_app
    with TestClient(create_app()) as c:
        yield c


def test_health_and_meta(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["dataset"] == "creditcard"
    m = client.get("/api/meta").json()
    assert m["currency"] == "EUR" and m["currency_symbol"] == "€"
    assert [p["period"] for p in m["periods"]] == ["train", "cal", "test"]
    assert m["cost_defaults"]["block_cost"] == pytest.approx(
        m["cost_defaults"]["investigation_cost"]
        + m["cost_defaults"]["churn_prob"] * m["cost_defaults"]["clv"])
    assert "lgbm" in m["policy_models"]


def test_results_match_artifacts(client):
    r = client.get("/api/results").json()
    metrics = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
    assert r["models"]["lgbm"]["pr_auc"] == metrics["models"]["lgbm"]["pr_auc"]
    assert r["models"]["lgbm"]["at_half"] == metrics["models"]["lgbm"]["at_0.5"]
    assert r["currency"] == "EUR" and r["test_period"]["period"] == "test"
    assert "lgbm" in r["calibration"] and len(r["shap_global"]) > 0
    pol = r["policy"]["lgbm"]
    assert pol["intervals"]["fixed_threshold"]["share_cheaper_than_cost_policy"] >= 0
    assert len(r["sensitivity"]) == 12


def test_evaluate_default_matches_build(client):
    """The API reproduces the build's policy comparison exactly."""
    out = client.post("/api/policy/evaluate", json={}).json()
    built = json.loads((ART / "policy_default.json").read_text(encoding="utf-8"))
    built = built["by_model"]["lgbm"]["results"]
    for k in ("cost_policy", "fixed_threshold", "fixed_two_thresholds", "approve_all"):
        assert out["results"][k]["total_cost"] == pytest.approx(built[k]["total_cost"])


def test_evaluate_is_fast(client):
    body = {"params": {"stepup_friction": 2.0}}
    client.post("/api/policy/evaluate", json=body)        # warm up
    t = time.perf_counter()
    for _ in range(5):
        client.post("/api/policy/evaluate", json=body)
    per_call = (time.perf_counter() - t) / 5
    assert per_call < 0.30, f"{per_call*1000:.0f} ms per call"


def test_evaluate_params_and_boundaries(client):
    cheap = client.post("/api/policy/evaluate",
                        json={"params": {"stepup_friction": 0.1}}).json()
    dear = client.post("/api/policy/evaluate",
                       json={"params": {"stepup_friction": 15.0}}).json()
    assert cheap["params"]["stepup_friction"] == 0.1
    assert cheap["results"]["cost_policy"]["stepped_up"] > dear["results"]["cost_policy"]["stepped_up"]
    b = cheap["boundaries"]
    assert all(lo <= hi + 1e-12 for lo, hi in zip(b["p_low"], b["p_high"]))
    assert all(np.diff(b["p_low"]) <= 1e-12)          # bigger amounts → stricter


def test_evaluate_bootstrap_and_validation(client):
    out = client.post("/api/policy/evaluate", json={"bootstrap": True}).json()
    lo, hi = out["intervals"]["cost_policy"]["total_cost_ci95"]
    assert lo <= out["results"]["cost_policy"]["total_cost"] <= hi
    assert client.post("/api/policy/evaluate", json={"model": "nope"}).status_code == 422
    assert client.post("/api/policy/evaluate",
                       json={"params": {"liability": 2}}).status_code == 422


def test_points_include_every_fraud(client):
    pts = client.get("/api/policy/points?genuine=500").json()
    meta = client.get("/api/meta").json()
    assert sum(pts["is_fraud"]) == meta["periods"][2]["fraud"]
    assert len(pts["p"]) == len(pts["amount"]) == sum(pts["is_fraud"]) + 500


def _first_fraud(client) -> dict:
    return client.get("/api/transactions?only=fraud&sort=risk&limit=1").json()["rows"][0]


def test_score_row(client):
    row = _first_fraud(client)
    s = client.post("/api/score", json={"row_id": row["row_id"]}).json()
    assert s["is_fraud"] == 1
    assert s["p_fraud"] == pytest.approx(row["p_fraud"], rel=1e-5)
    assert s["decision"] == row["decision"]
    assert s["decision"] == min(s["expected_costs"], key=s["expected_costs"].get)
    assert len(s["reasons"]) == 5
    assert s["p_low"] <= s["p_high"]


def test_score_raw_transaction_matches_row(client):
    """Scoring raw fields gives the same answer as scoring the stored row."""
    row = _first_fraud(client)
    with gzip.open(ART / "test_transactions.csv.gz", "rt", encoding="utf-8") as fh:
        raw = pd.read_csv(fh)
    rec = raw.loc[raw.row_id == row["row_id"]].iloc[0]
    tx = {k: float(rec[k]) for k in ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]}
    by_raw = client.post("/api/score", json={"transaction": tx}).json()
    by_row = client.post("/api/score", json={"row_id": row["row_id"]}).json()
    assert by_raw["p_fraud"] == pytest.approx(by_row["p_fraud"], rel=1e-5)
    assert by_raw["decision"] == by_row["decision"] and by_raw["is_fraud"] is None


def test_score_errors(client):
    assert client.post("/api/score", json={}).status_code == 422
    assert client.post("/api/score", json={"row_id": -1}).status_code == 404
    assert client.post("/api/score", json={"transaction": {"Time": 0}}).status_code == 422


def test_transactions_filters(client):
    page = client.get("/api/transactions?only=fraud&sort=risk&limit=20").json()
    assert all(r["is_fraud"] == 1 for r in page["rows"])
    ps = [r["p_fraud"] for r in page["rows"]]
    assert ps == sorted(ps, reverse=True)
    blocked = client.get("/api/transactions?decision=block&limit=5").json()
    assert all(r["decision"] == "block" for r in blocked["rows"])


def test_full_replay_totals_match_evaluate(client):
    total = client.get("/api/transactions?limit=1").json()["total"]
    rep = client.post("/api/replay", json={"offset": total - 10, "limit": 10}).json()
    ev = client.post("/api/policy/evaluate", json={}).json()["results"]["cost_policy"]
    t = rep["totals_through_page"]
    assert t["processed"] == total
    assert t["total_cost"] == pytest.approx(ev["total_cost"])
    assert t["blocked"] == ev["blocked"] and t["stepped_up"] == ev["stepped_up"]
    times = [r["time"] for r in rep["rows"]]
    assert times == sorted(times)


def test_unknown_api_path_is_404(client):
    assert client.get("/api/nope").status_code == 404
