"""
scoring/build_artifacts.py
──────────────────────────
One run: raw CSV → features → time split → models → calibration →
cost-policy comparison → artifacts/<dataset>/ (everything the API and UI read).

    python -m scoring.build_artifacts                     # creditcard (default)
    python -m scoring.build_artifacts --dataset paysim    # comparison run

Every metric is on real rows from the held-out later period. Nothing from
scenario/ or data/fraud_augment.py is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, precision_score, recall_score)

from policy.costs import (bootstrap_costs, compare_policies, decide, fixed_actions,
                          outcomes, row_costs, tune_fixed)
from scoring.datasets import Dataset, get_dataset
from scoring.explain import Explainer
from scoring.model import calibrate, downsample_legit, fit_lgbm, fit_logreg
from scoring.splits import period_table

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

# Windows consoles default to cp1252, which can't print ₱ or €.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(msg: str) -> None:
    print(f"[build {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pr_points(y, score, n=201) -> dict:
    """
    Interpolated precision (best precision at recall >= r) on an even recall
    grid. Sampling the raw curve by index would put nearly every point in
    the low-precision tail and draw a straight line through the rest.
    """
    precision, recall, _ = precision_recall_curve(y, score)
    order = np.argsort(recall)
    rec, prec = recall[order], precision[order]
    best_from_here = np.maximum.accumulate(prec[::-1])[::-1]
    grid = np.linspace(0, 1, n)
    idx = np.minimum(np.searchsorted(rec, grid, side="left"), len(rec) - 1)
    return {"recall": grid.round(4).tolist(), "precision": best_from_here[idx].round(5).tolist()}


def binary_metrics(y, flags) -> dict:
    return {"precision": float(precision_score(y, flags, zero_division=0)),
            "recall": float(recall_score(y, flags, zero_division=0)),
            "flagged": int(np.sum(flags))}


def bootstrap_pr_auc(y, score, n_boot=1000, seed=0) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], score[idx]))
    return np.percentile(vals, [2.5, 97.5]).tolist()


def policy_block(y_cal, p_cal, a_cal, y_te, p_te, a_te, params, rule_te=None) -> dict:
    """Tune fixed thresholds on cal, then compare every policy on test."""
    fixed = tune_fixed(y_cal, p_cal, a_cal, params)
    fixed2 = tune_fixed(y_cal, p_cal, a_cal, params, with_stepup=True)
    results = compare_policies(y_te, p_te, a_te, params, fixed, fixed2, rule_te)
    per_row = {
        "cost_policy": row_costs(y_te, decide(p_te, a_te, params), a_te, params),
        "fixed_threshold": row_costs(y_te, fixed_actions(p_te, fixed["t_block"]), a_te, params),
        "fixed_two_thresholds": row_costs(
            y_te, fixed_actions(p_te, fixed2["t_block"], fixed2["t_stepup"]), a_te, params),
    }
    return {"params": params.to_dict(), "tuned_on": "cal", "evaluated_on": "test",
            "results": results,
            "bootstrap": bootstrap_costs(per_row, reference="cost_policy")}


def main(dataset: str = "creditcard", out_root: Path = ARTIFACTS,
         nrows: int | None = None) -> dict:
    t0 = time.time()
    ds: Dataset = get_dataset(dataset)
    out_dir = out_root / ds.name
    cur = ds.currency_symbol

    log(f"loading {ds.name} …")
    df = ds.load(nrows)
    y = df[ds.label_col].to_numpy(np.int8)
    t = ds.time(df)
    amount = df[ds.amount_col].to_numpy(np.float64)
    log(f"{len(df):,} rows, {int(y.sum()):,} fraud")

    log("building features …")
    X = ds.build_features(df)
    m = ds.split.masks(t)
    periods = period_table(t, y, ds.split)
    for p in periods:
        log(f"  {p['period']:5s} {p['rows']:>9,} rows {p['fraud']:>5} fraud ({p['fraud_rate']:.3%})")

    train_idx = np.flatnonzero(m["train"])
    sub = train_idx[downsample_legit(y[train_idx], ds.keep_legit)]
    X_tr, y_tr = X.iloc[sub], y[sub]
    X_cal, y_cal = X[m["cal"]], y[m["cal"]]
    X_te, y_te = X[m["test"]], y[m["test"]]
    a_cal, a_te = amount[m["cal"]], amount[m["test"]]

    specs = {"lgbm": ("lgbm", ds.features), "logreg": ("logreg", ds.features)}
    specs.update({k: ("lgbm", feats) for k, feats in ds.ablations.items()})
    models = {}
    for name, (kind, feats) in specs.items():
        log(f"fitting {name} ({len(feats)} features) …")
        est = fit_lgbm(X_tr, y_tr, feats, **ds.lgbm_params) if kind == "lgbm" \
            else fit_logreg(X_tr, y_tr, feats)
        models[name] = calibrate(name, est, feats, X_cal, y_cal, ds.calibration)

    raw = {k: mod.raw_score(X_te) for k, mod in models.items()}
    cal = {k: mod.predict_proba(X_te) for k, mod in models.items()}
    p_cal_period = {k: models[k].predict_proba(X_cal) for k in ("lgbm", "logreg")}
    rule_te = ds.rule(X_te) if ds.rule else None

    # ── model metrics on the held-out later period ──────────────────────────
    metrics = {"test_period": periods[2], "models": {}, "baselines": {
        "base_rate_pr_auc": float(y_te.mean())}}
    for k in models:
        metrics["models"][k] = {
            "pr_auc": float(average_precision_score(y_te, raw[k])),
            "pr_auc_ci95": bootstrap_pr_auc(y_te, raw[k]),
            "brier": float(brier_score_loss(y_te, cal[k])),
            "mean_p": float(cal[k].mean()),
            "at_0.5": binary_metrics(y_te, cal[k] >= 0.5),
        }
        v = metrics["models"][k]
        log(f"{k:24s} PR-AUC {v['pr_auc']:.4f} [{v['pr_auc_ci95'][0]:.3f}, "
            f"{v['pr_auc_ci95'][1]:.3f}]  Brier {v['brier']:.6f}")
    if rule_te is not None:
        metrics["baselines"]["rule"] = {"name": ds.rule_name, **binary_metrics(y_te, rule_te)}
    if "isFlaggedFraud" in df.columns:
        metrics["baselines"]["isFlaggedFraud"] = binary_metrics(
            y_te, df.loc[m["test"], "isFlaggedFraud"].to_numpy())

    curves = {"pr": {k: pr_points(y_te, raw[k]) for k in models}, "calibration": {}}
    for k in ("lgbm", "logreg"):
        frac, mean_pred = calibration_curve(y_te, cal[k], n_bins=10, strategy="quantile")
        curves["calibration"][k] = {"mean_predicted": mean_pred.round(6).tolist(),
                                    "fraction_fraud": frac.round(6).tolist()}

    # ── cost policy vs fixed thresholds ─────────────────────────────────────
    params = ds.cost_defaults
    if ds.clv_from_data:
        params = params.with_(clv=round(ds.clv_from_data(df.loc[m["train"]]), 2))
    log(f"block cost {cur}{params.block_cost:,.2f}  friction {cur}{params.stepup_friction:,.2f}")

    log("comparing policies (thresholds tuned on calibration period) …")
    policy = {"currency": ds.currency, "by_model": {}}
    for k in ("lgbm", "logreg"):
        policy["by_model"][k] = policy_block(y_cal, p_cal_period[k], a_cal,
                                             y_te, cal[k], a_te, params, rule_te)
    for k, v in policy["by_model"]["lgbm"]["results"].items():
        log(f"  {k:22s} total {cur}{v['total_cost']:>14,.0f}  stopped "
            f"{v['fraud_pesos_stopped_share']:.1%}  genuine hit "
            f"{v['genuine_stepped_up'] + v['genuine_blocked']:,}")

    log("sensitivity: friction × liability …")
    sensitivity = []
    base = params.stepup_friction
    for f_mult in (0.25, 0.5, 1, 2, 5, 10):
        for L in (0.5, 1.0):
            pp = params.with_(stepup_friction=base * f_mult, liability=L)
            blk = policy_block(y_cal, p_cal_period["lgbm"], a_cal, y_te, cal["lgbm"], a_te, pp)
            r, b = blk["results"], blk["bootstrap"]
            sensitivity.append({
                "stepup_friction": pp.stepup_friction, "liability": L,
                **{f"{k}_total": r[k]["total_cost"] for k in
                   ("cost_policy", "fixed_threshold", "fixed_two_thresholds")},
                "cost_policy_stepped_up": r["cost_policy"]["stepped_up"],
                "extra_cost_fixed_vs_policy_ci95":
                    b["fixed_threshold"]["extra_cost_vs_cost_policy_ci95"],
                "extra_cost_fixed2_vs_policy_ci95":
                    b["fixed_two_thresholds"]["extra_cost_vs_cost_policy_ci95"],
            })
    policy["sensitivity"] = sensitivity

    log("SHAP global importance …")
    explainer = Explainer(models["lgbm"].estimator, ds.features, ds.labels, cur)
    rng = np.random.default_rng(0)
    sample = rng.choice(len(X_te), size=min(20_000, len(X_te)), replace=False)
    shap_global = explainer.global_importance(X_te.iloc[sample])

    # ── write ───────────────────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "models.pkl", "wb") as f:
        pickle.dump(models, f)

    test_rows = df.loc[m["test"]].copy()
    test_rows.insert(0, "row_id", test_rows.index.to_numpy())
    for col in test_rows.select_dtypes(exclude="number").columns:
        test_rows[col] = test_rows[col].astype(str)
    test_rows.to_csv(out_dir / "test_transactions.csv.gz", index=False, compression="gzip")
    np.savez_compressed(
        out_dir / "test_scores.npz",
        row_id=test_rows["row_id"].to_numpy(np.int64), time=t[m["test"]],
        amount=a_te, y=y_te, decision_default=decide(cal["lgbm"], a_te, params),
        **({"rule": rule_te} if rule_te is not None else {}),
        **{f"p_{k}": v for k, v in cal.items()},
    )
    np.savez_compressed(out_dir / "test_features.npz",
                        columns=np.array(list(X_te.columns)), values=X_te.to_numpy(np.float32))
    np.savez_compressed(out_dir / "cal_scores.npz", y=y_cal, amount=a_cal,
                        **{f"p_{k}": v for k, v in p_cal_period.items()})

    def dump(name, obj):
        (out_dir / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")

    fingerprint = hashlib.sha256(json.dumps(
        [ds.name, ds.features, ds.split.to_dict(), ds.keep_legit, ds.lgbm_params,
         ds.calibration, nrows]).encode()).hexdigest()[:8]
    created = datetime.now(timezone.utc)
    manifest = {
        "version": f"{created:%Y%m%d-%H%M}-{fingerprint}",
        "created_at": created.isoformat(timespec="seconds"),
        "dataset": ds.name,
        "dataset_title": ds.title,
        "currency": ds.currency,
        "currency_symbol": ds.currency_symbol,
        "time_unit": ds.time_unit,
        "split": ds.split.to_dict(),
        "periods": periods,
        "features": ds.features,
        "feature_labels": ds.labels,
        "ablations": {k: v for k, v in ds.ablations.items()},
        "calibration": ds.calibration,
        "train_keep_legit_share": ds.keep_legit,
        "cost_defaults": params.to_dict(),
        "rows_total": int(len(df)),
        "nrows_requested": nrows,
        "notes": ds.notes + ["All metrics are on real rows from the later test period. "
                             "Scenario mode data is never included."],
        "runtime_seconds": round(time.time() - t0, 1),
        "python": platform.python_version(),
    }
    dump("manifest.json", manifest)
    dump("metrics.json", metrics)
    dump("curves.json", curves)
    dump("policy_default.json", policy)
    dump("shap_global.json", shap_global)
    log(f"done in {manifest['runtime_seconds']}s → {out_dir}")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="creditcard", choices=["creditcard", "paysim"])
    ap.add_argument("--nrows", type=int, default=None, help="dev only: first N rows")
    ap.add_argument("--out", type=Path, default=ARTIFACTS)
    a = ap.parse_args()
    main(a.dataset, a.out, a.nrows)
