"""
scoring/datasets.py
───────────────────
The datasets the pipeline can run on, with everything that differs between
them: loading, features, time split, calibration, cost defaults, currency.

creditcard (default)
    ULB / Worldline credit-card transactions, Sept 2013, 48 hours, 284,807
    rows, 492 frauds. Amounts in euros. V1-V28 are PCA components (the
    original fields are confidential), so explanations name them as
    anonymised. No card or customer ID: velocity features are impossible.
    The model is genuinely uncertain here, which is what the cost policy
    needs.

paysim (comparison only)
    PaySim mobile-money simulation. Nearly separable (PR-AUC ~0.9998 even
    without its artifact features), so every policy ties with a fixed
    threshold. Kept to document why the project moved off it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from policy.costs import CostParams
from scoring.splits import TimeSplit

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Dataset:
    name: str
    title: str
    currency: str                      # ISO code, e.g. "EUR"
    currency_symbol: str
    time_unit: str                     # what `time` counts, for labels
    split: TimeSplit
    features: list[str]
    labels: dict[str, str]
    calibration: str                   # "sigmoid" or "isotonic"
    cost_defaults: CostParams
    keep_legit: float                  # share of legit train rows kept
    load: Callable[[Optional[int]], pd.DataFrame]   # → raw rows, time order
    build_features: Callable[[pd.DataFrame], pd.DataFrame]
    label_col: str
    amount_col: str
    time: Callable[[pd.DataFrame], np.ndarray]
    rule: Optional[Callable[[pd.DataFrame], np.ndarray]] = None
    rule_name: str = ""
    ablations: dict[str, list[str]] = field(default_factory=dict)
    clv_from_data: Optional[Callable[[pd.DataFrame], float]] = None
    lgbm_params: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


# ── creditcard ───────────────────────────────────────────────────────────────

CC_PCA = [f"V{i}" for i in range(1, 29)]
CC_FEATURES = CC_PCA + ["log_amount", "hour"]
CC_LABELS = {**{v: f"{v} (anonymised)" for v in CC_PCA},
             "log_amount": "Amount", "hour": "Hour of the daily cycle"}


def _load_creditcard(nrows: Optional[int] = None) -> pd.DataFrame:
    path = Path(os.environ.get("CREDITCARD_CSV", DATA_DIR / "creditcard.csv"))
    if not path.exists():
        raise FileNotFoundError(
            f"creditcard.csv not found at {path}. Download it from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud, place it in "
            "data/, or set CREDITCARD_CSV.")
    df = pd.read_csv(path, nrows=nrows)
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def _features_creditcard(df: pd.DataFrame) -> pd.DataFrame:
    X = df[CC_PCA].astype(np.float32).copy()
    X["log_amount"] = np.log1p(df["Amount"].to_numpy()).astype(np.float32)
    # Time is seconds since the first transaction. The start time isn't
    # published, so this is hours since start mod 24, not clock time.
    X["hour"] = ((df["Time"].to_numpy() // 3600) % 24).astype(np.float32)
    return X[CC_FEATURES]


CREDITCARD = Dataset(
    name="creditcard",
    title="Credit-card transactions (ULB, Sept 2013)",
    currency="EUR",
    currency_symbol="€",
    time_unit="hours",
    split=TimeSplit(train_end=26, cal_end=36),
    features=CC_FEATURES,
    labels=CC_LABELS,
    calibration="sigmoid",            # 84 calibration frauds: isotonic overfits
    # Assumptions, in euros. No customer ID, so CLV can't be estimated from data.
    cost_defaults=CostParams(liability=1.0, stepup_friction=1.0, stepup_catch_rate=0.85,
                             investigation_cost=10.0, churn_prob=0.05, clv=200.0),
    keep_legit=1.0,
    # 293 training frauds: smaller trees, more regularisation
    lgbm_params=dict(n_estimators=300, learning_rate=0.03, num_leaves=15,
                     min_child_samples=20, reg_lambda=5.0),
    load=_load_creditcard,
    build_features=_features_creditcard,
    label_col="Class",
    amount_col="Amount",
    time=lambda df: df["Time"].to_numpy() / 3600.0,
    notes=[
        "V1-V28 are PCA components released in place of the confidential "
        "original fields, so explanations can name them but not describe them.",
        "No card or customer ID, so there are no velocity features.",
        "Amounts are euros; cost settings are in euros too.",
        "The test period holds 115 frauds, so every metric has a bootstrap interval.",
    ],
)


# ── paysim ───────────────────────────────────────────────────────────────────

def _paysim() -> Dataset:
    from data.paysim_loader import load_paysim
    from scoring import features as pf

    raw_cols = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]

    def load(nrows):
        return load_paysim(nrows=nrows, columns=raw_cols)[raw_cols].reset_index(drop=True)

    def clv(df):
        from policy.costs import estimate_clv
        return estimate_clv(df.groupby("nameOrig", observed=True)["amount"].sum().to_numpy())

    return Dataset(
        name="paysim",
        title="PaySim mobile-money simulation (comparison only)",
        currency="PHP",
        currency_symbol="₱",
        time_unit="steps (hours)",
        split=TimeSplit(train_end=400, cal_end=500),
        features=pf.MODEL_FEATURES,
        labels=pf.FEATURE_LABELS,
        calibration="isotonic",
        cost_defaults=CostParams(),
        keep_legit=0.10,
        load=load,
        build_features=pf.build_features,
        label_col="isFraud",
        amount_col="amount",
        time=lambda df: df["step"].to_numpy(),
        rule=pf.rule_baseline,
        rule_name="TRANSFER/CASH_OUT that empties the account",
        ablations={
            "lgbm_mule": pf.MODEL_FEATURES + [pf.MULE_FEATURE],
            "lgbm_no_balance_errors": [f for f in pf.MODEL_FEATURES
                                       if f not in pf.BALANCE_ERROR_FEATURES],
        },
        clv_from_data=clv,
        notes=["Nearly separable: kept to document why the project moved off it."],
    )


def get_dataset(name: str) -> Dataset:
    if name == "creditcard":
        return CREDITCARD
    if name == "paysim":
        return _paysim()
    raise ValueError(f"unknown dataset {name!r}: use creditcard or paysim")
