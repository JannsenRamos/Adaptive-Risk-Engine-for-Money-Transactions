"""
scoring/model.py
────────────────
Risk models: a logistic-regression baseline and LightGBM, each followed by
calibration so the output can be read as P(fraud): Platt scaling (sigmoid)
when the calibration period has few frauds, isotonic when it has many.

Training keeps every fraud row and a random share of legitimate rows (to
keep fitting fast). That inflates raw scores; the calibrator, fitted on the
untouched calibration period, maps them back to real probabilities. The
cost policy depends on that: it multiplies P(fraud) by the amount.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LGBM_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)


def downsample_legit(y: np.ndarray, keep_share: float, seed: int = 42) -> np.ndarray:
    """Index of all fraud rows plus `keep_share` of legitimate rows."""
    rng = np.random.default_rng(seed)
    keep = (y == 1) | (rng.random(len(y)) < keep_share)
    return np.flatnonzero(keep)


class PlattCalibrator:
    """Logistic fit on the logit of the raw score; stable with few positives."""

    def __init__(self):
        self._lr = LogisticRegression(C=1e6, max_iter=1000)

    @staticmethod
    def _logit(s):
        s = np.clip(np.asarray(s, dtype=np.float64), 1e-9, 1 - 1e-9)
        return np.log(s / (1 - s)).reshape(-1, 1)

    def fit(self, s, y):
        self._lr.fit(self._logit(s), y)
        return self

    def predict(self, s):
        return self._lr.predict_proba(self._logit(s))[:, 1]


@dataclass
class CalibratedModel:
    name: str
    features: list[str]
    estimator: object
    calibrator: object   # IsotonicRegression or PlattCalibrator

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features]
        if isinstance(self.estimator, lgb.LGBMClassifier):
            return self.estimator.predict_proba(X)[:, 1]
        return self.estimator.predict_proba(_fill_for_linear(X))[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict(self.raw_score(X))


def _fill_for_linear(X: pd.DataFrame) -> pd.DataFrame:
    """LR can't take NaN or huge ranges: fill gaps, squash heavy tails."""
    X = X.copy()
    for col in X.columns:
        v = X[col].astype(np.float64)
        if v.abs().max() > 1e3:
            v = np.sign(v) * np.log1p(v.abs())
        X[col] = v.fillna(-1.0)
    return X


def fit_lgbm(X: pd.DataFrame, y: np.ndarray, features: list[str],
             **overrides) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**{**LGBM_PARAMS, **overrides})
    model.fit(X[features], y)
    return model


def fit_logreg(X: pd.DataFrame, y: np.ndarray, features: list[str]):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    model.fit(_fill_for_linear(X[features]), y)
    return model


def calibrate(name: str, estimator, features: list[str],
              X_cal: pd.DataFrame, y_cal: np.ndarray, method: str = "isotonic") -> CalibratedModel:
    cal = IsotonicRegression(out_of_bounds="clip") if method == "isotonic" else PlattCalibrator()
    m = CalibratedModel(name, features, estimator, cal)
    m.calibrator.fit(m.raw_score(X_cal), y_cal)
    return m
