"""
scoring/explain.py
──────────────────
Reasons behind a score, from SHAP values on the model's own features.
Replaces the hand-written waterfall chart in the old UI.
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional

import numpy as np
import pandas as pd
import shap

_BOOL_FEATURES = {
    "is_night", "dest_is_merchant", "empties_account", "orig_zero_balance",
    "dest_balances_zero", "dest_is_new",
}


class Explainer:
    def __init__(self, lgbm_model, features: list[str], labels: dict[str, str],
                 currency_symbol: str = "€",
                 formatter: Optional[Callable[[str, float, str], str]] = None):
        self.features = features
        self.labels = labels
        self.currency_symbol = currency_symbol
        self.formatter = formatter or format_value
        self._tree = shap.TreeExplainer(lgbm_model)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            vals = self._tree.shap_values(X[self.features])
        if isinstance(vals, list):          # older shap: one array per class
            vals = vals[1]
        vals = np.asarray(vals)
        if vals.ndim == 3:                  # (rows, features, classes)
            vals = vals[:, :, 1]
        return vals

    def reasons(self, row: pd.DataFrame, top_k: int = 5) -> list[dict]:
        """Top features pushing this one row's score up or down (log-odds units)."""
        vals = self.shap_values(row)[0]
        order = np.argsort(-np.abs(vals))[:top_k]
        out = []
        for i in order:
            name = self.features[i]
            out.append({
                "feature": name,
                "label": self.labels.get(name, name),
                "value": self.formatter(name, float(row[name].iloc[0]), self.currency_symbol),
                "shap": float(vals[i]),
                "direction": "raises risk" if vals[i] > 0 else "lowers risk",
            })
        return out

    def global_importance(self, X: pd.DataFrame) -> list[dict]:
        vals = np.abs(self.shap_values(X)).mean(axis=0)
        order = np.argsort(-vals)
        return [
            {"feature": self.features[i],
             "label": self.labels.get(self.features[i], self.features[i]),
             "mean_abs_shap": float(vals[i])}
            for i in order
        ]


def format_value(name: str, v: float, cur: str = "€") -> str:
    if np.isnan(v):
        return "n/a"
    if name == "type_code":
        from scoring.features import TX_TYPES
        return TX_TYPES[int(v)]
    if name == "log_amount":
        return f"{cur}{np.expm1(v):,.2f}"
    if name in _BOOL_FEATURES:
        return "yes" if v >= 0.5 else "no"
    if name in ("dest_in_amount_24", "orig_balance_error", "dest_balance_error"):
        return f"{cur}{v:,.2f}"
    if name == "amount_over_balance":
        return f"{v:.2f}×"
    if name == "hour":
        return f"{int(v):02d}:00"
    if name.startswith("V") and name[1:].isdigit():
        return f"{v:+.2f}"
    return f"{v:,.0f}"
