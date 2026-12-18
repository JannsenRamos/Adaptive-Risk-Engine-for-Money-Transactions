"""
scoring/features.py
───────────────────
Feature-vector assembler.

Takes the raw transaction fields, the ContextRetriever output, and the
VelocityEngine output and produces a single, flat, ordered dictionary that
is ready to be consumed by:

  • The LightGBM / RandomForest classifier  (model features)
  • The FrictionSlider                      (weighted risk score)
  • The explainability / SHAP layer         (human-readable keys)

Design principles
─────────────────
1. **Single source of truth** — every downstream consumer reads from the same
   FeatureVector instead of computing features ad hoc.
2. **Flat dict** — no nested objects.  This makes DataFrame conversion, JSON
   serialisation, and logging trivial.
3. **Deterministic key order** — FEATURE_NAMES defines the canonical order so
   numpy arrays built from `vector.model_array()` are always aligned with the
   model's expected column order.
4. **Immutable** — FeatureVector is a frozen dataclass; the dict is built once
   via `assemble()` and never mutated.

Usage
─────
    from scenario.signals import assemble, FeatureVector

    vec = assemble(
        context_result = ctx.evaluate(purpose, events, amount),
        vel_penalty    = 2.1,
        vel_info       = velocity.get_spend_info(),
        raw_amount     = 5000.0,
        raw_purpose    = "p2p_transfer",
        persona_id     = "student_tng_01",
    )
    vec.model_dict()    # → dict with just the 7 model features
    vec.model_array()   # → np.ndarray of shape (7,)
    vec.full_dict()     # → dict with all 18 fields (model + metadata)
    vec.explain_dict()  # → human-readable labels for UI waterfall charts
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from scenario.context import ContextResult

# ── Canonical feature names (model column order) ─────────────────────────────
# These are the features the ML model is trained on.  Order matters —
# model_array() returns values in exactly this sequence.

FEATURE_NAMES: list[str] = [
    "drift",              # purpose drift score          [0, 1]
    "preamble_score",     # human-preamble gate score    [0, 1]
    "vel_penalty",        # velocity penalty multiplier  [1, 3]
    "amount_risk",        # per-persona amount risk      [0, 1]
    "amount_zscore",      # signed z-score (unbounded)
    "off_hours",          # binary: tx during off-hours  {0, 1}
    "spend_pct",          # cumulative daily spend / limit  [0, 1]
]

# ── Metadata field names (included in full_dict, excluded from model) ────────

META_NAMES: list[str] = [
    "raw_amount",
    "raw_purpose",
    "persona_id",
    "preamble_passed",
    "preamble_hits",
    "preamble_total_events",
    "amount_mu",
    "amount_sigma",
    "tokens_remaining",
    "daily_spent",
    "daily_limit",
]

# Human-friendly labels for signal-contribution charts / SHAP plots
_EXPLAIN_LABELS: Dict[str, str] = {
    "drift":          "Purpose Drift",
    "preamble_score": "Preamble Anomaly",
    "vel_penalty":    "Velocity Penalty",
    "amount_risk":    "Amount Risk",
    "amount_zscore":  "Amount Z-Score",
    "off_hours":      "Off-Hours Flag",
    "spend_pct":      "Daily Spend %",
}


# ── FeatureVector ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeatureVector:
    """
    Immutable container holding every field produced by `assemble()`.

    Three views are available:
      • model_dict()   — just the model features (for sklearn / lightgbm)
      • model_array()  — same as model_dict but as a 1-D numpy array
      • full_dict()    — model features + metadata (for logging / API response)
      • explain_dict() — human labels → values (for UI waterfall charts)
    """

    # ── Model features ────────────────────────────────────────────────────────
    drift:          float
    preamble_score: float
    vel_penalty:    float
    amount_risk:    float
    amount_zscore:  float
    off_hours:      float    # 0.0 or 1.0
    spend_pct:      float

    # ── Metadata ──────────────────────────────────────────────────────────────
    raw_amount:             float
    raw_purpose:            str
    persona_id:             str
    preamble_passed:        bool
    preamble_hits:          int
    preamble_total_events:  int
    amount_mu:              float
    amount_sigma:           float
    tokens_remaining:       float
    daily_spent:            float
    daily_limit:            float

    # ── Views ─────────────────────────────────────────────────────────────────

    def model_dict(self) -> Dict[str, float]:
        """Return only the model-input features as a dict (canonical order)."""
        return {name: getattr(self, name) for name in FEATURE_NAMES}

    def model_array(self) -> np.ndarray:
        """Return model features as a 1-D float64 numpy array."""
        return np.array([getattr(self, name) for name in FEATURE_NAMES],
                        dtype=np.float64)

    def full_dict(self) -> Dict[str, object]:
        """Return all fields — model features + metadata — as a flat dict."""
        d: Dict[str, object] = {}
        for name in FEATURE_NAMES:
            d[name] = getattr(self, name)
        for name in META_NAMES:
            d[name] = getattr(self, name)
        return d

    def explain_dict(self) -> Dict[str, float]:
        """Return human-readable labels → feature values for UI display."""
        return {
            _EXPLAIN_LABELS[name]: getattr(self, name)
            for name in FEATURE_NAMES
        }

    def to_model_row(self) -> Dict[str, float]:
        """
        Alias for model_dict() — named to match pandas convention.
        `pd.DataFrame([vec.to_model_row() for vec in vectors])` produces a
        DataFrame with columns in FEATURE_NAMES order.
        """
        return self.model_dict()


# ── Public assembler function ─────────────────────────────────────────────────

def assemble(
    context_result: ContextResult,
    vel_penalty:    float,
    vel_info:       Dict[str, object],
    raw_amount:     float,
    raw_purpose:    str,
    persona_id:     str,
) -> FeatureVector:
    """
    Combine all upstream signals into a single FeatureVector.

    Parameters
    ----------
    context_result : Output of ContextRetriever.evaluate().
    vel_penalty    : The numeric penalty from VelocityEngine.check_velocity()[1].
    vel_info       : Dict from VelocityEngine.get_spend_info().
    raw_amount     : Original transaction amount (₱).
    raw_purpose    : Transaction purpose string (e.g. "food_bev").
    persona_id     : Persona identifier (e.g. "student_tng_01").

    Returns
    -------
    FeatureVector with all model features and metadata populated.

    Notes
    -----
    `vel_penalty` is passed separately from `vel_info` because
    `check_velocity()` mutates state (token bucket) while `get_spend_info()`
    is a read-only snapshot.  The caller controls when each is invoked.
    """
    # ── Extract context signals ───────────────────────────────────────────────
    drift          = context_result.drift
    preamble_score = context_result.preamble_score
    amount_risk    = context_result.amount_risk
    amount_zscore  = context_result.amount.zscore

    # ── Extract preamble metadata ─────────────────────────────────────────────
    preamble       = context_result.preamble
    preamble_passed = preamble.passed
    preamble_hits   = preamble.preamble_hits
    preamble_total  = preamble.total_events

    # ── Extract amount metadata ───────────────────────────────────────────────
    amount_mu    = context_result.amount.mu
    amount_sigma = context_result.amount.sigma

    # ── Extract velocity metadata ─────────────────────────────────────────────
    off_hours        = 1.0 if vel_info.get("is_off_hours", False) else 0.0
    spend_pct        = float(vel_info.get("pct_used", 0.0))
    tokens_remaining = float(vel_info.get("tokens_remaining", 0.0))
    daily_spent      = float(vel_info.get("spent_today", 0.0))
    daily_limit      = float(vel_info.get("daily_limit", 0.0))

    # ── Clamp / round model features for numerical stability ──────────────────
    drift          = _clamp(drift, 0.0, 1.0)
    preamble_score = _clamp(preamble_score, 0.0, 1.0)
    vel_penalty    = _clamp(float(vel_penalty), 1.0, 9.0)   # ≤ 3 normally; 9 is safety cap
    amount_risk    = _clamp(amount_risk, 0.0, 1.0)
    # amount_zscore is intentionally unbounded (signed)
    off_hours      = _clamp(off_hours, 0.0, 1.0)
    spend_pct      = _clamp(spend_pct, 0.0, 1.0)

    return FeatureVector(
        # Model features
        drift          = round(drift, 4),
        preamble_score = round(preamble_score, 4),
        vel_penalty    = round(vel_penalty, 4),
        amount_risk    = round(amount_risk, 4),
        amount_zscore  = round(amount_zscore, 4),
        off_hours      = off_hours,
        spend_pct      = round(spend_pct, 4),
        # Metadata
        raw_amount            = float(raw_amount),
        raw_purpose           = str(raw_purpose),
        persona_id            = str(persona_id),
        preamble_passed       = preamble_passed,
        preamble_hits         = preamble_hits,
        preamble_total_events = preamble_total,
        amount_mu             = amount_mu,
        amount_sigma          = amount_sigma,
        tokens_remaining      = round(tokens_remaining, 2),
        daily_spent           = round(daily_spent, 2),
        daily_limit           = round(daily_limit, 2),
    )


# ── Batch assembler ───────────────────────────────────────────────────────────

def assemble_batch(
    rows: Sequence[Dict[str, object]],
) -> list[FeatureVector]:
    """
    Assemble multiple feature vectors from pre-computed signal dicts.

    Each dict in *rows* must contain keys:
        drift, preamble_score, vel_penalty, amount_risk, amount_zscore,
        off_hours, spend_pct + metadata fields.

    This is useful when building vectors from DataFrame columns rather than
    from live engine calls.
    """
    vectors = []
    for row in rows:
        vec = FeatureVector(
            drift             = float(row.get("drift", 0.0)),
            preamble_score    = float(row.get("preamble_score", 0.0)),
            vel_penalty       = float(row.get("vel_penalty", 1.0)),
            amount_risk       = float(row.get("amount_risk", 0.0)),
            amount_zscore     = float(row.get("amount_zscore", 0.0)),
            off_hours         = float(row.get("off_hours", 0.0)),
            spend_pct         = float(row.get("spend_pct", 0.0)),
            raw_amount        = float(row.get("raw_amount", 0.0)),
            raw_purpose       = str(row.get("raw_purpose", "")),
            persona_id        = str(row.get("persona_id", "")),
            preamble_passed   = bool(row.get("preamble_passed", False)),
            preamble_hits     = int(row.get("preamble_hits", 0)),
            preamble_total_events = int(row.get("preamble_total_events", 0)),
            amount_mu         = float(row.get("amount_mu", 0.0)),
            amount_sigma      = float(row.get("amount_sigma", 0.0)),
            tokens_remaining  = float(row.get("tokens_remaining", 0.0)),
            daily_spent       = float(row.get("daily_spent", 0.0)),
            daily_limit       = float(row.get("daily_limit", 0.0)),
        )
        vectors.append(vec)
    return vectors


# ── Private helpers ───────────────────────────────────────────────────────────

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(v, hi))
