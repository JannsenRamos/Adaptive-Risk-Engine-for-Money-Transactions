"""
scoring/context.py
──────────────────
ContextRetriever: computes the three context-based risk signals that feed
into the friction scorer.

Signals
───────
  purpose_drift   float [0, 1]
      1 − historical_affinity.  Measures how unexpected this transaction
      category is for the persona.  0 = perfectly normal, 1 = completely
      alien.  Unknown purposes are treated as maximum drift.

  preamble_gate   PreambleResult
      Boolean flag + numeric score from the Human-Preamble Gate (FR2).
      A real user navigates the app (balance check, menu browsing) before
      paying.  A bot or hijacked session jumps straight to the payment step.

  amount_zscore   AmountZScore
      Signed z-score of the transaction amount against the persona's
      historical spend distribution (μ = avg_daily_spend / avg_daily_velocity,
      σ derived from the regularity of the persona's spending pattern).
      Also exposes the clamped [0, 1] risk signal for downstream use.

Design notes
────────────
• All three methods are pure functions of their arguments — no state is
  mutated beyond the constructor.  This makes them safe to call from async
  FastAPI endpoints and easy to unit-test.
• `ContextResult` bundles all three signals so callers only need one call.
• σ is estimated without live transaction history using a Coefficient-of-
  Variation model keyed on `avg_daily_velocity`; it can be overridden by
  adding `spend_std` directly to the persona JSON.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

# ── Constants ─────────────────────────────────────────────────────────────────

# Events that constitute a "human preamble" — natural navigation before tx.
_PREAMBLE_EVENTS: frozenset[str] = frozenset({
    "check_balance",
    "view_history",
    "app_nav",
    "view_profile",
    "browse_offers",
    "open_menu",
})

# Minimum number of session events required to qualify as a full preamble.
_MIN_PREAMBLE_EVENTS: int = 2

# Preamble score constants  (0 = benign, 1 = maximum suspicion)
_SCORE_FULL_PREAMBLE:  float = 0.10   # natural session, human-like navigation
_SCORE_PARTIAL_PREAMBLE: float = 0.40  # some events but below threshold count
_SCORE_NO_PREAMBLE:    float = 0.70   # no passive events at all
_SCORE_FLASH_TX:       float = 0.90   # empty session — zero events

# Z-score clamping bounds: beyond ±N σ we saturate the risk signal.
_ZSCORE_CLAMP: float = 4.0

# Coefficient-of-variation (σ / μ) by velocity tier.
# High-velocity users (e.g. SME) have more predictable per-tx amounts;
# low-velocity users (one tx/day) show higher relative variance.
# These values are calibrated to match PaySim tail behaviour.
_CV_BY_VELOCITY: list[tuple[int, float]] = [
    (1,  0.80),   # ≤ 1 tx/day   → 80 % CV  (e.g. Cautious Adopter)
    (3,  0.60),   # ≤ 3 tx/day   → 60 % CV
    (6,  0.45),   # ≤ 6 tx/day   → 45 % CV
    (10, 0.35),   # ≤ 10 tx/day  → 35 % CV  (SME Owner)
    (999, 0.25),  # > 10 tx/day  → 25 % CV  (high-volume)
]


# ── Result dataclasses ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PreambleResult:
    """
    Output of the Human-Preamble Gate.

    Attributes
    ----------
    passed        : True when the session shows enough natural navigation.
    score         : Friction-ready signal in [0, 1].  Low = benign.
    preamble_hits : How many recognised preamble events were seen.
    total_events  : Total number of events in the session.
    """
    passed:        bool
    score:         float
    preamble_hits: int
    total_events:  int

    @property
    def is_flash_transaction(self) -> bool:
        """True when the session was completely empty (zero events)."""
        return self.total_events == 0


@dataclass(frozen=True)
class AmountZScore:
    """
    Output of the per-persona amount z-score computation.

    Attributes
    ----------
    zscore        : Signed z-score.  Positive = above persona mean.
    risk          : Clamped, normalised signal in [0, 1] for the scorer.
                    0 = at or below mean; 1 = ≥ _ZSCORE_CLAMP σ above mean.
    mu            : Estimated per-transaction mean for this persona (₱).
    sigma         : Estimated per-transaction std-dev for this persona (₱).
    amount        : The raw transaction amount passed in.
    """
    zscore: float
    risk:   float
    mu:     float
    sigma:  float
    amount: float

    @property
    def is_anomalous(self) -> bool:
        """True when the amount is more than 2σ above the persona mean."""
        return self.zscore > 2.0


@dataclass(frozen=True)
class ContextResult:
    """
    Bundles all three context signals from a single `ContextRetriever.evaluate()`
    call.  Use this in the friction scorer so it only interacts with one object.
    """
    drift:    float           # purpose drift   [0, 1]
    preamble: PreambleResult  # preamble gate result
    amount:   AmountZScore    # amount z-score result

    @property
    def preamble_score(self) -> float:
        """Convenience shortcut used by FrictionSlider."""
        return self.preamble.score

    @property
    def amount_risk(self) -> float:
        """Convenience shortcut used by FrictionSlider."""
        return self.amount.risk


# ── Main class ────────────────────────────────────────────────────────────────

class ContextRetriever:
    """
    Computes the three context-based risk signals for a given persona.

    Parameters
    ----------
    persona_data : A single persona dict as loaded from data/personas.json.

    Example
    -------
    >>> import json
    >>> personas = json.load(open("data/personas.json"))
    >>> ctx = ContextRetriever(personas[0])
    >>> result = ctx.evaluate(
    ...     tx_purpose="crypto",
    ...     session_events=["app_nav"],
    ...     amount=15_000.0,
    ... )
    >>> result.drift          # 1.0  — crypto not in student's purpose weights
    >>> result.preamble.passed   # False — only 1 preamble event (need ≥ 2)
    >>> result.amount.risk    # high — ₱15k >> student avg
    """

    def __init__(self, persona_data: Dict) -> None:
        traits = persona_data["behavioral_traits"]

        self._persona_id:   str   = persona_data["persona_id"]
        self._purpose_weights: Dict[str, float] = traits["purpose_weights"]
        self._avg_daily_spend:  float = float(traits.get("avg_daily_spend", 500.0))
        self._avg_daily_vel:    int   = int(traits.get("avg_daily_velocity", 3))

        # Per-transaction mean: spread daily spend evenly across transactions.
        # Floor at 1 to prevent division-by-zero for zero-velocity edge cases.
        self._mu: float = self._avg_daily_spend / max(self._avg_daily_vel, 1)

        # σ: use explicit override from persona JSON if present, else derive.
        if "spend_std" in traits:
            self._sigma = float(traits["spend_std"])
        else:
            cv = self._infer_cv(self._avg_daily_vel)
            self._sigma = max(self._mu * cv, 1.0)   # floor at ₱1

    # ── Public interface ──────────────────────────────────────────────────────

    def evaluate(
        self,
        tx_purpose:    str,
        session_events: Sequence[str],
        amount:        float,
    ) -> ContextResult:
        """
        Compute all three context signals in one call.

        Parameters
        ----------
        tx_purpose     : Category string for this transaction (e.g. "food_bev").
        session_events : Ordered list of app events before the transaction.
        amount         : Transaction amount in local currency (₱).

        Returns
        -------
        ContextResult with .drift, .preamble, .amount populated.
        """
        return ContextResult(
            drift    = self.purpose_drift(tx_purpose),
            preamble = self.preamble_gate(session_events),
            amount   = self.amount_zscore(amount),
        )

    def purpose_drift(self, tx_purpose: str) -> float:
        """
        Purpose Drift = 1 − historical_affinity.

        Measures how unfamiliar this transaction category is for the persona.
        Uses the purpose_weights from the persona JSON as affinity scores.
        Weights are already normalised to [0, 1] per purpose by design.

        Special cases
        ─────────────
        • Unknown purpose (not in weights dict) → drift = 1.0 (maximum).
        • Affinity > 1.0 is clamped to 1.0 defensively.
        • Empty purpose string → drift = 1.0.

        Returns
        ───────
        float in [0.0, 1.0]
        """
        if not tx_purpose:
            return 1.0
        affinity = self._purpose_weights.get(tx_purpose.lower().strip(), 0.0)
        affinity = min(max(float(affinity), 0.0), 1.0)   # defensive clamp
        return round(1.0 - affinity, 4)

    def preamble_gate(self, session_events: Sequence[str]) -> PreambleResult:
        """
        Human-Preamble Gate (FR2).

        A genuine user navigates the app naturally before transacting
        (checks balance, browses history, opens menus).  A bot or hijacked
        session skips directly to payment — a "flash transaction".

        Scoring rules (in priority order)
        ──────────────────────────────────
        1. Empty session (zero events)        → score 0.90  FAIL  [flash tx]
        2. Events but zero preamble hits      → score 0.70  FAIL  [no nav]
        3. Some preamble hits, below threshold → score 0.40  FAIL  [partial]
        4. ≥ _MIN_PREAMBLE_EVENTS preamble hits → score 0.10  PASS

        Parameters
        ----------
        session_events : Ordered sequence of event-name strings for this session.

        Returns
        ───────
        PreambleResult with .passed (bool), .score (float), .preamble_hits (int),
        .total_events (int).
        """
        events = [str(e).lower().strip() for e in (session_events or [])]
        total  = len(events)
        hits   = sum(1 for e in events if e in _PREAMBLE_EVENTS)

        if total == 0:
            return PreambleResult(
                passed=False, score=_SCORE_FLASH_TX,
                preamble_hits=0, total_events=0,
            )

        if hits == 0:
            return PreambleResult(
                passed=False, score=_SCORE_NO_PREAMBLE,
                preamble_hits=0, total_events=total,
            )

        if hits < _MIN_PREAMBLE_EVENTS:
            return PreambleResult(
                passed=False, score=_SCORE_PARTIAL_PREAMBLE,
                preamble_hits=hits, total_events=total,
            )

        return PreambleResult(
            passed=True, score=_SCORE_FULL_PREAMBLE,
            preamble_hits=hits, total_events=total,
        )

    def amount_zscore(self, amount: float) -> AmountZScore:
        """
        Per-persona amount z-score.

        Models the persona's per-transaction spend as a log-normal distribution
        where:
            μ     = avg_daily_spend / avg_daily_velocity   (per-tx mean)
            σ     = μ × CV                                 (std-dev)
            CV    = inferred from velocity tier (high-velocity → lower CV)

        The z-score is computed on the raw amount scale (not log-scale) to keep
        interpretability simple.  Negative scores (amount below mean) are
        retained in the raw z-score but floored to 0.0 in the risk signal.

        z-score → risk mapping
        ──────────────────────
            z ≤ 0          → risk = 0.0   (at or below mean, no signal)
            0 < z < clamp  → risk = z / clamp   (linear ramp)
            z ≥ clamp      → risk = 1.0   (saturated, ≥ 4σ above mean)

        Parameters
        ----------
        amount : Transaction amount in local currency (₱).  Must be ≥ 0.

        Returns
        ───────
        AmountZScore with .zscore (signed), .risk [0,1], .mu, .sigma, .amount.
        """
        amount = max(float(amount), 0.0)
        raw_z  = (amount - self._mu) / self._sigma

        # Risk: only positive excursions matter; saturate at _ZSCORE_CLAMP σ.
        risk = max(raw_z, 0.0) / _ZSCORE_CLAMP
        risk = min(risk, 1.0)

        return AmountZScore(
            zscore = round(raw_z, 4),
            risk   = round(risk, 4),
            mu     = round(self._mu, 2),
            sigma  = round(self._sigma, 2),
            amount = amount,
        )

    # ── Read-only properties ──────────────────────────────────────────────────

    @property
    def persona_id(self) -> str:
        return self._persona_id

    @property
    def mu(self) -> float:
        """Estimated per-transaction spend mean (₱)."""
        return self._mu

    @property
    def sigma(self) -> float:
        """Estimated per-transaction spend std-dev (₱)."""
        return self._sigma

    @property
    def purpose_weights(self) -> Dict[str, float]:
        """Copy of the persona's purpose-weight dict (read-only view)."""
        return dict(self._purpose_weights)

    # ── Private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _infer_cv(avg_daily_velocity: int) -> float:
        """
        Look up coefficient-of-variation from the velocity-tier table.
        Higher velocity → lower CV (more predictable per-tx amounts).
        """
        for threshold, cv in _CV_BY_VELOCITY:
            if avg_daily_velocity <= threshold:
                return cv
        return _CV_BY_VELOCITY[-1][1]   # floor for very-high-velocity


# ── Standalone helper ─────────────────────────────────────────────────────────

def context_signals_from_row(
    retriever:      ContextRetriever,
    tx_purpose:     str,
    session_events: Sequence[str],
    amount:         float,
) -> Dict[str, float]:
    """
    Convenience function that returns a flat dict of scorer-ready signals.
    Useful when building feature vectors for the ML model.

        {
            "drift":          float [0, 1],
            "preamble_score": float [0, 1],
            "amount_risk":    float [0, 1],
            "amount_zscore":  float (signed, unbounded),
        }
    """
    result = retriever.evaluate(tx_purpose, session_events, amount)
    return {
        "drift":          result.drift,
        "preamble_score": result.preamble_score,
        "amount_risk":    result.amount_risk,
        "amount_zscore":  result.amount.zscore,
    }
