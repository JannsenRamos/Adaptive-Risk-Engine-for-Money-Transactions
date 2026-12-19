"""
data/fraud_augment.py
─────────────────────
Overlays four real-world attack patterns on top of the PaySim base dataset,
producing a single labeled DataFrame that calibration and scoring modules can
consume directly.

Attack patterns
───────────────
  SESSION_HIJACK      — stolen live session token; flash P2P transfer with no
                        prior app navigation.
  CNP                 — card-not-present fraud; unknown device, stolen card
                        details, immediate checkout-style transfer.
  CRED_STUFFING       — bot replaying leaked credential pairs; modest amounts
                        to stay under simple threshold rules, zero preamble.
  ACCOUNT_DRAIN       — rapid-fire sequence of large transfers once a session
                        is compromised; depletes velocity bucket and daily limit.

Output columns (on top of all PaySim columns + segmentation keys)
─────────────────────────────────────────────────────────────────
  attack_type    str       "none" | "session_hijack" | "cnp" |
                           "cred_stuffing" | "account_drain"
  preamble_score float32   0.0–1.0   (0 = legit nav, 1 = flash / bot)
  drift_score    float32   0.0–1.0   (purpose unfamiliarity for persona)
  vel_penalty    float32   1.0–3.0   (token-bucket + off-hours multiplier)
  amount_risk    float32   0.0–1.0   (relative to PaySim 99th-pct cap)
  is_attack      int8      0 or 1

Usage
─────
    from data.fraud_augment import build_augmented_dataset

    df = build_augmented_dataset(nrows=200_000, random_state=42)
    # or use a pre-loaded base:
    from data.paysim_loader import load_paysim
    base = load_paysim(nrows=200_000)
    df   = build_augmented_dataset(base_df=base, random_state=42)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from data.paysim_loader import load_paysim

# ── Constants ─────────────────────────────────────────────────────────────────

# 99th-percentile PaySim fraud amount (used by paysim_loader too)
_AMOUNT_CAP: float = 10_000_000.0

# Attack-type label literals
NONE          = "none"
SESSION_HIJACK = "session_hijack"
CNP           = "cnp"
CRED_STUFFING = "cred_stuffing"
ACCOUNT_DRAIN = "account_drain"

ALL_ATTACK_TYPES = [SESSION_HIJACK, CNP, CRED_STUFFING, ACCOUNT_DRAIN]


# ── Attack profile dataclass ──────────────────────────────────────────────────

@dataclass
class AttackProfile:
    """
    Defines the SAVE-signal fingerprint for a single attack type.
    Each field is a (low, high) range; values are sampled uniformly
    within the range unless override logic applies.

    Fields
    ------
    tx_type_override : if set, forces the PaySim `type` column to this value
                       (e.g. hijacks always become TRANSFER/CASH_OUT).
    step_hours_range : (lo, hi) — attack steps are drawn from night hours to
                       reflect off-hours behaviour.  None = keep original step.
    amount_multiplier: scalar applied to the base row's amount before capping.
    preamble_range   : (lo, hi) for preamble_score.  High = flash / bot.
    drift_range      : (lo, hi) for drift_score.
    vel_range        : (lo, hi) for vel_penalty (1.0 = nominal, 3.0 = max).
    amount_risk_range: (lo, hi) for amount_risk.  Overrides computed value
                       when fraud pattern dominates (e.g. CNP small amounts).
    """
    name: str
    preamble_range:    tuple[float, float]
    drift_range:       tuple[float, float]
    vel_range:         tuple[float, float]
    amount_risk_range: tuple[float, float]
    tx_type_override:  Optional[str]         = None
    step_hours_range:  Optional[tuple[int, int]] = None  # hour-of-day range
    amount_multiplier: float                 = 1.0


# ── Attack profile definitions ────────────────────────────────────────────────

_PROFILES: dict[str, AttackProfile] = {

    SESSION_HIJACK: AttackProfile(
        name              = SESSION_HIJACK,
        # Attacker jumps straight to transfer — zero natural navigation.
        preamble_range    = (0.80, 0.95),
        # P2P / TRANSFER is off-pattern for most personas → high drift.
        drift_range       = (0.65, 0.95),
        # Single large hit; bucket not yet depleted, but off-hours adds penalty.
        vel_range         = (1.4, 2.2),
        # Hijacks usually drain significant % of balance → high amount risk.
        amount_risk_range = (0.55, 0.90),
        tx_type_override  = "TRANSFER",
        # Attackers prefer off-hours: midnight → 5 AM.
        step_hours_range  = (0, 5),
        amount_multiplier = 4.5,
    ),

    CNP: AttackProfile(
        name              = CNP,
        # Unknown device lands directly on checkout → no preamble.
        preamble_range    = (0.82, 0.98),
        # Card-not-present typically targets PAYMENT/CASH_OUT categories
        # that are natural-looking but still off-persona.
        drift_range       = (0.50, 0.85),
        # Single transaction; minimal velocity flag but device is new.
        vel_range         = (1.0, 1.6),
        # Amounts vary widely; attackers probe with moderate amounts first.
        amount_risk_range = (0.30, 0.75),
        tx_type_override  = "CASH_OUT",
        step_hours_range  = None,          # CNP happens any time of day
        amount_multiplier = 2.0,
    ),

    CRED_STUFFING: AttackProfile(
        name              = CRED_STUFFING,
        # Bot — no human navigation whatsoever.
        preamble_range    = (0.88, 0.99),
        # Bots keep amounts low and purposes plausible to avoid detection.
        drift_range       = (0.20, 0.55),
        # Rapid credential cycling → velocity bucket drains fast.
        vel_range         = (1.8, 3.0),
        # Intentionally modest amounts to stay under simple thresholds.
        amount_risk_range = (0.10, 0.45),
        tx_type_override  = "TRANSFER",
        # Bots run round the clock but peak at night to avoid human review.
        step_hours_range  = (1, 6),
        amount_multiplier = 0.6,
    ),

    ACCOUNT_DRAIN: AttackProfile(
        name              = ACCOUNT_DRAIN,
        # Once inside, attacker may have done some navigation; preamble lower.
        preamble_range    = (0.40, 0.75),
        # Large CASH_OUT / TRANSFER is very off-pattern for most personas.
        drift_range       = (0.60, 0.90),
        # Rapid successive transactions → token bucket fully depleted + overage.
        vel_range         = (2.2, 3.0),
        # Maximum possible amounts to drain balance quickly.
        amount_risk_range = (0.75, 1.00),
        tx_type_override  = "CASH_OUT",
        # Drains happen immediately after access, often off-hours.
        step_hours_range  = (0, 4),
        amount_multiplier = 8.0,
    ),
}


# ── Public API ────────────────────────────────────────────────────────────────

def build_augmented_dataset(
    base_df:      Optional[pd.DataFrame] = None,
    nrows:        Optional[int]          = None,
    attack_ratio: float                  = 0.08,
    random_state: int                    = 42,
) -> pd.DataFrame:
    """
    Build a labeled dataset by combining the PaySim base with synthetic
    attack-pattern overlays.

    Parameters
    ----------
    base_df      : Pre-loaded PaySim DataFrame from load_paysim().
                   If None, load_paysim(nrows=nrows) is called internally.
    nrows        : Passed to load_paysim() only when base_df is None.
    attack_ratio : Fraction of total rows to synthesise as attack samples.
                   Each of the four attack types gets attack_ratio / 4 rows.
                   Default 0.08 → 8% attack rows (realistic class imbalance).
    random_state : Seed for reproducibility.

    Returns
    -------
    pd.DataFrame with all PaySim columns, the three segmentation keys, and:
        attack_type    (str)
        preamble_score (float32)
        drift_score    (float32)
        vel_penalty    (float32)
        amount_risk    (float32)
        is_attack      (int8)
    """
    rng = np.random.default_rng(random_state)

    # ── 1. Load / validate base ───────────────────────────────────────────────
    if base_df is None:
        base_df = load_paysim(nrows=nrows)

    base = base_df.copy()
    _validate_base(base)

    # ── 2. Add SAVE signals to the legitimate (non-fraud) base rows ───────────
    base = _add_legitimate_signals(base, rng)
    base["attack_type"] = NONE
    base["is_attack"]   = np.int8(0)

    # ── 3. Synthesise attack rows ─────────────────────────────────────────────
    n_total_attacks = max(1, int(len(base) * attack_ratio))
    n_per_type      = max(1, n_total_attacks // len(ALL_ATTACK_TYPES))

    attack_frames: list[pd.DataFrame] = []
    for attack_name in ALL_ATTACK_TYPES:
        profile = _PROFILES[attack_name]
        synth   = _synthesise_attack(base, profile, n_per_type, rng)
        attack_frames.append(synth)

    attacks = pd.concat(attack_frames, ignore_index=True)

    # ── 4. Combine and shuffle ────────────────────────────────────────────────
    combined = pd.concat([base, attacks], ignore_index=True)
    combined = combined.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # ── 5. Final dtype tidy-up ────────────────────────────────────────────────
    for col in ("preamble_score", "drift_score", "vel_penalty", "amount_risk"):
        combined[col] = combined[col].astype("float32")
    combined["is_attack"] = combined["is_attack"].astype("int8")

    # Re-cast segmentation keys — pd.concat can upcast them to object/string
    # when base and attack frames have subtly different internal representations.
    _TX_TYPE_DTYPE = pd.CategoricalDtype(
        categories=["PAYMENT", "CASH_IN", "DEBIT", "TRANSFER", "CASH_OUT"],
        ordered=True,
    )
    _AMOUNT_BAND_DTYPE = pd.CategoricalDtype(
        categories=["micro", "low", "mid", "high", "whale"], ordered=True
    )
    _TIME_BUCKET_DTYPE = pd.CategoricalDtype(
        categories=["night", "morning", "afternoon", "evening"], ordered=True
    )
    combined["tx_type"]     = combined["tx_type"].astype(_TX_TYPE_DTYPE)
    combined["amount_band"] = combined["amount_band"].astype(_AMOUNT_BAND_DTYPE)
    combined["time_bucket"] = combined["time_bucket"].astype(_TIME_BUCKET_DTYPE)

    return combined


def attack_profile(name: str) -> AttackProfile:
    """Return the AttackProfile for a named attack type (read-only access)."""
    if name not in _PROFILES:
        raise KeyError(f"Unknown attack type '{name}'. Choose from: {ALL_ATTACK_TYPES}")
    return _PROFILES[name]


# ── Private helpers ───────────────────────────────────────────────────────────

def _validate_base(df: pd.DataFrame) -> None:
    """Raise early with a clear message if mandatory columns are missing."""
    required = {"step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "isFraud"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"base_df is missing columns required for augmentation: {missing}. "
            "Ensure it was produced by data.paysim_loader.load_paysim()."
        )


def _add_legitimate_signals(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    Compute SAVE signals for base (non-attack) rows from PaySim columns.

    preamble_score
        Fraud rows (isFraud=1) already carry unusual behaviour → 0.70–0.90.
        Normal rows: 90 % have a proper preamble (0.10), 10 % are flash (0.70).

    drift_score
        Derived from balance-depletion ratio — a proxy for how unexpected the
        purpose is.  Full drain (ratio ≥ 1) → drift 0.75; no drain → 0.05.

    vel_penalty
        Mapped from balance-depletion ratio: 0 → 1.0, full drain → 3.0.

    amount_risk
        amount / _AMOUNT_CAP, clipped to [0, 1].
    """
    n = len(df)

    # preamble_score
    is_fraud_mask = df["isFraud"].values == 1
    preamble = np.where(
        is_fraud_mask,
        rng.uniform(0.70, 0.90, n),
        rng.choice([0.10, 0.70], n, p=[0.90, 0.10]),
    ).astype("float32")

    # bal_depletion ∈ [0, 1]
    old_bal      = df["oldbalanceOrg"].values.astype("float64")
    new_bal      = df["newbalanceOrig"].values.astype("float64")
    depletion    = np.clip((old_bal - new_bal) / np.maximum(old_bal, 1.0), 0.0, 1.0)

    # drift_score: maps depletion linearly from 0.05 (no drain) to 0.75 (full drain)
    drift_score  = (0.05 + depletion * 0.70).astype("float32")

    # vel_penalty: 1.0 (no drain) → 3.0 (full drain)
    vel_penalty  = (1.0 + depletion * 2.0).astype("float32")

    # amount_risk
    amount_risk  = np.clip(
        df["amount"].values.astype("float64") / _AMOUNT_CAP, 0.0, 1.0
    ).astype("float32")

    df = df.copy()
    df["preamble_score"] = preamble
    df["drift_score"]    = drift_score
    df["vel_penalty"]    = vel_penalty
    df["amount_risk"]    = amount_risk

    return df


def _synthesise_attack(
    base:     pd.DataFrame,
    profile:  AttackProfile,
    n:        int,
    rng:      np.random.Generator,
) -> pd.DataFrame:
    """
    Create *n* synthetic attack rows by:
      1. Sampling *n* base rows as structural scaffolding (realistic balances,
         nameOrig, nameDest etc. are inherited rather than fabricated).
      2. Overwriting the columns that define the attack's signal fingerprint.

    This keeps the dataset realistic — attack rows share the same currency,
    account-naming conventions, and balance magnitudes as legit PaySim rows.
    """
    # Sample with replacement so we can always generate n rows
    scaffold = base.sample(n=n, replace=True, random_state=int(rng.integers(0, 2**31))).copy()

    # ── tx_type override ──────────────────────────────────────────────────────
    if profile.tx_type_override:
        scaffold["type"]    = profile.tx_type_override
        scaffold["tx_type"] = profile.tx_type_override

    # ── Amount: scale up/down then recompute amount_band & amount_risk ─────────
    raw_amounts = scaffold["amount"].values.astype("float64") * profile.amount_multiplier
    raw_amounts = np.clip(raw_amounts, 1.0, None)
    scaffold["amount"] = raw_amounts.astype("float32")

    # Recompute amount_risk from the new amounts
    scaffold["amount_risk"] = np.clip(
        rng.uniform(
            profile.amount_risk_range[0],
            profile.amount_risk_range[1],
            n,
        ),
        0.0, 1.0,
    ).astype("float32")

    # Recompute amount_band for the new amounts
    scaffold["amount_band"] = pd.cut(
        scaffold["amount"],
        bins=[0, 500, 5_000, 50_000, 500_000, float("inf")],
        labels=["micro", "low", "mid", "high", "whale"],
        right=False,
        include_lowest=True,
    )

    # ── Step / time_bucket override ───────────────────────────────────────────
    if profile.step_hours_range is not None:
        lo, hi = profile.step_hours_range
        # Keep the day component, replace the hour-of-day with the attack window
        day_base   = (scaffold["step"].values.astype("int32") // 24) * 24
        attack_hour = rng.integers(lo, hi + 1, n)
        scaffold["step"] = (day_base + attack_hour).astype("int32")

        # Recompute time_bucket
        bucket_dtype = pd.CategoricalDtype(
            categories=["night", "morning", "afternoon", "evening"], ordered=True
        )
        scaffold["time_bucket"] = pd.cut(
            attack_hour,
            bins=[-1, 5, 11, 17, 23],
            labels=["night", "morning", "afternoon", "evening"],
            right=True,
        ).astype(bucket_dtype)

    # ── SAVE signal overrides from profile ────────────────────────────────────
    scaffold["preamble_score"] = rng.uniform(
        profile.preamble_range[0], profile.preamble_range[1], n
    ).astype("float32")

    scaffold["drift_score"] = rng.uniform(
        profile.drift_range[0], profile.drift_range[1], n
    ).astype("float32")

    scaffold["vel_penalty"] = rng.uniform(
        profile.vel_range[0], profile.vel_range[1], n
    ).astype("float32")

    # ── Fraud flags ───────────────────────────────────────────────────────────
    scaffold["isFraud"]     = np.int8(1)
    scaffold["attack_type"] = profile.name
    scaffold["is_attack"]   = np.int8(1)

    return scaffold.reset_index(drop=True)
