"""
scoring/features.py
───────────────────
Features built only from fields PaySim actually records.

Every feature for a row uses that row and rows that came before it in the
file (PaySim writes rows in time order; `step` is the hour). Nothing looks
ahead, so the same code can score a live transaction given its history.

Groups
──────
Balance     Does the payment empty the sender's account? Do the balances on
            either side add up after the payment?
Velocity    How busy is the recipient: payments received in the last 1 and
            24 steps, pesos received in the last 24, time since its last
            payment, and whether it has never been paid before.
            (Sender velocity is not possible: 99.85% of PaySim senders appear
            exactly once.)
Context     Transaction type, amount, hour of day, merchant recipient.

Mule pair (ablation only)
─────────────────────────
`after_same_amount_transfer` marks a CASH_OUT whose previous row is a TRANSFER
of the same amount in the same step. In PaySim every such pair is fraud
(4,075 of 4,075), because that is how the simulator writes fraud, not
because the mule accounts link up (they don't). It is kept out of
MODEL_FEATURES and only used to report how much the headline would inflate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TX_TYPES: list[str] = ["PAYMENT", "CASH_IN", "DEBIT", "TRANSFER", "CASH_OUT"]

MODEL_FEATURES: list[str] = [
    # context
    "type_code",
    "log_amount",
    "hour",
    "is_night",
    "dest_is_merchant",
    # balance
    "empties_account",
    "orig_zero_balance",
    "amount_over_balance",
    "orig_balance_error",
    "dest_balance_error",
    "dest_balances_zero",
    # recipient velocity
    "dest_in_count_1",
    "dest_in_count_24",
    "dest_in_amount_24",
    "dest_prior_count",
    "dest_steps_since_last",
    "dest_is_new",
]

MULE_FEATURE = "after_same_amount_transfer"

# Balance bookkeeping PaySim gets wrong in a pattern that tracks fraud. Real
# ledgers balance, so these are reported with and without (ablation).
BALANCE_ERROR_FEATURES: list[str] = [
    "orig_balance_error", "dest_balance_error", "dest_balances_zero",
]

# Plain-language labels for explanations shown in the UI.
FEATURE_LABELS: dict[str, str] = {
    "type_code":             "Transaction type",
    "log_amount":            "Amount",
    "hour":                  "Hour of day",
    "is_night":              "Made between midnight and 6am",
    "dest_is_merchant":      "Recipient is a merchant",
    "empties_account":       "Empties the sender's account",
    "orig_zero_balance":     "Sender balance was zero",
    "amount_over_balance":   "Amount vs. sender balance",
    "orig_balance_error":    "Sender balances don't add up",
    "dest_balance_error":    "Recipient balances don't add up",
    "dest_balances_zero":    "Recipient balance stays at zero",
    "dest_in_count_1":       "Payments to recipient, last hour",
    "dest_in_count_24":      "Payments to recipient, last 24 hours",
    "dest_in_amount_24":     "Pesos to recipient, last 24 hours",
    "dest_prior_count":      "Earlier payments to recipient",
    "dest_steps_since_last": "Hours since recipient was last paid",
    "dest_is_new":           "First payment to this recipient",
    MULE_FEATURE:            "Cash-out right after same-amount transfer",
}

_KEY_STRIDE = 1_000_000  # > max step + any window, keeps entity keys apart


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the feature table for PaySim rows in file (time) order.

    `df` needs: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
    nameDest, oldbalanceDest, newbalanceDest. The result has the same index,
    MODEL_FEATURES plus MULE_FEATURE, all float32.
    """
    step = df["step"].to_numpy(np.int64)
    amount = df["amount"].to_numpy(np.float64)
    old_o = df["oldbalanceOrg"].to_numpy(np.float64)
    new_o = df["newbalanceOrig"].to_numpy(np.float64)
    old_d = df["oldbalanceDest"].to_numpy(np.float64)
    new_d = df["newbalanceDest"].to_numpy(np.float64)
    tx_type = df["type"].astype(str).to_numpy()
    dest = df["nameDest"].astype(str)

    out: dict[str, np.ndarray] = {}

    # ── context ──────────────────────────────────────────────────────────────
    type_code = pd.Categorical(tx_type, categories=TX_TYPES).codes
    out["type_code"] = type_code.astype(np.float32)
    out["log_amount"] = np.log1p(amount)
    hour = step % 24
    out["hour"] = hour
    out["is_night"] = hour < 6
    out["dest_is_merchant"] = dest.str.startswith("M").to_numpy()

    # ── balance ──────────────────────────────────────────────────────────────
    has_balance = old_o > 0
    out["empties_account"] = has_balance & (amount >= 0.99 * old_o)
    out["orig_zero_balance"] = ~has_balance
    with np.errstate(divide="ignore", invalid="ignore"):
        out["amount_over_balance"] = np.where(has_balance, amount / old_o, np.nan)
    out["orig_balance_error"] = new_o + amount - old_o
    out["dest_balance_error"] = old_d + amount - new_d
    out["dest_balances_zero"] = (old_d == 0) & (new_d == 0)

    # ── recipient velocity (past rows only) ──────────────────────────────────
    dest_code = pd.factorize(dest)[0].astype(np.int64)
    vel = recipient_velocity(dest_code, step, amount)
    out.update(vel)

    # ── mule pair (ablation only) ────────────────────────────────────────────
    prev_type = np.roll(tx_type, 1)
    prev_amount = np.roll(amount, 1)
    prev_step = np.roll(step, 1)
    mule = (tx_type == "CASH_OUT") & (prev_type == "TRANSFER") & \
           (prev_amount == amount) & (prev_step == step)
    if len(mule):
        mule[0] = False
    out[MULE_FEATURE] = mule

    return pd.DataFrame(
        {k: np.asarray(v, dtype=np.float32) for k, v in out.items()},
        index=df.index,
    )[MODEL_FEATURES + [MULE_FEATURE]]


def recipient_velocity(
    entity: np.ndarray, step: np.ndarray, amount: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Per-row history of the recipient, counting only earlier rows.

    "Last w steps" means earlier rows with step in [step - w, step], so rows
    earlier in the same hour count, and the row itself never does.
    Fully vectorised: one stable sort, then binary searches.
    """
    n = len(entity)
    order = np.lexsort((np.arange(n), step, entity))  # entity, step, file order
    e = entity[order]
    s = step[order]
    a = amount[order]
    key = e * _KEY_STRIDE + s
    pos = np.arange(n)
    csum = np.concatenate(([0.0], np.cumsum(a)))

    start = np.searchsorted(key, e * _KEY_STRIDE, side="left")
    left_1 = np.searchsorted(key, key - 1, side="left")
    left_24 = np.searchsorted(key, key - 24, side="left")

    prior = pos - start
    prev_step = np.where(prior > 0, s[np.maximum(pos - 1, 0)], -1)
    since_last = np.where(prior > 0, s - prev_step, np.nan)

    sorted_vals = {
        "dest_in_count_1": pos - left_1,
        "dest_in_count_24": pos - left_24,
        "dest_in_amount_24": csum[pos] - csum[left_24],
        "dest_prior_count": prior,
        "dest_steps_since_last": since_last,
        "dest_is_new": prior == 0,
    }
    result = {}
    for name, vals in sorted_vals.items():
        back = np.empty(n, dtype=np.float64)
        back[order] = vals
        result[name] = back
    return result


def rule_baseline(features: pd.DataFrame) -> np.ndarray:
    """The simple rule to beat: flag a TRANSFER or CASH_OUT that empties the account."""
    t = features["type_code"].to_numpy()
    risky_type = (t == TX_TYPES.index("TRANSFER")) | (t == TX_TYPES.index("CASH_OUT"))
    return (risky_type & (features["empties_account"].to_numpy() == 1)).astype(np.int8)
