"""
data/paysim_loader.py
─────────────────────
Responsible for one thing: turning the raw PaySim CSV into a clean,
typed DataFrame with three segmentation keys ready for downstream use.

Segmentation keys
─────────────────
  tx_type      — categorical: PAYMENT | CASH_IN | CASH_OUT | TRANSFER | DEBIT
  amount_band  — ordinal:     micro | low | mid | high | whale
  time_bucket  — ordinal:     night | morning | afternoon | evening

Usage
─────
    from data.paysim_loader import load_paysim

    df = load_paysim()                        # full dataset
    df = load_paysim(nrows=500_000)           # fast dev sample
    df = load_paysim(fraud_only=True)         # fraud rows only
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
_HERE    = Path(__file__).resolve().parent
CSV_PATH = _HERE / "PS_20174392719_1491204439457_log.csv"

# ── Column dtypes for read_csv ────────────────────────────────────────────────
# Explicit dtypes prevent pandas from guessing wrong types on the 6 M row file
# and cut memory usage by ~30 %.
_DTYPE_MAP: dict = {
    "step":             "int32",
    "type":             "category",
    "amount":           "float32",
    "nameOrig":         "string",
    "oldbalanceOrg":    "float32",
    "newbalanceOrig":   "float32",
    "nameDest":         "string",
    "oldbalanceDest":   "float32",
    "newbalanceDest":   "float32",
    "isFraud":          "int8",
    "isFlaggedFraud":   "int8",
}

# ── Amount-band cut-points (PHP-equivalent, but PaySim uses USD-like units) ──
# Bands are defined in absolute currency units to stay interpretable.
#   micro   : amount <    500
#   low     :    500 ≤ amount <   5 000
#   mid     :  5 000 ≤ amount <  50 000
#   high    : 50 000 ≤ amount < 500 000
#   whale   : amount ≥ 500 000
_AMOUNT_BINS   = [0, 500, 5_000, 50_000, 500_000, float("inf")]
_AMOUNT_LABELS = ["micro", "low", "mid", "high", "whale"]

# ── Time-bucket cut-points (PaySim `step` = hours since simulation start) ────
# We map step → hour-of-day (step % 24) then bucket:
#   night     :  0 ≤ h <  6
#   morning   :  6 ≤ h < 12
#   afternoon : 12 ≤ h < 18
#   evening   : 18 ≤ h < 24
_TIME_BINS   = [-1, 5, 11, 17, 23]
_TIME_LABELS = ["night", "morning", "afternoon", "evening"]


# ── Public API ────────────────────────────────────────────────────────────────

def load_paysim(
    csv_path: Path = CSV_PATH,
    nrows: Optional[int] = None,
    fraud_only: bool = False,
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Read the PaySim CSV, cast to efficient types, and attach the three
    segmentation keys.

    Parameters
    ----------
    csv_path   : Path to the CSV file (defaults to data/PS_…_log.csv).
    nrows      : If set, read only the first *nrows* rows (great for dev).
    fraud_only : If True, return only rows where isFraud == 1.
    columns    : Subset of raw columns to keep. Segmentation keys are always
                 added. Pass None to keep everything.

    Returns
    -------
    pd.DataFrame with all original columns (or *columns* subset) plus:
        tx_type     (category)
        amount_band (CategoricalDtype, ordered)
        time_bucket (CategoricalDtype, ordered)
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"PaySim CSV not found at {csv_path}.\n"
            "Download it from https://www.kaggle.com/datasets/ealaxi/paysim1 "
            "and place it in the data/ directory."
        )

    # ── 1. Read ───────────────────────────────────────────────────────────────
    usecols = _resolve_usecols(columns)
    df = pd.read_csv(
        csv_path,
        dtype=_DTYPE_MAP,
        usecols=usecols,
        nrows=nrows,
        low_memory=False,
    )

    # ── 2. Cast / clean ───────────────────────────────────────────────────────
    df = _cast_columns(df)

    # ── 3. Optional filter ────────────────────────────────────────────────────
    if fraud_only:
        df = df[df["isFraud"] == 1].reset_index(drop=True)

    # ── 4. Segmentation keys ──────────────────────────────────────────────────
    df = _add_tx_type(df)
    df = _add_amount_band(df)
    df = _add_time_bucket(df)

    return df


# ── Private helpers ───────────────────────────────────────────────────────────

def _resolve_usecols(columns: Optional[list[str]]) -> Optional[list[str]]:
    """
    Ensure mandatory columns are always loaded even when the caller asks for
    a subset — segmentation keys depend on 'type', 'amount', and 'step'.
    """
    if columns is None:
        return None  # read everything
    mandatory = {"step", "type", "amount"}
    return list(mandatory | set(columns))


def _cast_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply any post-read type fixes that can't be expressed in _DTYPE_MAP
    (e.g. columns that appear only in some subsets).
    """
    # Ensure boolean fraud flags are int8 (they already are from dtype map,
    # but if a column subset was read the map entry might have been skipped).
    for col in ("isFraud", "isFlaggedFraud"):
        if col in df.columns and df[col].dtype != "int8":
            df[col] = df[col].astype("int8")

    # Clip negative balances to 0 — a known PaySim data-quality quirk.
    for col in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        if col in df.columns:
            df[col] = df[col].clip(lower=0.0)

    return df


# ── Segmentation key builders ─────────────────────────────────────────────────

def _add_tx_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    KEY 1 — tx_type
    ───────────────
    A clean, ordered categorical copy of the raw `type` column.
    Keeps the original `type` column untouched so downstream code
    that already references it continues to work.

    Valid values: PAYMENT · CASH_IN · CASH_OUT · TRANSFER · DEBIT
    """
    ordered_types = pd.CategoricalDtype(
        categories=["PAYMENT", "CASH_IN", "DEBIT", "TRANSFER", "CASH_OUT"],
        ordered=True,   # ordered by ascending fraud-risk affinity
    )
    df["tx_type"] = df["type"].astype(ordered_types)
    return df


def _add_amount_band(df: pd.DataFrame) -> pd.DataFrame:
    """
    KEY 2 — amount_band
    ───────────────────
    Discretises the continuous `amount` column into five ordered bands.

        micro   < 500
        low     500 – 4 999
        mid     5 000 – 49 999
        high    50 000 – 499 999
        whale   ≥ 500 000

    Stored as an ordered CategoricalDtype so comparisons like
    `df.amount_band >= "mid"` work correctly.
    """
    band_dtype = pd.CategoricalDtype(categories=_AMOUNT_LABELS, ordered=True)
    df["amount_band"] = pd.cut(
        df["amount"],
        bins=_AMOUNT_BINS,
        labels=_AMOUNT_LABELS,
        right=False,        # intervals are [left, right)
        include_lowest=True,
    ).astype(band_dtype)
    return df


def _add_time_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """
    KEY 3 — time_bucket
    ───────────────────
    Maps the simulation `step` (= absolute hour counter) to the hour-of-day
    (step % 24), then buckets into four named periods.

        night      00:00 – 05:59
        morning    06:00 – 11:59
        afternoon  12:00 – 17:59
        evening    18:00 – 23:59

    Stored as an ordered CategoricalDtype.
    """
    bucket_dtype = pd.CategoricalDtype(categories=_TIME_LABELS, ordered=True)
    hour_of_day = df["step"].astype("int32") % 24
    df["time_bucket"] = pd.cut(
        hour_of_day,
        bins=_TIME_BINS,
        labels=_TIME_LABELS,
        right=True,         # intervals are (left, right]
    ).astype(bucket_dtype)
    return df
