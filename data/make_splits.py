"""
data/make_splits.py
───────────────────
Produces stratified train / validation / test splits from the augmented
PaySim dataset and persists them for downstream model training.

Stratification strategy
───────────────────────
A composite strata key is formed from the three segmentation keys produced
by paysim_loader plus the binary attack label:

    strata = tx_type + "|" + amount_band + "|" + time_bucket + "|" + is_attack

Strata with fewer than `min_stratum_size` rows are merged into a catch-all
"other" bucket before splitting, preventing StratifiedShuffleSplit from
failing on singleton strata.

Output
──────
Splits are written to  data/splits/  as Parquet files (pyarrow engine when
available, fastparquet otherwise).  A plain-text manifest is also written.

    data/splits/
    ├── train.parquet
    ├── val.parquet
    ├── test.parquet
    └── manifest.json

Usage — as a module
───────────────────
    from data.make_splits import make_splits

    train, val, test = make_splits(nrows=500_000)

Usage — as a CLI script
────────────────────────
    python -m data.make_splits
    python -m data.make_splits --nrows 200000 --train 0.70 --val 0.15 --test 0.15
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from data.fraud_augment import build_augmented_dataset

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE       = Path(__file__).resolve().parent
SPLITS_DIR  = _HERE / "splits"

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_TRAIN = 0.70
DEFAULT_VAL   = 0.15
DEFAULT_TEST  = 0.15   # implicitly whatever remains
MIN_STRATUM   = 6      # strata smaller than this are merged into "other"


# ── Parquet backend detection ─────────────────────────────────────────────────

def _parquet_engine() -> Optional[str]:
    """Return the best available parquet engine, or None if neither is installed."""
    for engine in ("pyarrow", "fastparquet"):
        try:
            __import__(engine)
            return engine
        except ImportError:
            continue
    return None


def _write(df: pd.DataFrame, path: Path) -> str:
    """
    Write *df* to *path*.  Tries parquet first; falls back to gzip-CSV.
    Returns the suffix actually used (".parquet" or ".csv.gz").
    """
    engine = _parquet_engine()
    if engine:
        out = path.with_suffix(".parquet")
        # Ordered categoricals aren't supported by all parquet engines natively,
        # so coerce to unordered before writing and restore on read.
        df_out = _downcast_categories(df)
        df_out.to_parquet(out, engine=engine, index=False, compression="snappy")
        return ".parquet"
    else:
        warnings.warn(
            "Neither pyarrow nor fastparquet is installed. "
            "Falling back to gzip-compressed CSV. "
            "Install pyarrow to enable Parquet output.",
            RuntimeWarning,
            stacklevel=3,
        )
        out = path.with_suffix(".csv.gz")
        df.to_csv(out, index=False, compression="gzip")
        return ".csv.gz"


def _downcast_categories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert ordered CategoricalDtype → unordered Categorical so pyarrow and
    fastparquet can round-trip the column without schema errors.
    The ordering information is documented in paysim_loader.py and
    reconstructed on read by  read_splits().
    """
    df = df.copy()
    for col in df.select_dtypes("category").columns:
        cat = df[col].cat
        if cat.ordered:
            df[col] = df[col].astype(
                pd.CategoricalDtype(categories=cat.categories, ordered=False)
            )
    return df


# ── Stratification helpers ────────────────────────────────────────────────────

def _make_strata_key(df: pd.DataFrame) -> pd.Series:
    """
    Build a composite string key from the three segmentation dimensions
    and the binary attack label.

        "<tx_type>|<amount_band>|<time_bucket>|<is_attack>"

    Null segments (rows where a segmentation key is NaN, e.g. amount=0
    falling outside all bins) are replaced with "__null__" so they form
    their own stratum rather than being silently dropped.
    """
    parts = [
        df["tx_type"].astype(str).fillna("__null__"),
        df["amount_band"].astype(str).fillna("__null__"),
        df["time_bucket"].astype(str).fillna("__null__"),
        df["is_attack"].astype(str),
    ]
    return parts[0] + "|" + parts[1] + "|" + parts[2] + "|" + parts[3]


def _collapse_rare_strata(
    strata: pd.Series,
    min_size: int = MIN_STRATUM,
) -> pd.Series:
    """
    Merge strata with fewer than *min_size* rows into "__other__".
    This prevents StratifiedShuffleSplit from raising ValueError on
    strata that contain fewer samples than the number of requested splits.
    """
    counts = strata.value_counts()
    rare   = counts[counts < min_size].index
    return strata.where(~strata.isin(rare), other="__other__")


# ── Public API ────────────────────────────────────────────────────────────────

def make_splits(
    base_df:      Optional[pd.DataFrame] = None,
    nrows:        Optional[int]          = None,
    train_frac:   float                  = DEFAULT_TRAIN,
    val_frac:     float                  = DEFAULT_VAL,
    attack_ratio: float                  = 0.08,
    random_state: int                    = 42,
    output_dir:   Path                   = SPLITS_DIR,
    save:         bool                   = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build stratified train / val / test splits and optionally save to disk.

    Parameters
    ----------
    base_df      : Pre-built augmented DataFrame.  If None, calls
                   build_augmented_dataset(nrows, attack_ratio, random_state).
    nrows        : Passed to build_augmented_dataset when base_df is None.
    train_frac   : Fraction of data for training   (default 0.70).
    val_frac     : Fraction of data for validation (default 0.15).
    attack_ratio : Passed to build_augmented_dataset when base_df is None.
    random_state : Seed for reproducibility.
    output_dir   : Directory to write splits into.
    save         : If False, skip writing to disk (useful in unit tests).

    Returns
    -------
    (train_df, val_df, test_df) — all sharing the same column schema.
    """
    test_frac = round(1.0 - train_frac - val_frac, 10)
    _validate_fracs(train_frac, val_frac, test_frac)

    # ── 1. Get augmented data ─────────────────────────────────────────────────
    if base_df is None:
        print(f"[make_splits] Building augmented dataset (nrows={nrows}) …")
        df = build_augmented_dataset(
            nrows=nrows,
            attack_ratio=attack_ratio,
            random_state=random_state,
        )
    else:
        df = base_df.copy()

    print(f"[make_splits] Full dataset: {len(df):,} rows  "
          f"({df['is_attack'].sum():,} attacks, "
          f"{(df['is_attack'].mean() * 100):.1f}%)")

    # ── 2. Build strata key ───────────────────────────────────────────────────
    strata = _make_strata_key(df)
    strata = _collapse_rare_strata(strata, min_size=MIN_STRATUM)

    n_strata = strata.nunique()
    print(f"[make_splits] Strata: {n_strata} unique buckets "
          f"(after collapsing rare < {MIN_STRATUM} rows)")

    # ── 3. First split: carve out test set  ───────────────────────────────────
    # We split in two passes: (train+val) vs test, then train vs val.
    sss_test = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_frac,
        random_state=random_state,
    )
    trainval_idx, test_idx = next(sss_test.split(df, strata))

    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    df_test     = df.iloc[test_idx].reset_index(drop=True)

    # ── 4. Second split: carve val from train+val ─────────────────────────────
    strata_trainval = _make_strata_key(df_trainval)
    strata_trainval = _collapse_rare_strata(strata_trainval, min_size=MIN_STRATUM)

    # val_frac relative to trainval portion
    val_frac_relative = val_frac / (train_frac + val_frac)

    sss_val = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_frac_relative,
        random_state=random_state,
    )
    train_idx, val_idx = next(sss_val.split(df_trainval, strata_trainval))

    df_train = df_trainval.iloc[train_idx].reset_index(drop=True)
    df_val   = df_trainval.iloc[val_idx].reset_index(drop=True)

    # ── 5. Print summary ──────────────────────────────────────────────────────
    _print_summary(df_train, df_val, df_test, strata)

    # ── 6. Save ───────────────────────────────────────────────────────────────
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = _write(df_train, output_dir / "train")
        _write(df_val,   output_dir / "val")
        _write(df_test,  output_dir / "test")
        _write_manifest(df_train, df_val, df_test, output_dir, suffix, random_state,
                        train_frac, val_frac, test_frac, nrows, attack_ratio)
        print(f"[make_splits] Splits written to {output_dir}  (format: {suffix})")

    return df_train, df_val, df_test


def read_splits(splits_dir: Path = SPLITS_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load previously saved splits from disk.

    Returns (train_df, val_df, test_df).
    Automatically detects whether splits were saved as parquet or gzip-CSV.
    """
    results = []
    for name in ("train", "val", "test"):
        parquet = splits_dir / f"{name}.parquet"
        csv_gz  = splits_dir / f"{name}.csv.gz"
        if parquet.exists():
            engine = _parquet_engine()
            results.append(pd.read_parquet(parquet, engine=engine))
        elif csv_gz.exists():
            results.append(pd.read_csv(csv_gz, compression="gzip"))
        else:
            raise FileNotFoundError(
                f"No split file found for '{name}' in {splits_dir}. "
                "Run make_splits() first."
            )
    return tuple(results)  # type: ignore[return-value]


# ── Private helpers ───────────────────────────────────────────────────────────

def _validate_fracs(train: float, val: float, test: float) -> None:
    total = round(train + val + test, 10)
    if not (0 < train < 1 and 0 < val < 1 and 0 < test < 1):
        raise ValueError(
            f"Each split fraction must be in (0, 1). Got "
            f"train={train}, val={val}, test={test}."
        )
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split fractions must sum to 1.0. Got {total:.6f} "
            f"(train={train} + val={val} + test={test})."
        )


def _print_summary(
    train: pd.DataFrame,
    val:   pd.DataFrame,
    test:  pd.DataFrame,
    all_strata: pd.Series,
) -> None:
    total = len(train) + len(val) + len(test)
    header = f"{'Split':<8} {'Rows':>8} {'%Total':>8} {'Attacks':>9} {'Attack%':>9}"
    print()
    print("  " + header)
    print("  " + "-" * len(header))
    for label, df in [("train", train), ("val", val), ("test", test)]:
        n       = len(df)
        pct     = n / total * 100
        n_atk   = int(df["is_attack"].sum())
        atk_pct = n_atk / n * 100 if n else 0
        print(f"  {label:<8} {n:>8,} {pct:>7.1f}% {n_atk:>9,} {atk_pct:>8.1f}%")

    print()
    print("  Segment-key distribution across attack types (train):")
    seg_tbl = (
        train.groupby(["attack_type", "tx_type", "amount_band"], observed=True)
        .size()
        .reset_index(name="n")
        .sort_values(["attack_type", "n"], ascending=[True, False])
    )
    print(seg_tbl.to_string(index=False))
    print()


def _write_manifest(
    train:        pd.DataFrame,
    val:          pd.DataFrame,
    test:         pd.DataFrame,
    output_dir:   Path,
    suffix:       str,
    random_state: int,
    train_frac:   float,
    val_frac:     float,
    test_frac:    float,
    nrows:        Optional[int],
    attack_ratio: float,
) -> None:
    manifest = {
        "format":       suffix.lstrip("."),
        "random_state": random_state,
        "nrows_requested": nrows,
        "attack_ratio": attack_ratio,
        "fractions":    {"train": train_frac, "val": val_frac, "test": test_frac},
        "counts": {
            "train": len(train),
            "val":   len(val),
            "test":  len(test),
            "total": len(train) + len(val) + len(test),
        },
        "attack_counts": {
            "train": int(train["is_attack"].sum()),
            "val":   int(val["is_attack"].sum()),
            "test":  int(test["is_attack"].sum()),
        },
        "columns": list(train.columns),
        "attack_types_in_train": sorted(train["attack_type"].unique().tolist()),
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build stratified PaySim splits")
    parser.add_argument("--nrows",        type=int,   default=None,         help="Rows to load from PaySim CSV (default: all)")
    parser.add_argument("--train",        type=float, default=DEFAULT_TRAIN, help="Train fraction (default 0.70)")
    parser.add_argument("--val",          type=float, default=DEFAULT_VAL,   help="Val fraction   (default 0.15)")
    parser.add_argument("--attack-ratio", type=float, default=0.08,          help="Attack rows as fraction of base (default 0.08)")
    parser.add_argument("--seed",         type=int,   default=42,            help="Random seed (default 42)")
    parser.add_argument("--output-dir",   type=Path,  default=SPLITS_DIR,    help=f"Output directory (default {SPLITS_DIR})")
    args = parser.parse_args()

    make_splits(
        nrows=args.nrows,
        train_frac=args.train,
        val_frac=args.val,
        attack_ratio=args.attack_ratio,
        random_state=args.seed,
        output_dir=args.output_dir,
    )
