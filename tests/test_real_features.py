"""Real PaySim features: correct values and no look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scoring.features import MODEL_FEATURES, MULE_FEATURE, build_features, rule_baseline
from scoring.splits import TimeSplit, period_table


def _tx(step, typ, amount, orig, ob_o, nb_o, dest, ob_d=0.0, nb_d=0.0):
    return dict(step=step, type=typ, amount=amount, nameOrig=orig,
                oldbalanceOrg=ob_o, newbalanceOrig=nb_o, nameDest=dest,
                oldbalanceDest=ob_d, newbalanceDest=nb_d)


@pytest.fixture
def rows() -> pd.DataFrame:
    return pd.DataFrame([
        _tx(1, "PAYMENT", 100.0, "C1", 1000, 900, "M1"),
        _tx(1, "TRANSFER", 500.0, "C2", 500, 0, "C9"),          # empties account
        _tx(1, "CASH_OUT", 500.0, "C3", 500, 0, "C8"),          # mule pair
        _tx(2, "TRANSFER", 50.0, "C4", 1000, 950, "C9", 500, 550),
        _tx(30, "TRANSFER", 70.0, "C5", 0, 0, "C9", 550, 620),  # zero balance
    ])


def test_balance_features(rows):
    f = build_features(rows)
    assert f["empties_account"].tolist() == [0, 1, 1, 0, 0]
    assert f["orig_zero_balance"].tolist() == [0, 0, 0, 0, 1]
    assert np.isnan(f["amount_over_balance"].iloc[4])           # kept, not dropped
    assert f["dest_is_merchant"].tolist() == [1, 0, 0, 0, 0]
    assert f["orig_balance_error"].iloc[0] == 0                  # 900 + 100 - 1000
    assert f["dest_balance_error"].iloc[3] == 0                  # 500 + 50 - 550


def test_recipient_velocity(rows):
    f = build_features(rows)
    # C9 is paid at steps 1, 2, 30
    assert f["dest_prior_count"].tolist() == [0, 0, 0, 1, 2]
    assert f["dest_is_new"].tolist() == [1, 1, 1, 0, 0]
    assert f["dest_in_count_1"].iloc[3] == 1                     # step 1 within [1, 2]
    assert f["dest_in_count_24"].iloc[4] == 0                    # steps 1, 2 outside [6, 30]
    assert f["dest_in_amount_24"].iloc[3] == pytest.approx(500)
    assert f["dest_steps_since_last"].iloc[4] == 28
    assert np.isnan(f["dest_steps_since_last"].iloc[1])


def test_same_step_counts_only_earlier_rows():
    df = pd.DataFrame([_tx(5, "TRANSFER", 10.0 * i, f"C{i}", 100, 90, "D") for i in range(1, 4)])
    f = build_features(df)
    assert f["dest_in_count_1"].tolist() == [0, 1, 2]
    assert f["dest_in_amount_24"].tolist() == [0, 10, 30]


def test_no_look_ahead(rows):
    """Adding later rows must not change any earlier row's features."""
    later = pd.DataFrame([_tx(31, "TRANSFER", 999.0, "C7", 999, 0, "C9"),
                          _tx(31, "CASH_OUT", 999.0, "C8", 999, 0, "C9")])
    before = build_features(rows)
    after = build_features(pd.concat([rows, later], ignore_index=True)).iloc[:len(rows)]
    pd.testing.assert_frame_equal(before, after)


def test_mule_pair_is_ablation_only(rows):
    f = build_features(rows)
    assert f[MULE_FEATURE].tolist() == [0, 0, 1, 0, 0]
    assert MULE_FEATURE not in MODEL_FEATURES


def test_rule_baseline(rows):
    assert rule_baseline(build_features(rows)).tolist() == [0, 1, 1, 0, 0]


def test_time_split_is_ordered_and_disjoint():
    step = np.arange(1, 744)
    y = np.zeros_like(step)
    m = TimeSplit(400, 500).masks(step)
    assert (m["train"].astype(int) + m["cal"] + m["test"] == 1).all()
    assert step[m["train"]].max() < step[m["cal"]].min()
    assert step[m["cal"]].max() < step[m["test"]].min()
    table = period_table(step, y, TimeSplit(400, 500))
    assert [r["rows"] for r in table] == [400, 100, 243]
