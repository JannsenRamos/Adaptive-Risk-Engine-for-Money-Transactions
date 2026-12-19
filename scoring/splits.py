"""
scoring/splits.py
─────────────────
Time-based split on PaySim's `step` (hours). No shuffling: the model is fit
on earlier hours, calibrated (and fixed thresholds tuned) on the next block,
and tested on hours it has never seen.

PaySim's fraud rate rises over time (about 0.08% in steps 1-400 vs 0.5-1.5%
later) because legitimate volume falls while fraud stays steady. Precision
on the test period is therefore not comparable to a random split; report
the per-period fraud rate next to every metric.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    train_end: int = 400   # train:       1 .. train_end
    cal_end: int = 500     # calibration: train_end+1 .. cal_end
                           # test:        cal_end+1 .. last step

    def masks(self, step: pd.Series | np.ndarray) -> dict[str, np.ndarray]:
        s = np.asarray(step)
        return {
            "train": s <= self.train_end,
            "cal": (s > self.train_end) & (s <= self.cal_end),
            "test": s > self.cal_end,
        }

    def to_dict(self) -> dict:
        return asdict(self)


def period_table(step: np.ndarray, y: np.ndarray, split: TimeSplit) -> list[dict]:
    """Rows, fraud count and fraud rate for each period."""
    rows = []
    for name, m in split.masks(step).items():
        n = int(m.sum())
        f = int(y[m].sum())
        rows.append({
            "period": name,
            "first_step": int(step[m].min()) if n else None,
            "last_step": int(step[m].max()) if n else None,
            "rows": n,
            "fraud": f,
            "fraud_rate": f / n if n else 0.0,
        })
    return rows
