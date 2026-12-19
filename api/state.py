"""
api/state.py
────────────
Everything the API serves, loaded once at startup from artifacts/<dataset>/.
Requests only do numpy work on these arrays; no model training, no CSV reads.
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from policy.costs import CostParams
from scoring.datasets import Dataset, get_dataset
from scoring.explain import Explainer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS = ROOT / "artifacts"


class ArtifactsMissing(RuntimeError):
    pass


@dataclass
class ModelScores:
    test: np.ndarray        # calibrated P(fraud), test period
    cal: np.ndarray | None  # calibrated P(fraud), calibration period


class State:
    def __init__(self, artifacts_root: Path | None = None, dataset: str | None = None):
        root = Path(artifacts_root or os.environ.get("SAVE_ARTIFACTS_DIR", DEFAULT_ARTIFACTS))
        name = dataset or os.environ.get("SAVE_DATASET", "creditcard")
        self.dir = root / name
        if not (self.dir / "manifest.json").exists():
            raise ArtifactsMissing(
                f"No artifacts in {self.dir}. Build them first:\n"
                f"    python -m scoring.build_artifacts --dataset {name}")

        self.dataset: Dataset = get_dataset(name)
        self.manifest = self._json("manifest.json")
        self.metrics = self._json("metrics.json")
        self.curves = self._json("curves.json")
        self.policy_default = self._json("policy_default.json")
        self.shap_global = self._json("shap_global.json")
        self.cost_defaults = CostParams(**{k: v for k, v in self.manifest["cost_defaults"].items()
                                           if k != "block_cost"})

        with open(self.dir / "models.pkl", "rb") as f:
            self.models = pickle.load(f)

        s = np.load(self.dir / "test_scores.npz")
        self.row_id = s["row_id"]
        self.time = s["time"]
        self.amount = s["amount"]
        self.y = s["y"].astype(np.int8)
        c = np.load(self.dir / "cal_scores.npz")
        self.cal_y = c["y"].astype(np.int8)
        self.cal_amount = c["amount"]
        self.scores: dict[str, ModelScores] = {}
        for key in s.files:
            if key.startswith("p_"):
                name_ = key[2:]
                self.scores[name_] = ModelScores(
                    test=s[key], cal=c[key] if key in c.files else None)

        f = np.load(self.dir / "test_features.npz", allow_pickle=False)
        self.features = pd.DataFrame(f["values"], columns=[str(x) for x in f["columns"]])
        with gzip.open(self.dir / "test_transactions.csv.gz", "rt", encoding="utf-8") as fh:
            self.raw = pd.read_csv(fh)

        self.position = {int(r): i for i, r in enumerate(self.row_id)}
        self.explainer = Explainer(self.models["lgbm"].estimator, self.dataset.features,
                                   self.dataset.labels, self.dataset.currency_symbol)

    def _json(self, name: str):
        return json.loads((self.dir / name).read_text(encoding="utf-8"))

    # models usable by the policy endpoints: both periods scored
    @property
    def policy_models(self) -> list[str]:
        return [k for k, v in self.scores.items() if v.cal is not None]
