"""CES adapter: Kaggle kernel ezietsman/simple-python-lightgbm-example (E70, 03.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim next year. The
script's LightGBM model re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of simple-python-lightgbm-example.py.

  features — every column but id and target, as a float matrix in the table's order
             (lines 16–22); columns whose name contains "cat" are LightGBM categorical
             features (line 32).
  model    — LightGBM gbdt, binary, metric AUC, is_unbalance, 31 leaves,
             feature_fraction 0.5, bagging_fraction 0.5 every 20 iterations, lr 0.05,
             up to 5000 rounds, stopping after 100 without AUC gain on a stratified 20 %
             split (random_state 42) of the rows it is trained on (lines 27–60); the
             prediction uses the best iteration (line 71), as LightGBM does by default.

Seeds: the author sets no LightGBM seed, so LightGBM's defaults draw the bags and
feature subsets (data_random_seed 1, feature_fraction_seed 2, bagging_seed 3,
drop_seed 4, objective_seed 5, extra_seed 6). The model seed is added to each of them:
seed 0 is the author's model. The validation split keeps the author's 42.
LightGBM 4 takes early stopping as a callback, not as an argument of train (20.10/7).
Not carried over: the submission file (lines 65–75).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini as the competition scores it, predictions are labels at the training
part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ezietsman/simple-python-lightgbm-example"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DEFAULT_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                 "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}
PARAMS = {
    "application": "binary", "objective": "binary", "metric": "auc", "is_unbalance": "true",
    "boosting": "gbdt", "feature_fraction": 0.5, "bagging_fraction": 0.5, "bagging_freq": 20,
    "learning_rate": 0.05, "verbose": 0,
}


class EarlyStoppedLightGBM(ClassifierMixin, BaseEstimator):
    """Lines 27–60: lightgbm.train stopping on a stratified 20 % of the rows it is given."""

    def __init__(self, params: dict[str, Any] | None = None, num_boost_round: int = 5000,
                 stopping_rounds: int = 100, valid_seed: int = 42, random_state: int = 0,
                 num_leaves: int = 31, min_child_samples: int = 20) -> None:
        self.params = params
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLightGBM":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        categorical = [c for c, col in enumerate(X.columns) if "cat" in col]
        x_fit, x_valid, y_fit, y_valid = train_test_split(
            np.asarray(X, dtype=float), y, test_size=0.2, random_state=self.valid_seed, stratify=y
        )
        seeds = {k: v + self.random_state for k, v in DEFAULT_SEEDS.items()}
        params = {**(self.params or {}), **seeds, "num_threads": N_JOBS,
                  "num_leaves": self.num_leaves, "min_child_samples": self.min_child_samples}
        fit_set = lightgbm.Dataset(x_fit, label=y_fit, categorical_feature=categorical)
        self.booster_ = lightgbm.train(
            params,
            fit_set,
            valid_sets=lightgbm.Dataset(x_valid, label=y_valid),
            num_boost_round=self.num_boost_round,
            callbacks=[lightgbm.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(np.asarray(X, dtype=float))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", EarlyStoppedLightGBM(dict(PARAMS)))])


def _normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return 2 * float(roc_auc_score(y, p)) - 1


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, "id"])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = _normalized_gini(frame.loc[test, TARGET].to_numpy(), probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
