"""CES adapter: Kaggle kernel anokas/simple-xgboost-btb-0-27 (E70, 06.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim within a year. The
kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of original/simple-xgboost-btb-0-27.py.

  drop   — `id` and the target leave the features; the other 57 columns go to the model
           as they are, -1 (the competition's missing value) included (l. 16–23).
  model  — one XGBoost booster (binary:logistic, eta 0.02, max_depth 6, subsample 0.9,
           colsample_bytree 0.9; l. 34–41), trained by xgb.train for at most 10000
           rounds with early stopping after 100 rounds on the author's normalized Gini
           (l. 43–62) of a validation fifth of the rows it is given, split off by
           train_test_split with the author's random_state 4242 (l. 26); the watchlist
           holds the training and the validation DMatrix, as the author's (l. 65–69).
           The test prediction is Booster.predict of the returned booster (l. 72).

Seeds: the author sets no booster seed, so xgboost's default seed 0 drew the row and
column samples; here the library default seed is replaced by the run seed (seed 0
replays the author's run). The validation split keeps the author's fixed 4242.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`np.float` → `float` in the Gini (removed in numpy 1.24); the metric is passed as
`custom_metric` (xgboost 3 has no `feval`; it hands the metric probabilities under
binary:logistic, as `feval` did) and the watchlist by keyword; `silent` is not passed,
xgboost 3 ignores it with a warning. Booster.predict uses every tree built (the best
iteration plus the 100 rounds of patience), as the author's call does in xgboost 3.4.1.

Not carried over: printing of shapes and columns (l. 11–14, 27), the submission file and
its print (l. 75–80).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric the
competition's normalized Gini of the probabilities; predictions are labels at the
training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65, 100000 of 595212
rows), cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "anokas/simple-xgboost-btb-0-27"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "subsample")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
PARAMS = {"objective": "binary:logistic", "eta": 0.02, "colsample_bytree": 0.9}


def gini(actual: Any, pred: Any) -> float:
    rows = np.asarray(np.c_[actual, pred, np.arange(len(actual))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -1 * rows[:, 1]))]
    total = rows[:, 0].sum()
    gini_sum = rows[:, 0].cumsum().sum() / total
    gini_sum -= (len(actual) + 1) / 2.0
    return float(gini_sum / len(actual))


def gini_normalized(a: Any, p: Any) -> float:
    return gini(a, p) / gini(a, a)


def gini_xgb(preds: Any, dtrain: xgb.DMatrix) -> list[tuple[str, float]]:
    return [("gini", gini_normalized(dtrain.get_label(), preds))]


class DropId(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropId":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=["id"])


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """l. 26–72: xgb.train stopping on the Gini of a fifth of the rows it is given."""

    def __init__(self, max_depth: int = 6, subsample: float = 0.9, valid_seed: int = 4242,
                 random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.subsample = subsample
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        x_train, x_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.2, random_state=self.valid_seed
        )
        d_train = xgb.DMatrix(x_train, y_train)
        d_valid = xgb.DMatrix(x_valid, y_valid)
        params = {**PARAMS, "max_depth": self.max_depth, "subsample": self.subsample,
                  "seed": self.random_state, "nthread": N_JOBS}
        self.booster_ = xgb.train(
            params, d_train, 10000, evals=[(d_train, "train"), (d_valid, "valid")],
            early_stopping_rounds=100, custom_metric=gini_xgb, maximize=True,
            verbose_eval=False,
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X))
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
    return Pipeline([("drop", DropId()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = gini_normalized(frame.loc[test, TARGET].to_numpy(), probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
