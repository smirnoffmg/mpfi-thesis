"""CES adapter: Kaggle kernel thoengb/predict-insurance-claims-severity-xgboost (E70, 04.11.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of predict-insurance-claims-severity-xgboost.ipynb.

  filter — training rows with loss above 20000 dropped (cell 15), in `run`, before the
           pipeline; the threshold is the author's, typed after the EDA of cells 12–14
           on the full Kaggle train (04.11 j).
  encode — id is the index, not a feature (cell 3); every string column turned into the
           codes of its own sorted categories, `astype('category').cat.codes`, on
           whatever rows it is given (cells 17 and 39): the training part on its own
           categories, the holdout on its own, as the author codes train and test apart.
  scale  — StandardScaler fitted on the training rows and applied to them only
           (cell 18). The author never scales the test rows (cells 39–41 hand the raw
           codes and cont values to the booster), so `transform` passes rows through
           unchanged and only `fit_transform` scales — kept as written.
  model  — xgboost.train on log(loss) (cell 16) with max_depth 9, min_child_weight 7,
           eta 0.05, subsample 1.0, colsample_bytree 0.8, reg:squarederror, eval metric
           MAE (cells 23–24, 31, 34, 36: the values the author typed after the grid
           searches), up to 999 rounds, stopping after 10 without improvement on a 10 %
           split of the training rows with the author's random_state 43 (cells 19, 21,
           38). Predictions exp(p) - 1 (cells 41–42; the target is log, not log1p — kept).

Not carried over: imports and display options (0–2), heads, info and describe (4–11),
the target plot (12), the outlier share (13–14), shapes (20), the mean baseline (22),
the first model and its score (25–26), the cross-validations and grid searches (27–30,
32–33, 35, 37): their results never reach the model, cells 31, 34 and 36 type the
parameters in by hand; the submission file (42).

The author sets no booster seed (xgboost's default 0): library default seed replaced by
the run's model seed (colsample_bytree 0.8 makes it matter). Today's xgboost and pandas
(20.10/7): `select_dtypes(np.object)` is `select_dtypes(object)`, which in pandas 3
still selects the str columns; the booster is the hist tree method of xgboost 3.4.1;
Booster.predict after early stopping is called exactly as the author calls it.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "thoengb/predict-insurance-claims-severity-xgboost"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
LOSS_CAP = 20000

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class OwnCategoryCodes(BaseEstimator, TransformerMixin):
    """Cells 17 and 39: string columns as codes of the categories of the rows given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnCategoryCodes":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=["id"]).copy()
        for column in out.select_dtypes(include=["object", "str"]).columns:
            out[column] = out[column].astype("category").cat.codes
        return out


class TrainOnlyScaler(BaseEstimator, TransformerMixin):
    """Cell 18: the training rows are scaled; the author hands the test rows on unscaled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TrainOnlyScaler":
        self.scaler_ = StandardScaler().fit(X)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> np.ndarray:
        self.fit(X)
        return self.scaler_.transform(X)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(X, dtype=float)


class EarlyStoppedBooster(RegressorMixin, BaseEstimator):
    """Cells 16, 19, 21, 23–24, 31, 34, 36, 38, 40–42."""

    def __init__(self, max_depth: int = 9, min_child_weight: int = 7, eta: float = 0.05,
                 subsample: float = 1.0, colsample_bytree: float = 0.8,
                 num_boost_round: int = 999, early_stopping_rounds: int = 10,
                 valid_size: float = 0.1, valid_seed: int = 43, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.eta = eta
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.valid_size = valid_size
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "EarlyStoppedBooster":
        target = np.log(np.asarray(y, dtype=float))
        X_train, X_val, y_train, y_val = train_test_split(
            np.asarray(X), target, test_size=self.valid_size, random_state=self.valid_seed
        )
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)
        params = {
            "max_depth": self.max_depth, "min_child_weight": self.min_child_weight,
            "eta": self.eta, "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree, "objective": "reg:squarederror",
            "eval_metric": "mae", "nthread": N_JOBS, "seed": self.random_state,
        }
        self.booster_ = xgb.train(
            params, dtrain, num_boost_round=self.num_boost_round, evals=[(dval, "Val")],
            early_stopping_rounds=self.early_stopping_rounds, verbose_eval=False,
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.exp(self.booster_.predict(xgb.DMatrix(np.asarray(X)))) - 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("encode", OwnCategoryCodes()),
        ("scale", TrainOnlyScaler()),
        ("model", EarlyStoppedBooster()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    train = train.loc[train[TARGET] <= LOSS_CAP]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
