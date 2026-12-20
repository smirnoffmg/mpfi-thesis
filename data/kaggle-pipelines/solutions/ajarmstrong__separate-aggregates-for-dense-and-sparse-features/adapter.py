"""CES adapter: Kaggle kernel ajarmstrong/separate-aggregates-for-dense-and-sparse-features (E70).

santander-value-prediction-challenge: the value of a customer's transaction, scored by
RMSLE. The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of the .ipynb.

  features — the author's aggregates (cells 5–12): ID dropped, values rounded to 32
             decimals (cell 6); columns split by their share of zeros in the rows the
             model is trained on — dense below 0.70, sparse from 0.70 up (cell 8, fitted
             on the training part); zeros as gaps (cell 9); per row and per cluster, the
             count of non-zero values, sum, var, median, mean, std, max, min, skew and
             kurtosis, sparse cluster first (cell 10); every original column dropped, so
             the model sees these twenty only (cell 12).
  model    — XGBoost (xgb.train, reg:linear, eta 0.001, max_depth 6, subsample 0.6,
             colsample_bytree 0.6, alpha 0.001, random_state 42, up to 20000 rounds,
             stopping after 100 on RMSE of the validation set; cell 15) on log1p of the
             target (cell 4), trained on 80 % of the rows it is given and stopped on the
             other 20 % (train_test_split, random_state 40; cell 16); predictions are
             expm1 of the best iteration (cell 15).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`best_ntree_limit` and `ntree_limit` are gone from xgboost 2+, the prediction takes
`iteration_range=(0, best_iteration + 1)`, the same trees; `reg:linear` and `silent` are
passed as the author wrote them.

The model seed moves XGBoost's random_state (the author's 42); the validation split keeps
the author's random_state 40, as the stopping split of the accepted adapters does.

Not carried over: imports of RandomForestRegressor, MinMaxScaler, joblib and lightgbm
(never used; cell 1), the look at the frame (cell 13), the submission file (cells 19–20).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE of the predicted values, predictions are the values.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ajarmstrong/separate-aggregates-for-dense-and-sparse-features"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "subsample")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
STATS = ("count_not0", "sum", "var", "median", "mean", "std", "max", "min", "skew", "kurtosis")


class ClusterAggregates(BaseEstimator, TransformerMixin):
    """Cells 5–12: twenty row statistics over the dense and the sparse columns."""

    def __init__(self, zero_share: float = 0.70, decimals: int = 32) -> None:
        self.zero_share = zero_share
        self.decimals = decimals

    def _values(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=["ID"], errors="ignore").round(self.decimals)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ClusterAggregates":
        values = self._values(X)
        zeros = pd.Series((values.values == 0).mean(axis=0), index=values.columns)
        self.clusters_ = {
            "low": zeros.index[zeros >= self.zero_share].tolist(),
            "high": zeros.index[zeros < self.zero_share].tolist(),
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        values = self._values(X).replace({0: np.nan})
        out = {}
        for key, columns in self.clusters_.items():
            part = values[columns]
            for stat in STATS:
                method = "count" if stat == "count_not0" else stat
                out[f"{stat}_{key}"] = getattr(part, method)(axis=1)
        return pd.DataFrame(out, index=X.index)


PARAMS = {
    "objective": "reg:linear", "eval_metric": "rmse", "eta": 0.001, "colsample_bytree": 0.6,
    "alpha": 0.001, "silent": True,
}


class EarlyStoppedXGB(RegressorMixin, BaseEstimator):
    """Cells 4, 15–16: xgb.train on log1p of the target, stopped on a 20 % split."""

    def __init__(self, num_boost_round: int = 20000, stopping_rounds: int = 100,
                 valid_seed: int = 40, random_state: int = 42, max_depth: int = 6,
                 subsample: float = 0.6) -> None:
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.max_depth = max_depth
        self.subsample = subsample

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        dev_X, val_X, dev_y, val_y = train_test_split(
            X, np.log1p(np.asarray(y, dtype=float)), test_size=0.2, random_state=self.valid_seed
        )
        params = {**PARAMS, "max_depth": self.max_depth, "subsample": self.subsample,
                  "random_state": self.random_state, "nthread": N_JOBS}
        tr_data = xgb.DMatrix(dev_X, dev_y)
        va_data = xgb.DMatrix(val_X, val_y)
        self.booster_ = xgb.train(params, tr_data, self.num_boost_round,
                                  [(tr_data, "train"), (va_data, "valid")], maximize=False,
                                  early_stopping_rounds=self.stopping_rounds, verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        best = self.booster_.best_iteration + 1
        return np.expm1(self.booster_.predict(xgb.DMatrix(X), iteration_range=(0, best)))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", ClusterAggregates()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
