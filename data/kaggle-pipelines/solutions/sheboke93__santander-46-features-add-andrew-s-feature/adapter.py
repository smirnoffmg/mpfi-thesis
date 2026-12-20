"""CES adapter: Kaggle kernel sheboke93/santander-46-features-add-andrew-s-feature (E70).

santander-value-prediction-challenge: the value of a customer's transaction, scored by
RMSLE. The author's script re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of original/santander-46-features-add-andrew-s-feature.py.

  stats    — add_statistics (lines 40–65): the training part's columns split by their
             share of zeros on the training part (< 0.70 "high", >= 0.70 "low"); zeros
             become NaN in every column; per row and per group of columns the count of
             non-missing values, sum, var, median, mean, std, max, min, skew and kurtosis.
             Fitted on the training part only, as the author fits on train only; the
             holdout gets the same column groups and its own row statistics.
  model    — fit_predict (lines 68–122): the 40 hand-picked columns of
             get_selected_features (lines 19–29) and the 20 row statistics; one LightGBM
             Dataset on log1p(target), constructed once and sliced by a 5-fold KFold
             (shuffle, random_state 1, kept fixed as the author fixed it); per fold
             lgb.train with the author's parameters (lines 84–99), up to 10000 rounds,
             stopping after 100 without RMSE gain on the fold; the holdout prediction is
             the mean over the five folds at each fold's best iteration, expm1'd (line 147).

The author's LightGBM seed 3 is the run's model seed; KFold random_state 1 stays fixed.
subsample without bagging_freq draws no bags in LightGBM 4.7 (in the author's version too,
unverified: bagging_freq defaults to 0).
Not transferred: printing the LightGBM version and the fold and out-of-fold RMSE (lines
16, 113, 116–120; the out-of-fold predictions feed nothing but those prints), the
submission file (line 148). Dropped for the model: ID (line 131), as the author does.

Behaviour on today's libraries (20.10/7): early stopping and evaluation logging are
LightGBM 4 callbacks instead of lgb.train arguments.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, predictions are the expm1'd values the author submits.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sheboke93/santander-46-features-add-andrew-s-feature"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

SELECTED = [
    'f190486d6', 'c47340d97', 'eeb9cd3aa', '66ace2992', 'e176a204a',
    '491b9ee45', '1db387535', 'c5a231d81', '0572565c2', '024c577b9',
    '15ace8c9f', '23310aa6f', '9fd594eec', '58e2e02e6', '91f701ba2',
    'adb64ff71', '2ec5b290f', '703885424', '26fc93eb7', '6619d81fc',
    '0ff32eb98', '70feb1494', '58e056e12', '1931ccfdd', '1702b5bf0',
    '58232a6fb', '963a49cdc', 'fc99f9426', '241f0f867', '5c6487af1',
    '62e59a501', 'f74e8f13d', 'fb49e4212', '190db8488', '324921c7b',
    'b43a7cfd5', '9306da53f', 'd6bb78916', 'fb0f5dbfe', '6eef030c1'
]
STATS = ("count_not0", "sum", "var", "median", "mean", "std", "max", "min", "skew", "kurtosis")


class RowStatistics(BaseEstimator, TransformerMixin):
    """Lines 40–65: zero-share column groups from the training part, row statistics per group."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "RowStatistics":
        X = X.drop(columns=[ID], errors="ignore")
        zero_share = (X.values == 0).mean(axis=0)
        self.clusters_ = {
            "low": X.columns[zero_share >= 0.70].to_numpy(),
            "high": X.columns[zero_share < 0.70].to_numpy(),
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=[ID], errors="ignore").replace({0: np.nan})
        for key, columns in self.clusters_.items():
            group = df[columns]
            df["count_not0_" + key] = group.count(axis=1)
            df["sum_" + key] = group.sum(axis=1)
            df["var_" + key] = group.var(axis=1)
            df["median_" + key] = group.median(axis=1)
            df["mean_" + key] = group.mean(axis=1)
            df["std_" + key] = group.std(axis=1)
            df["max_" + key] = group.max(axis=1)
            df["min_" + key] = group.min(axis=1)
            df["skew_" + key] = group.skew(axis=1)
            df["kurtosis_" + key] = group.kurtosis(axis=1)
        features = SELECTED + [s + "_" + key for key in self.clusters_ for s in STATS]
        return df[features]


class KFoldLightGBM(RegressorMixin, BaseEstimator):
    """Lines 68–122: one LightGBM per fold on log1p(target), the holdout as the folds' mean."""

    def __init__(self, n_splits: int = 5, fold_seed: int = 1, random_state: int = 0,
                 num_leaves: int = 60, learning_rate: float = 0.05) -> None:
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate

    def _params(self) -> dict[str, Any]:
        return {
            'objective': 'regression',
            'num_leaves': self.num_leaves,
            'subsample': 0.6143,
            'colsample_bytree': 0.6453,
            'min_split_gain': np.power(10, -2.5988),
            'reg_alpha': np.power(10, -2.2887),
            'reg_lambda': np.power(10, 1.7570),
            'min_child_weight': np.power(10, -0.1477),
            'verbose': -1,
            'seed': self.random_state,
            'boosting_type': 'gbdt',
            'max_depth': -1,
            'learning_rate': self.learning_rate,
            'metric': 'rmse',
            'num_threads': N_JOBS,
        }

    def fit(self, X: pd.DataFrame, y: Any) -> "KFoldLightGBM":
        folds = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.fold_seed)
        dtrain = lgb.Dataset(data=X, label=np.log1p(np.asarray(y)), free_raw_data=False)
        dtrain.construct()
        self.boosters_ = []
        for trn_idx, val_idx in folds.split(X):
            self.boosters_.append(lgb.train(
                params=self._params(),
                train_set=dtrain.subset(trn_idx),
                valid_sets=dtrain.subset(val_idx),
                num_boost_round=10000,
                callbacks=[lgb.early_stopping(100), lgb.log_evaluation(50)],
            ))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        prediction = np.zeros(len(X))
        for booster in self.boosters_:
            prediction += booster.predict(X) / self.n_splits
        return prediction


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("stats", RowStatistics()), ("model", KFoldLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = np.expm1(pipeline.predict(features.loc[test]))
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
