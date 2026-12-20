"""CES adapter: Kaggle kernel nafisur/bird-eye-view-of-different-machine-learning-model (E70, 01.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook re-expressed as a scikit-learn Pipeline; the notebook itself is not executed.
Cell numbers are those of the .ipynb.

  ids      — ID is not a feature: `df_train.iloc[:, 2:]` drops ID and target (cell 20).
  constant — columns with one unique value on the training rows are dropped (cells 15–18,
             `nunique() == 1`), fitted on the training part.
  scale    — MinMaxScaler to (0, 1), fitted on every training row before the split
             (cell 27), as the author's.
  model    — the submission (cell 61): the mean of expm1 of four models trained on log1p
             of the target (cell 25), each on the same 80 % of the training rows
             (train_test_split test_size 0.2, random_state 0, cell 29):
             LightGBM `lightgbm.train` with the author's params (cell 35), up to 25000
             rounds stopping after 80 on RMSE of the other 20 % (cell 36), predicting at
             the best iteration (cell 38);
             CatBoostRegressor, 500 iterations, lr 0.1, depth 5, l2_leaf_reg 20,
             Bernoulli subsample 0.6, random_seed 42, overfitting detector Iter/45 on the
             same 20 % with use_best_model (cells 41–42);
             RandomForestRegressor, 100 trees, defaults otherwise (cells 47–48);
             XGBRegressor, max_depth 9, defaults otherwise (cells 53–54).

Seeds: the run's model seed s reaches every model so that s = 0 is the author's run:
CatBoost random_seed 42 + s; LightGBM data_random_seed, feature_fraction_seed and
bagging_seed at their defaults (1, 2, 3) + s (the author sets none; `subsample_for_bin`
200 samples rows for the bins, `feature_fraction` 0.5 draws columns); the forest is
unseeded in the notebook and gets random_state s (decision 01.11 (a)); XGBoost
random_state s (its default is 0; without subsampling it changes nothing). The inner
80/20 split keeps the author's random_state 0.

Kept as written: the conflicting LightGBM aliases (`min_data` 50 and `min_child_samples`
5 both name min_data_in_leaf, `sub_feature` and `feature_fraction` both 0.5) and
`bagging_fraction` without `bagging_freq` (no bagging); LightGBM resolves them the same way
on both sides of the E71 check. The forest and XGBoost do not use the 20 % they never
see. Not carried over: shapes, info, missing-value tables, histograms (cells 4–14, 23,
25 plots), the per-model validation RMSLE table (cells 32, 37, 43, 49, 55, 60) — printouts
only; the Kaggle test set (cells 3, 20, 27, 38, 44, 50, 56) is replaced by the holdout.

Library drift (20.10/7): today's defaults — the forest uses every feature per split
(max_features 1.0, as `auto` did for regression), XGBoost 3 builds `hist` trees with
learning rate 0.3 (0.1 and exact/approx in 2018); LightGBM 4 takes early stopping as a
callback. Threads (`nthread` 5 in cell 35, CatBoost and XGBoost all cores) follow CES_N_JOBS;
on more than one thread the forest's parallel predict sums its trees in a varying order
(last-digit differences), so repeat runs are identical only at the default of 1.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE on the raw target, predictions clipped at 0 for the metric as compare.py does.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nafisur/bird-eye-view-of-different-machine-learning-model"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The four models are built in fit; mpfi moves their settings by these names (PPS).
MODEL_PARAMS = ("num_leaves", "depth", "max_depth", "n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGB_PARAMS = {
    "learning_rate": 0.01, "boosting_type": "gbdt", "objective": "regression", "metric": "rmse",
    "sub_feature": 0.5, "feature_fraction": 0.5, "bagging_fraction": 0.5, "min_data": 50,
    "max_depth": -1, "reg_alpha": 0.3, "reg_lambda": 0.1, "min_child_weight": 10,
    "max_bin": 512, "subsample_for_bin": 200, "min_split_gain": 0.0001, "min_child_samples": 5,
}
# LightGBM's own defaults; the author sets none of them.
LGB_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3}


class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns: tuple[str, ...] = ("ID",)) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=list(self.columns), errors="ignore")


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.kept_ = list(X.columns[(X.nunique() != 1).to_numpy()])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


class FourModelMean(RegressorMixin, BaseEstimator):
    """Cells 25, 29, 34–56, 61: four models on log1p, averaged after expm1."""

    def __init__(self, num_leaves: int = 180, depth: int = 5, max_depth: int = 9,
                 n_estimators: int = 100, random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.depth = depth
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "FourModelMean":
        X = np.asarray(X, dtype=float)
        t = np.log1p(np.asarray(y, dtype=float))
        X_train, X_val, y_train, y_val = train_test_split(X, t, test_size=0.2, random_state=0)
        s = self.random_state
        params = {**LGB_PARAMS, "num_leaves": self.num_leaves, "nthread": N_JOBS, "verbose": -1,
                  **{k: v + s for k, v in LGB_SEEDS.items()}}
        self.lgbm_ = lightgbm.train(
            params, lightgbm.Dataset(X_train, y_train), 25000,
            valid_sets=[lightgbm.Dataset(X_val, y_val)],
            callbacks=[lightgbm.early_stopping(80, verbose=False)],
        )
        self.cb_ = CatBoostRegressor(
            iterations=500, learning_rate=0.1, depth=self.depth, l2_leaf_reg=20,
            bootstrap_type="Bernoulli", subsample=0.6, eval_metric="RMSE", random_seed=42 + s,
            od_type="Iter", metric_period=50, od_wait=45, thread_count=N_JOBS,
            allow_writing_files=False,
        )
        self.cb_.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True, verbose=False)
        self.rf_ = RandomForestRegressor(n_estimators=self.n_estimators, random_state=s, n_jobs=N_JOBS)
        self.rf_.fit(X_train, y_train)
        self.xgb_ = XGBRegressor(max_depth=self.max_depth, random_state=s, n_jobs=N_JOBS)
        self.xgb_.fit(X_train, y_train)
        return self

    def predict(self, X: Any) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        parts = [self.lgbm_.predict(X), self.cb_.predict(X), self.rf_.predict(X), self.xgb_.predict(X)]
        return np.mean([np.expm1(p) for p in parts], axis=0)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("ids", DropColumns()),
            ("constant", DropConstant()),
            ("scale", MinMaxScaler(feature_range=(0, 1))),
            ("model", FourModelMean()),
        ]
    )


def rmsle(y: Any, predicted: Any) -> float:
    return float(np.sqrt(mean_squared_log_error(y, np.clip(predicted, 0, None))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmsle(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
