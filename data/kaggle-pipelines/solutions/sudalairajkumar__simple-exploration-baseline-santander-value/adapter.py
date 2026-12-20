"""CES adapter: Kaggle kernel sudalairajkumar/simple-exploration-baseline-santander-value (E70, 03.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook's baseline re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of simple-exploration-baseline-santander-value.ipynb.

  select   — columns with a single value in the training rows dropped (cells 19, 27:
             train_df.nunique() == 1, computed on the training table only), with ID and
             target; the rest in the table's order.
  model    — log1p of the target (cell 27); five folds of the training rows, shuffled with
             random_state 2017 (cell 32); on each fold LightGBM regression, rmse, 30 leaves,
             lr 0.01, bagging_fraction 0.7, feature_fraction 0.7, "bagging_frequency" 5,
             bagging_seed 2018 (cell 30), up to 1000 rounds, stopping after 100 on the
             held-out fold; each fold model predicts the holdout at its best iteration, the
             five predictions are averaged and then put through expm1 (cells 30, 32, the
             submission of cell 34).

"bagging_frequency" is not a LightGBM parameter name (bagging_freq is): LightGBM ignores
it with a warning, so no bags are drawn and bagging_fraction and bagging_seed do nothing,
as in the author's run; kept as written.

Seeds: model seed 0 is the author's run (folds 2017, bagging_seed 2018, LightGBM's
default master seed, hence feature_fraction_seed 2). Model seed s shifts the author's two
seeds by s (folds 2017 + s, bagging_seed 2018 + s) and, for s > 0, passes LightGBM's master
seed s, which re-derives feature_fraction_seed. The E71 noise run of the original makes
the same three changes for s = 1 (patches-noise.json).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
early_stopping_rounds, verbose_eval and evals_result of lgb.train are LightGBM 4
callbacks.

Not carried over: the EDA and plots (cells 3, 7–25), the ExtraTreesRegressor of cell 28
(fitted only to plot feature importances, it predicts nothing), the LightGBM importance
plot (cell 36), and the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are target values.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load (4459 × 4993).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sudalairajkumar/simple-exploration-baseline-santander-value"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The fold boosters are built in fit; mpfi moves their settings by these names (PPS).
MODEL_PARAMS = ("num_leaves", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FOLD_SEED = 2017
BAGGING_SEED = 2018
LGBM_PARAMS = {
    "objective": "regression", "metric": "rmse", "bagging_fraction": 0.7,
    "feature_fraction": 0.7, "bagging_frequency": 5, "verbosity": -1,
}


class DropConstant(BaseEstimator, TransformerMixin):
    """Cells 19 and 27: ID and the columns constant in the training rows dropped."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        constant = set(X.columns[X.nunique() == 1])
        self.columns_ = [c for c in X.columns if c != "ID" and c not in constant]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class FoldLightGBM(RegressorMixin, BaseEstimator):
    """Cells 30 and 32: five LightGBM fold models on log1p, averaged, then expm1."""

    def __init__(self, num_leaves: int = 30, learning_rate: float = 0.01, n_folds: int = 5,
                 num_boost_round: int = 1000, stopping_rounds: int = 100,
                 random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.n_folds = n_folds
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldLightGBM":
        target = np.log1p(np.asarray(y, dtype=float))
        params = {**LGBM_PARAMS, "num_leaves": self.num_leaves,
                  "learning_rate": self.learning_rate,
                  "bagging_seed": BAGGING_SEED + self.random_state, "num_threads": N_JOBS}
        if self.random_state:
            params["seed"] = self.random_state
        folds = KFold(n_splits=self.n_folds, shuffle=True, random_state=FOLD_SEED + self.random_state)
        self.boosters_ = []
        for dev_idx, val_idx in folds.split(X):
            lgtrain = lgb.Dataset(X.iloc[dev_idx], label=target[dev_idx])
            lgval = lgb.Dataset(X.iloc[val_idx], label=target[val_idx])
            self.boosters_.append(lgb.train(
                params, lgtrain, self.num_boost_round, valid_sets=[lgval],
                callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
            ))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        total = sum(b.predict(X, num_iteration=b.best_iteration) for b in self.boosters_)
        return np.expm1(np.asarray(total) / self.n_folds)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", DropConstant()), ("model", FoldLightGBM())])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmsle(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
