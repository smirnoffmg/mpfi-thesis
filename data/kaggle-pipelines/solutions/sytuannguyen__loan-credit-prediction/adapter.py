"""CES adapter: Kaggle kernel sytuannguyen/loan-credit-prediction (E70 rules, 03.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of loan-credit-prediction.ipynb.

  fill  — gaps in the ten features take the column means (cell 2); the author takes the
          means of whatever table he fills, the training rows when training and the test
          rows when predicting, and so does this step.
  model — five LightGBM boosters (cell 2): gbdt, binary, metric auc, 31 leaves, learning
          rate 0.05, feature_fraction 0.9, up to 10000 rounds, each trained on four folds
          of StratifiedKFold(5, shuffle, random_state 42) over the filled training table
          and stopped after 100 rounds without gain in AUC on the fifth fold; the test
          probability is the mean of the five boosters at their best iteration (the
          author sums them and divides by 5).

Only the ten features listed in cell 2 reach the model; the row number "Unnamed: 0" does
not. The author's only seed is the fold shuffle (42); LightGBM runs with its own default
seeds, as in the notebook, so the run's model seed goes to the fold shuffle (seed 42 is
the author's). Behaviour on today's libraries (20.10/7): early_stopping_rounds and
verbose_eval are LightGBM 4 callbacks.

Not carried over: the EDA, printed summaries and the age histogram (cell 0), the printed
fold AUCs (cell 2, they do not reach the prediction) and the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sytuannguyen/loan-credit-prediction"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FEATURES = ['RevolvingUtilizationOfUnsecuredLines', 'age', 'NumberOfTime30-59DaysPastDueNotWorse',
            'DebtRatio', 'MonthlyIncome', 'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
            'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse', 'NumberOfDependents']


class OwnMeanFill(BaseEstimator, TransformerMixin):
    """Cell 2: the ten features, gaps filled with the means of the very table being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMeanFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[FEATURES].copy()
        return out.fillna(out.mean())


class FoldLightGBM(ClassifierMixin, BaseEstimator):
    """Cell 2: five boosters over stratified folds, each stopped early on its own fold."""

    def __init__(self, num_leaves: int = 31, learning_rate: float = 0.05, feature_fraction: float = 0.9,
                 n_folds: int = 5, stopping_rounds: int = 100, num_boost_round: int = 10000,
                 random_state: int = AUTHOR_SEED) -> None:
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.feature_fraction = feature_fraction
        self.n_folds = n_folds
        self.stopping_rounds = stopping_rounds
        self.num_boost_round = num_boost_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldLightGBM":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        params = {"objective": "binary", "metric": "auc", "boosting_type": "gbdt",
                  "num_leaves": self.num_leaves, "learning_rate": self.learning_rate,
                  "feature_fraction": self.feature_fraction, "num_threads": N_JOBS, "verbose": -1}
        folds = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        self.boosters_ = []
        for fit_idx, val_idx in folds.split(X, y):
            fit_set = lgb.Dataset(X.iloc[fit_idx], label=y[fit_idx])
            val_set = lgb.Dataset(X.iloc[val_idx], label=y[val_idx])
            booster = lgb.train(params, fit_set, num_boost_round=self.num_boost_round, valid_sets=[val_set],
                                callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
            self.boosters_.append(booster)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        total = np.zeros(len(X))
        for booster in self.boosters_:
            total += booster.predict(X, num_iteration=booster.best_iteration)
        positive = total / self.n_folds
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
    return Pipeline([("fill", OwnMeanFill()), ("model", FoldLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test].reset_index(drop=True), frame.loc[~test, TARGET].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
