"""CES adapter: Kaggle kernel sentrankim/85-5-roc-auc-private-test (E70, 05.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook writes two submissions to the same result.csv: SMOTE + random forest averaged
over five folds (cell 75) and, last, the average of five LightGBM fold models (cell 88),
the one the title's 85.5 % private ROC AUC names (cells 78, 86). That LightGBM is
re-expressed here; the notebook is not executed. Cell numbers are those of
85-5-roc-auc-private-test.ipynb.

  fill   — gaps in NumberOfDependents and MonthlyIncome take the mean of the very table
           being filled (cell 8): the training rows when training, the test rows when
           predicting.
  split  — train_test_split(test_size 0.2, random_state 42) of the filled training table
           (cell 14); the 20 % only feed the author's printed confusion matrices.
  log    — x -> log(x) if x > 0 else 0 on DebtRatio, NumberOfTimes90DaysLate, DebtRatio
           again and MonthlyIncome (cells 34, 45): the list names DebtRatio twice, so it
           is taken twice (log of the log where positive); kept.
  model  — StratifiedKFold(5, no shuffle) over the 80 % (cell 50); in each fold
           lgb.train (binary, auc, lr 0.01, 23 leaves, feature_fraction 0.106,
           bagging_fraction 0.825 without bagging_freq, lambda_l1 0.2, lambda_l2 2.7,
           min_split_gain 0.007; cell 79) for up to 99999 rounds, stopping after 800
           without gain in AUC on the fold's validation rows, the training rows also
           evaluated (cell 80); the test prediction is the mean of the five boosters at
           their best iteration (cells 80, 88).

The row number (cs-training's unnamed first column) is the author's index (cell 2), not
a feature. Seeds: the author gives LightGBM no seed; its default feature_fraction_seed 2
is replaced by the run's model seed (with `seed` for the other library seeds), so model
seed 2 is the author's run. The split seed 42 stays fixed.

Not carried over: EDA and plots (cells 3–5, 11–12, 18–30, 40, 42, 61–64, 71–74, 82–87);
the balanced sub-sample, its log transform and outlier search (cells 17, 32, 38–41, 44),
the classifiers fitted on it and their grid search (cells 52–57), the NearMiss
cross-validation (cell 60) and the SMOTE + random forest submission (cells 68–75): none
of them reaches the LightGBM prediction (the outlier indices of cell 44 are never used).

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
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sentrankim/85-5-roc-auc-private-test"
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
ID = "Unnamed: 0"
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
SCALE2 = ['DebtRatio', 'NumberOfTimes90DaysLate', 'DebtRatio', 'MonthlyIncome']
PARAMS = {
    'objective': 'binary', 'metric': 'auc', 'max_depth': -1, 'feature_fraction': 0.106,
    'bagging_fraction': 0.825, 'lambda_l1': 0.2, 'lambda_l2': 2.7, 'min_split_gain': 0.007,
}


class OwnMeanFill(BaseEstimator, TransformerMixin):
    """Cell 8: gaps take the means of the very table being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMeanFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["NumberOfDependents"] = out["NumberOfDependents"].fillna(out["NumberOfDependents"].mean())
        out["MonthlyIncome"] = out["MonthlyIncome"].fillna(out["MonthlyIncome"].mean())
        return out


class LogPositive(BaseEstimator, TransformerMixin):
    """Cells 34, 45: log of positive values, 0 otherwise, once per entry of the author's list."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LogPositive":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in SCALE2:
            out[col] = out[col].map(lambda x: np.log(x) if x > 0 else 0)
        return out


class FoldLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 50, 79–80: five boosters on unshuffled stratified folds, their mean predicts."""

    def __init__(self, n_folds: int = 5, learning_rate: float = 0.01, num_leaves: int = 23,
                 stopping_rounds: int = 800, random_state: int = 2) -> None:
        self.n_folds = n_folds
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.stopping_rounds = stopping_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldLightGBM":
        X_arr, y_arr = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y_arr)
        params = {**PARAMS, 'nthread': N_JOBS, 'learning_rate': self.learning_rate,
                  'num_leaves': self.num_leaves, 'seed': self.random_state,
                  'feature_fraction_seed': self.random_state, 'verbose': -1}
        kfold = StratifiedKFold(n_splits=self.n_folds, random_state=None, shuffle=False)
        self.boosters_ = []
        for train_id, valid_id in kfold.split(X_arr, y_arr):
            lgb_train = lgb.Dataset(X_arr[train_id], y_arr[train_id])
            lgb_eval = lgb.Dataset(X_arr[valid_id], y_arr[valid_id], reference=lgb_train)
            self.boosters_.append(lgb.train(
                params, lgb_train, num_boost_round=99999, valid_sets=[lgb_train, lgb_eval],
                callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
            ))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        positive = 0.0
        for booster in self.boosters_:
            positive = positive + booster.predict(X_arr) / self.n_folds
        positive = np.asarray(positive)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("fill", OwnMeanFill()), ("log", LogPositive()), ("model", FoldLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]
    # The author fills the whole training table, splits 80/20, then takes logs (cells 8, 14, 45).
    before = [s for s in steps if isinstance(s, OwnMeanFill)]
    after = [s for s in steps if not isinstance(s, OwnMeanFill)]

    def through(chain: list[Any], X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        for step in chain:
            X = step.fit_transform(X) if fit else step.transform(X)
        return X

    train = frame.loc[~test].drop(columns=[ID])
    X = through(before, train.drop(columns=[TARGET]), fit=True)
    x_train, _, y_train, _ = train_test_split(X, train[TARGET], test_size=0.2,
                                              random_state=AUTHOR_SPLIT_SEED)
    model.fit(through(after, x_train, fit=True), y_train.to_numpy())
    held = through(after, through(before, frame.loc[test].drop(columns=[ID, TARGET])))
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
