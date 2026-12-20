"""CES adapter: Kaggle kernel wangtianyue/notebook-datamining (E70, 03.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's LightGBM re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of notebook-datamining.ipynb.

  cap    — RevolvingUtilizationOfUnsecuredLines and DebtRatio: values at or above the
           column's 99th percentile of the training table (describe of cell 12) are set
           to it (cells 20, 28); gaps stay gaps, as in the author's func.
  derive — AllNumlate, the sum of the three past-due counts, and Monthlypayment,
           DebtRatio (already capped) times MonthlyIncome (cell 44); the features are
           every column but the row number "Unnamed: 0" and the target, in the table's
           order (cell 46).
  model  — LGBMClassifier(n_estimators 300, colsample_bytree 0.95, subsample 0.95,
           learning_rate 0.05) (cell 48) fitted on each fold of KFold(5, shuffle,
           random_state 2021) with early stopping after 35 rounds on the fold's held
           rows (binary log loss; the training fold in eval_set is skipped by LightGBM)
           (cell 50); the final LGBMClassifier with n_estimators = int(mean of the five
           best iterations) and the same settings is fitted on the whole training table
           and predicts (cells 52, 54).

The author leaves LightGBM unseeded, which is LightGBM's fixed default seeds; here the
run's model seed is LightGBM's random_state (decision 01.11 (a)). colsample_bytree draws
features per tree, so the seed matters; subsample without subsample_freq draws no bags,
in the author's LightGBM and in today's. The fold split keeps the author's 2021.

Not carried over: EDA and plots (cells 10–42 apart from the caps: the bucketed target
rates of fea_label_association, box and density plots, the printed target rates of
cell 34), the printed fold scores and feature importances (cells 50, 52), the
submission file (cell 55). The commented-out fills and outlier drops (cells 20, 28,
30, 42) are not code the author ran.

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
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "wangtianyue/notebook-datamining"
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
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"
AUTHOR_FOLD_SEED = 2021

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CAPPED = ("RevolvingUtilizationOfUnsecuredLines", "DebtRatio")


class CapAt99(BaseEstimator, TransformerMixin):
    """Cells 12, 20, 28: values at or above the training 99th percentile become it."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CapAt99":
        self.caps_ = {col: float(X[col].quantile(0.99)) for col in CAPPED if col in X.columns}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col, cap in self.caps_.items():
            if col in out.columns:
                out[col] = out[col].where(~(out[col] >= cap), cap)
        return out


class Derive(BaseEstimator, TransformerMixin):
    """Cell 44: the past-due sum and the monthly payment."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Derive":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        late = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
                "NumberOfTimes90DaysLate"]
        if all(c in out.columns for c in late):
            out["AllNumlate"] = out[late[0]] + out[late[1]] + out[late[2]]
        if "DebtRatio" in out.columns and "MonthlyIncome" in out.columns:
            out["Monthlypayment"] = out["DebtRatio"] * out["MonthlyIncome"]
        return out


class FoldRoundsLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 48–54: rounds chosen by early stopping on five folds, then one fit on all rows."""

    def __init__(self, n_estimators: int = 300, learning_rate: float = 0.05,
                 colsample_bytree: float = 0.95, subsample: float = 0.95, num_leaves: int = 31,
                 min_child_samples: int = 20, stopping_rounds: int = 35, n_splits: int = 5,
                 fold_seed: int = AUTHOR_FOLD_SEED, random_state: int = 0) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.colsample_bytree = colsample_bytree
        self.subsample = subsample
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.stopping_rounds = stopping_rounds
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.random_state = random_state

    def _lgbm(self, n_estimators: int) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(n_estimators=n_estimators, colsample_bytree=self.colsample_bytree,
                                  subsample=self.subsample, learning_rate=self.learning_rate,
                                  num_leaves=self.num_leaves, min_child_samples=self.min_child_samples,
                                  random_state=self.random_state, n_jobs=N_JOBS, verbose=-1)

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldRoundsLightGBM":
        X = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        self.best_iters_ = []
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.fold_seed)
        for train_index, test_index in kf.split(X):
            X_train, X_test = X.loc[train_index], X.loc[test_index]
            Y_train, Y_test = y.loc[train_index], y.loc[test_index]
            clf = self._lgbm(self.n_estimators)
            clf.fit(X_train, Y_train, eval_set=[(X_train, Y_train), (X_test, Y_test)],
                    callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
            self.best_iters_.append(clf.best_iteration_)
        self.model_ = self._lgbm(int(np.mean(self.best_iters_)))
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("cap", CapAt99()), ("derive", Derive()), ("model", FoldRoundsLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[ID, TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
