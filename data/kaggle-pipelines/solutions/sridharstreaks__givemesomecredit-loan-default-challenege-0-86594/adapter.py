"""CES adapter: Kaggle kernel sridharstreaks/givemesomecredit-loan-default-challenege-0-86594 (E70, 05.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's XGBoost model, the only one it submits, re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
givemesomecredit-loan-default-challenege-0-86594.ipynb.

  filter — training rows with age >= 21 only (cell 91; the bound is the author's, read
           off the age histograms of cells 28–31). The row number "Unnamed: 0" is
           dropped as cell 91 drops it (train.iloc[:, 1:], test.iloc[:, 2:]).
  select — the ten input columns of cell 94, in its order (cell 96).
  scale  — RobustScaler fitted on the filtered training rows, applied to both tables
           (cell 100).
  impute — IterativeImputer() with the library defaults, fitted anew on each table it
           fills: on the training rows, and on the test rows by themselves
           (cell 105: imputer.fit_transform(test_inputs)), as here.
  model  — xgb.train (binary:logistic, eta 0.1, max_depth 3, subsample 0.8,
           colsample_bytree 0.8, 100 rounds; cell 108) on the author's 80 % of the
           training rows, train_test_split(test_size 0.2, random_state 42) — a split the
           author fixed, so it stays fixed; the other 20 % only feed his printed
           accuracy. The booster's own seed 42 is the run's model seed here. Its
           probabilities for the test rows are the submission (cells 110–114).

IterativeImputer draws nothing at random with its defaults (no n_nearest_features, order
ascending, no posterior sampling), so it is left unseeded as the author left it.

Not carried over: EDA, plots and printed tables (cells 3–80, 93, 99, 101, 103, 106),
the all-zero baseline and the logistic regression on the rows without gaps (cells 85,
88), which no submission uses, and the printed accuracy of cell 108.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sridharstreaks/givemesomecredit-loan-default-challenege-0-86594"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_rounds")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"
MIN_AGE = 21
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
INPUT_COLS = [
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


class Select(BaseEstimator, TransformerMixin):
    """Cells 94–96: the author's input columns."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Select":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[INPUT_COLS]


class OwnIterativeImputer(BaseEstimator, TransformerMixin):
    """Cell 105: every table is filled by an IterativeImputer fitted on that table alone."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnIterativeImputer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        filled = IterativeImputer().fit_transform(X)
        return pd.DataFrame(filled, columns=X.columns, index=X.index)


class AuthorBooster(ClassifierMixin, BaseEstimator):
    """Cell 108: xgb.train on the author's fixed 80 % of the rows it is given."""

    def __init__(self, max_depth: int = 3, num_rounds: int = 100, random_state: int = 42) -> None:
        self.max_depth = max_depth
        self.num_rounds = num_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorBooster":
        self.classes_ = np.unique(y)
        x_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=AUTHOR_SPLIT_SEED)
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "eta": 0.1,
            "max_depth": self.max_depth,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": self.random_state,
            "nthread": N_JOBS,
        }
        self.booster_ = xgb.train(params, xgb.DMatrix(x_train, label=y_train), self.num_rounds)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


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
        ("select", Select()),
        ("scale", RobustScaler().set_output(transform="pandas")),
        ("impute", OwnIterativeImputer()),
        ("model", AuthorBooster()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test].drop(columns=[ID])
    train = train[train["age"] >= MIN_AGE]
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    held = frame.loc[test].drop(columns=[ID, TARGET])
    probabilities = pipeline.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
