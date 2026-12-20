"""CES adapter: Kaggle kernel sainikhilesh/give-me-some-credit-classification (E70, 04.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook writes three submissions — XGBoost (submission.csv, cell 41), a random forest on
SMOTE rows (submission1.csv, cell 53) and k nearest neighbours (submission2.csv, cell 68) —
and its conclusion (cell 70) names XGBoost "the suitable model for this dataset", so the
XGBoost submission is carried over (21.10/1: the model the author names as chosen). It is
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of give-me-some-credit-classification.ipynb.

  fill  — gaps in MonthlyIncome take the column's mean, gaps in NumberOfDependents its
          mode (cells 14–17); the author fills whatever table he has, the training rows
          before his split and the test rows with their own statistics when predicting,
          and so does this step.
  split — train_test_split(test_size 0.2, random_state 568) of the filled training table
          (cell 28); the model sees the 80 %, the other 20 % is never used.
  model — RandomizedSearchCV (10 draws, 5-fold CV, the estimator's accuracy) of an
          XGBClassifier with the library defaults over n_estimators, learning_rate, gamma,
          colsample_bytree and max_depth (cells 32–34), refitted on the 80 %; its best
          booster gives the probability of class 1 (cells 35, 38).

Features are every column but the target (cell 24), so the row number "Unnamed: 0" is a
feature, as in the author's model. The author seeds neither the search nor the booster
(xgboost's default seed is 0); the run's model seed goes to both: 01.11 (a) for the
search, the library default seed replaced by the run seed for the booster. The author's
n_jobs=-1 becomes CES_N_JOBS.

Not carried over: EDA, counts and plots (cells 3–12, 18–23, 25), the ROC curve on the
training rows (cells 36–37), the printed predictions (39), the forest on SMOTE rows and
the nearest-neighbour models with their submissions (cells 42–68), which the chosen
submission does not use.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sainikhilesh/give-me-some-credit-classification"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 568

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
PARAM_GRID = {
    "n_estimators": [100, 150, 200, 250, 300],
    "learning_rate": [0.001, 0.01, 0.0001, 0.05, 0.10],
    "gamma": [0.0, 0.1, 0.2, 0.3],
    "colsample_bytree": [0.5, 0.7],
    "max_depth": [3, 4, 6, 8],
}


class OwnFill(BaseEstimator, TransformerMixin):
    """Cells 14–17: gaps take the mean and the mode of the very table being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["MonthlyIncome"] = out["MonthlyIncome"].fillna(out["MonthlyIncome"].mean())
        out["NumberOfDependents"] = out["NumberOfDependents"].fillna(out["NumberOfDependents"].mode()[0])
        return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    search = RandomizedSearchCV(XGBClassifier(n_jobs=N_JOBS, random_state=0), param_distributions=PARAM_GRID,
                                cv=5, random_state=0)
    return Pipeline([("fill", OwnFill()), ("model", search)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]

    def through(X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        for step in steps:
            X = step.fit_transform(X) if fit else step.transform(X)
        return X

    # The author fills the whole training table, then splits 80/20 (cells 14–15, 28).
    train = through(frame.loc[~test].drop(columns=[TARGET]), fit=True)
    x_train, _, y_train, _ = train_test_split(train, frame.loc[~test, TARGET], test_size=0.2,
                                              random_state=AUTHOR_SPLIT_SEED)
    model.fit(x_train, y_train)
    held = through(frame.loc[test].drop(columns=[TARGET]))
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
