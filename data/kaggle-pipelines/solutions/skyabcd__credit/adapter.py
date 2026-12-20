"""CES adapter: Kaggle kernel skyabcd/credit (E70, 03.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook tries a logistic regression, an undersampled forest and two gradient boostings
and writes one submission, of the second boosting (cells 97, 100–102); that model is
re-expressed here as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of credit.ipynb.

  income — gaps in MonthlyIncome take the rounded prediction of a
           RandomForestRegressor(random_state 0, 200 trees, max_depth 3) fitted on the
           rows of the same table where MonthlyIncome is known. On the training table the
           predictors are the target and the eight count and ratio columns
           (cells 20–21: column 1 of set_missing is SeriousDlqin2yrs); on the test table
           the same eight columns without the target (cells 24–25). Both forests are
           fitted on the very table being filled, as the author does.
  test   — on the test table only: gaps in NumberOfDependents take the table's median
           (cell 25), values 96 and 98 of the three past-due counts take the column's
           median (cells 63–64).
  model  — GradientBoostingClassifier(n_estimators 200, learning_rate 0.05, max_depth 4,
           random_state 42) (cell 97).

Training follows the author: after the income fill the rows with a gap in
NumberOfDependents are dropped (cell 21), then the rows with age 0 (cell 30) and the
outliers (cells 37, 41, 45, 49, 53, 57: DebtRatio ≥ 8000, MonthlyIncome ≥ 50000,
NumberOfDependents ≥ 10, 30–59 days past due ≥ 20, real estate loans ≥ 30, revolving
utilization ≥ 3); the row number is dropped (cells 11, 74), and the boosting is fitted
on the 75 % kept by train_test_split(random_state 111) (cell 76); the other 25 % only
feed the author's printed AUC. The training-part target among the predictors of the
training fill is a training-only target-derived step: no holdout label reaches the model
(decision 02.11 (c)).

The run's model seed goes to the boosting. The income forests and the split keep the
author's fixed seeds (0 and 111), like the split seeds of the other GiveMeSomeCredit
adapters: they are author constants of the preparation, not of the model.

Not carried over: EDA, plots and printed checks (cells 1, 5–6, 12–14, 18, 22, 28, 31–71),
the logistic regressions and their cross-validated C (cells 76–81, apart from the split
of cell 76), the undersampled logistic regression and forest (cells 84–92), the first
boosting (cells 94–95, 98), whose model no submission uses, and the submission file
(cells 100–102).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "skyabcd/credit"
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
ID = "Unnamed: 0"
AUTHOR_SPLIT_SEED = 111

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
INCOME = "MonthlyIncome"
DEPENDENTS = "NumberOfDependents"
# Columns 2–5 and 7–10 of the author's table (cells 20, 24), in the table's order.
INCOME_PREDICTORS = (
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
)
PAST_DUE = (
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
)


class OwnIncomeForest(BaseEstimator, TransformerMixin):
    """Cells 20 and 24: a forest fitted on the table's own known incomes fills its gaps.

    With the target among the columns (the training table) it is the first predictor,
    as column 1 of the author's set_missing.
    """

    def __init__(self, forest_seed: int = 0) -> None:
        self.forest_seed = forest_seed

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnIncomeForest":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        predictors = [c for c in (TARGET, *INCOME_PREDICTORS) if c in out.columns]
        known = out[out[INCOME].notna()]
        unknown = out[out[INCOME].isna()]
        if unknown.empty:
            return out
        forest = RandomForestRegressor(random_state=self.forest_seed, n_estimators=200, max_depth=3,
                                       n_jobs=N_JOBS)
        forest.fit(known[predictors].to_numpy(dtype=float), known[[INCOME]].to_numpy(dtype=float))
        predicted = forest.predict(unknown[predictors].to_numpy(dtype=float)).round(0)
        out.loc[out[INCOME].isna(), INCOME] = predicted
        return out


class HoldoutFill(BaseEstimator, TransformerMixin):
    """Cells 25 and 63–64, test table only: dependents' gaps and codes 96/98 take medians."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "HoldoutFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out[DEPENDENTS] = out[DEPENDENTS].fillna(out[DEPENDENTS].median())
        for col in PAST_DUE:
            if col in out.columns:
                out[col] = out[col].where(~out[col].isin([96, 98]), out[col].median())
        return out


def _training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 21, 30, 37, 41, 45, 49, 53, 57: the author's row filters, in his order."""
    df = df.dropna()
    df = df[df['age'] > 0]
    df = df[df['DebtRatio'] < 8000]
    df = df[df['MonthlyIncome'] < 50000]
    df = df[df['NumberOfDependents'] < 10]
    df = df[df['NumberOfTime30-59DaysPastDueNotWorse'] < 20]
    df = df[df['NumberRealEstateLoansOrLines'] < 30]
    return df[df['RevolvingUtilizationOfUnsecuredLines'] < 3]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
    return Pipeline([("income", OwnIncomeForest()), ("test", HoldoutFill()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]
    # The author fills the training table with its target present, then filters rows (cells 20–57);
    # the medians of cells 25 and 64 touch the test table only.
    train_steps = [s for s in steps if not isinstance(s, HoldoutFill)]

    def through(chain: list[Any], X: pd.DataFrame) -> pd.DataFrame:
        for step in chain:
            X = step.fit_transform(X)
        return X

    train = _training_rows(through(train_steps, frame.loc[~test].drop(columns=[ID])))
    x_train, _, y_train, _ = train_test_split(train.drop(columns=[TARGET]), train[TARGET],
                                              random_state=AUTHOR_SPLIT_SEED)
    model.fit(x_train, y_train)
    held = through(steps, frame.loc[test].drop(columns=[ID, TARGET]))
    probabilities = model.predict_proba(held[x_train.columns])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
