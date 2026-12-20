"""CES adapter: Kaggle kernel python4sp/credit-scoring-end-to-end-auto-submit-g-c (E70, 04.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook cross-validates a random forest and a logistic regression on a 5000-row sample,
fits the forest on the whole sample and submits its probabilities (cells 31–35, 42); the
forest is re-expressed as a scikit-learn Pipeline, the notebook is not executed. Cell
numbers are those of credit-scoring-end-to-end-auto-submit-g-c.ipynb.

  income     — gaps in MonthlyIncome take the training table's mean (SimpleImputer fitted
               on the whole training table before any row is dropped), and for those rows
               DebtRatio, which then holds the debt itself, is divided by that mean
               (cell 17 for the training rows, cell 37 for the test rows).
  preprocess — ColumnTransformer over the ten features (cells 25, 28): mean imputation
               (here only NumberOfDependents still has gaps) and StandardScaler.
  model      — RandomForestClassifier(random_state 4) with the library defaults (cell 31),
               fitted on the whole sample (cell 35); its probability of class 1 is the
               submission (cell 42).

Training rows follow the author: after the income fill, rows outside q1 − 2·IQR …
q3 + 2·IQR of DebtRatio and then of MonthlyIncome are dropped (cells 19, 22), and
df.sample(5000, random_state=4) of the rest is the training set (cell 29). The author's
sample seed stays fixed; the run's model seed goes to the forest. The row number
"Unnamed: 0" is dropped as the author drops it (cells 7, 11).

Not carried over: EDA, describe() and plots (cells 9–16, 18, 20, 21, 23, 26, 30, 36,
38, 40, 41); the 90/10 split of the sample (random_state 10), the 4-fold cross-validation
of both models and the forest fitted on 90 % of the sample, which only feed printed
scores (cells 29, 32–34); the label prediction of cell 39, which the submission does not
use; and the submission file (cell 43). Cell 24's text speaks of keeping only a fraction
of the class-0 rows, but the code samples all rows alike; the code is carried over.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "python4sp/credit-scoring-end-to-end-auto-submit-g-c"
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
AUTHOR_SAMPLE_SEED = 4
SAMPLE_ROWS = 5000
IQR_MULTIPLIER = 2
FEATURES = [  # cell 25
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class IncomeFill(BaseEstimator, TransformerMixin):
    """Cells 17, 37: missing income takes the training mean; DebtRatio of those rows is divided by it."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "IncomeFill":
        self.imputer_ = SimpleImputer(strategy="mean").fit(X[["MonthlyIncome"]])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        missing = out["MonthlyIncome"].isna()
        out["MonthlyIncome"] = self.imputer_.transform(out[["MonthlyIncome"]])[:, 0]
        out.loc[missing, "DebtRatio"] = out.loc[missing, "DebtRatio"] / out.loc[missing, "MonthlyIncome"]
        return out


def remove_outliers(df: pd.DataFrame, column: str, multiplier: float = IQR_MULTIPLIER) -> pd.DataFrame:
    """Cell 19."""
    q1, q3 = df[column].quantile(0.25), df[column].quantile(0.75)
    iqr = q3 - q1
    return df[(df[column] >= q1 - multiplier * iqr) & (df[column] <= q3 + multiplier * iqr)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    numeric = Pipeline([("imputation_mean", SimpleImputer(missing_values=np.nan, strategy="mean")),
                        ("scaler", StandardScaler())])
    preprocessor = ColumnTransformer([("numerical", numeric, FEATURES)])
    return Pipeline([("income", IncomeFill()), ("preprocess", preprocessor),
                     ("model", RandomForestClassifier(random_state=AUTHOR_SAMPLE_SEED, n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    income = pipeline.steps[0][1]
    rest = Pipeline(pipeline.steps[1:])
    # The income fill sees the whole training table; outliers and the sample come after it (cells 17–29).
    train = income.fit_transform(frame.loc[~test].drop(columns=[ID]))
    train = remove_outliers(train, "DebtRatio")
    train = remove_outliers(train, "MonthlyIncome")
    sample = train.sample(SAMPLE_ROWS, random_state=AUTHOR_SAMPLE_SEED)
    rest.fit(sample[FEATURES], sample[TARGET])
    held = income.transform(frame.loc[test].drop(columns=[ID, TARGET]))
    probabilities = rest.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
