"""CES adapter: Kaggle kernel xuziyibnu/hululu (E70, 31.10.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook cleans the table, bins and scores it by weight of evidence, tries a random
forest and gradient boosting, tunes the boosting and submits its last one (cells 106,
109–110). That model is re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of hululu.ipynb.

  income     — gaps in MonthlyIncome predicted by RandomForestRegressor(n_estimators 200,
               max_depth 3, random_state 0) fitted on the rows where it is known and
               rounded to whole numbers (cells 18, 20). The author fills whatever table he
               has, and so does this step. On the training table the target
               SeriousDlqin2yrs is the forest's first input next to the other features
               but NumberOfDependents (cell 18, `iloc[:, [1..10]]`); on the test table it
               is not there (cell 20). The step does the same: `fit_transform` with the
               target, `transform` without it. The holdout's target never reaches
               training, so this is a train/test skew of the author's, not leakage
               (12.10/5); it is kept.
  dependents — gaps in NumberOfDependents take the median of the table being filled
               (cell 22).
  rows       — training rows only: duplicates dropped with the row number in the key, so
               none (cell 24), then the author's outlier cuts — age ≥ 20, DebtRatio ≤ e⁹,
               MonthlyIncome < e^11.5, NumberOfDependents ≤ 10,
               RevolvingUtilizationOfUnsecuredLines ≤ 1.5,
               NumberOfTime30-59DaysPastDueNotWorse < 95, NumberOfOpenCreditLinesAndLoans
               < 20 (cells 38, 44, 48, 52, 56, 60, 63); done in `run`, between the fills
               and the model.
  drop       — NumberOfDependents dropped for its low information value (cell 83).
  model      — GradientBoostingClassifier(n_estimators 250, learning_rate 0.05,
               max_depth 5) on the remaining nine features in the table's order (cells
               70, 106). The author gives it no seed; here it gets the run's model seed,
               as does the income forest (at seed 0 the forest is the author's).

Not carried over: EDA, plots and printed counts (cells 7–8, 13, 16, 28, 31–66), the weight
of evidence bins and information values (cells 73–81; they only print and plot, the
model takes the raw features), the forest and the first boostings with their training
AUC and 10-fold CV (cells 86–95, 99–104; the tuning picks n_estimators 250 and
max_depth 5 by eye from the training AUC curves, the values are taken as written), and
the submission file (cell 110).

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
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "xuziyibnu/hululu"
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
INCOME = "MonthlyIncome"
DEPENDENTS = "NumberOfDependents"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class IncomeForestFill(BaseEstimator, TransformerMixin):
    """Cells 18 and 20: income gaps predicted by a shallow forest fitted on the same table."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "IncomeForestFill":
        return self

    def _fill(self, X: pd.DataFrame, target: Any = None) -> pd.DataFrame:
        out = X.copy()
        inputs = out.drop(columns=[INCOME, DEPENDENTS], errors="ignore")
        if target is not None:
            inputs.insert(0, TARGET, np.asarray(target))
        known = out[INCOME].notna().to_numpy()
        if known.all():
            return out
        forest = RandomForestRegressor(random_state=self.random_state, n_estimators=200, max_depth=3,
                                       n_jobs=N_JOBS)
        forest.fit(inputs.to_numpy()[known], out[INCOME].to_numpy()[known])
        out.loc[~known, INCOME] = forest.predict(inputs.to_numpy()[~known]).round(0)
        return out

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        return self._fill(X, y)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._fill(X)


class OwnMedianFill(BaseEstimator, TransformerMixin):
    """Cell 22: dependents gaps take the median of the very table being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMedianFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out[DEPENDENTS] = out[DEPENDENTS].fillna(out[DEPENDENTS].median())
        return out


class DropColumns(BaseEstimator, TransformerMixin):
    """Cell 83."""

    def __init__(self, columns: tuple[str, ...] = (DEPENDENTS,)) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=list(self.columns), errors="ignore")


def outlier_rows(train: pd.DataFrame) -> np.ndarray:
    """Cells 38–63: the training rows the author keeps."""
    keep = (
        (train["age"] >= 20)
        & (train["DebtRatio"] <= np.e**9)
        & (train[INCOME] < np.e**11.5)
        & (train[DEPENDENTS] <= 10)
        & (train["RevolvingUtilizationOfUnsecuredLines"] <= 1.5)
        & (train["NumberOfTime30-59DaysPastDueNotWorse"] < 95)
        & (train["NumberOfOpenCreditLinesAndLoans"] < 20)
    )
    return keep.to_numpy()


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
        ("income", IncomeForestFill()),
        ("dependents", OwnMedianFill()),
        ("drop", DropColumns()),
        ("model", GradientBoostingClassifier(n_estimators=250, learning_rate=0.05, max_depth=5, random_state=0)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]
    # The author fills the training table, then cuts outlier rows, then drops a column (cells 18–83).
    before = [s for s in steps if isinstance(s, (IncomeForestFill, OwnMedianFill))]
    after = [s for s in steps if not isinstance(s, (IncomeForestFill, OwnMedianFill))]

    def through(chain: list[Any], X: pd.DataFrame, y: Any = None, fit: bool = False) -> pd.DataFrame:
        for step in chain:
            X = step.fit_transform(X, y) if fit else step.transform(X)
        return X

    train = frame.loc[~test]
    x_train = through(before, train.drop(columns=[ID, TARGET]), train[TARGET], fit=True)
    kept = outlier_rows(x_train)
    x_train, y_train = x_train[kept], train[TARGET][kept]
    x_train = through(after, x_train, y_train, fit=True)
    model.fit(x_train, y_train)
    held = through(after, through(before, frame.loc[test].drop(columns=[ID, TARGET])))
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
