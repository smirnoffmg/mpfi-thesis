"""CES adapter: Kaggle kernel nianxiwang/give-me-some-credit (E70, 01.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook fits three searched pipelines (logistic regression, random forest, XGBoost) and
writes one submission, of the logistic regression (cell 22: `pipe_log.predict_proba`;
its comment says XGBoost, the code does not). That pipeline is re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
give-me-some-credit.ipynb.

  outliers — training rows only (cell 8, called in cell 12): kept where
             RevolvingUtilizationOfUnsecuredLines <= 20000, 18 < age < 100, the three
             past-due counts < 80, DebtRatio < 100000, MonthlyIncome < 500000 or empty,
             NumberRealEstateLoansOrLines < 20, NumberOfDependents < 12 or empty.
  ratio    — "60-89DaysPastDue/30-59DaysPastDue": the 60–89 count over the 30–59 count,
             0 where the latter is 0 (cells 9, 12, 21); row by row, nothing fitted.
  fill     — gaps in NumberOfDependents and MonthlyIncome take the column's mode on the
             training rows left after the outliers (cells 10, 12); the holdout takes the
             same modes (cell 21).
  balance  — training rows only (cell 11): all positives and as many negatives, the
             first of the negatives shuffled with random_state 21, then the two shuffled
             together.
  columns  — the target and NumberOfTime60-89DaysPastDueNotWorse dropped (cells 12, 22).
  split    — train_test_split(test_size 0.2, random_state 21) of the balanced rows; the
             model is fitted on the 80 %, the 20 % only feed the printed scores (cell 12).
  model    — StandardScaler, PowerTransformer (Yeo-Johnson, standardized) and
             GridSearchCV of LogisticRegression(solver liblinear) over penalty l1/l2 and
             C 0.001·10^i, i = 0..6, 3-fold StratifiedKFold with shuffling, ROC AUC,
             refitted (cell 14).

The author seeds neither the shuffle of the balanced rows (cell 11, `.sample(frac=1)`),
nor the folds of the search (cell 12, `StratifiedKFold(shuffle=True)`), nor liblinear
(cell 14); his own runs differ. Here all three take the run's model seed; the author's
seeds 21 of the negatives' draw and of the split are kept. The row number "Unnamed: 0"
is dropped as the author drops it (cells 2, 21).

Not carried over: EDA and plots (cells 2–7, 15, 17, 19, 20), the printed scores (cells
13–14), the random forest and XGBoost searches (cells 16, 18), whose models no
submission uses.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nianxiwang/give-me-some-credit"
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
AUTHOR_SEED = 21
RATIO = "60-89DaysPastDue/30-59DaysPastDue"
DROPPED = ("NumberOfTime60-89DaysPastDueNotWorse",)

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
LOG_PARAMS = {"penalty": ["l1", "l2"], "C": [0.001 * 10**i for i in range(0, 7)]}


def drop_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 8: the author's filters, in his order."""
    df = df[df.RevolvingUtilizationOfUnsecuredLines <= 20000]
    df = df[(df['age'] > 18) & (df['age'] < 100)]
    df = df[df['NumberOfTime30-59DaysPastDueNotWorse'] < 80]
    df = df[df['NumberOfTimes90DaysLate'] < 80]
    df = df[df['NumberOfTime60-89DaysPastDueNotWorse'] < 80]
    df = df[df['DebtRatio'] < 100000]
    df = df[(df['MonthlyIncome'] < 500000) | df.MonthlyIncome.isna()]
    df = df[df['NumberRealEstateLoansOrLines'] < 20]
    return df[(df['NumberOfDependents'] < 12) | df.NumberOfDependents.isna()]


def balance(df: pd.DataFrame, random_state: int) -> pd.DataFrame:
    """Cell 11: as many negatives as positives; the final shuffle is the author's unseeded one."""
    num = df[TARGET].value_counts()[1]
    df_t = df[df[TARGET] == 1]
    df_f = df[df[TARGET] == 0].sample(frac=1, random_state=AUTHOR_SEED)[0:num]
    return pd.concat([df_t, df_f]).sample(frac=1, random_state=random_state).reset_index(drop=True)


class PastDueRatio(BaseEstimator, TransformerMixin):
    """Cell 9: 60–89 over 30–59, 0 where 30–59 is 0."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PastDueRatio":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        over = out['NumberOfTime60-89DaysPastDueNotWorse'].astype(float)
        under = out['NumberOfTime30-59DaysPastDueNotWorse'].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[RATIO] = np.where(under == 0, 0.0, over / under)
        return out


class ModeFill(BaseEstimator, TransformerMixin):
    """Cells 10 and 21: gaps take the modes of the training rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ModeFill":
        self.modes_ = {c: X[c].mode()[0] for c in ("NumberOfDependents", "MonthlyIncome")}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for column, mode in self.modes_.items():
            out[column] = out[column].fillna(mode)
        return out


class DropColumns(BaseEstimator, TransformerMixin):
    """Cells 12 and 22: the 60–89 count leaves once its ratio is made."""

    def __init__(self, columns: tuple[str, ...] = DROPPED) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=list(self.columns))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    search = GridSearchCV(LogisticRegression(solver='liblinear', random_state=0), LOG_PARAMS,
                          cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=0),
                          n_jobs=N_JOBS, scoring='roc_auc', verbose=0, refit=True)
    return Pipeline([
        ("ratio", PastDueRatio()),
        ("fill", ModeFill()),
        ("columns", DropColumns()),
        ("sc", StandardScaler()),
        ("pow_trans", PowerTransformer()),
        ("model", search),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    seeded |= {k: StratifiedKFold(n_splits=v.n_splits, shuffle=True, random_state=model_seed)
               for k, v in pipeline.get_params().items()
               if k.endswith("cv") and isinstance(v, StratifiedKFold)}
    pipeline = pipeline.set_params(**seeded)
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]
    # The author makes the ratio and fills the gaps on the whole filtered training table,
    # then balances and splits it, and only then fits the scaling and the search (cell 12).
    before = [s for s in steps if isinstance(s, (PastDueRatio, ModeFill))]
    after = [s for s in steps if not isinstance(s, (PastDueRatio, ModeFill))]

    def through(chain: list[Any], X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        for step in chain:
            X = step.fit_transform(X) if fit else step.transform(X)
        return X

    train = drop_outliers(frame.loc[~test].drop(columns=[ID]))
    data = through(before, train.drop(columns=[TARGET]), fit=True).assign(**{TARGET: train[TARGET]})
    balanced = balance(data, model_seed)
    xtrain, _, ytrain, _ = train_test_split(balanced.drop(columns=[TARGET]), balanced[TARGET],
                                            test_size=0.2, random_state=AUTHOR_SEED)
    tail = Pipeline([(f"s{i}", s) for i, s in enumerate(after)] + [("model", model)])
    tail.fit(xtrain, ytrain)
    held = through(before, frame.loc[test].drop(columns=[ID, TARGET]))
    probabilities = tail.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
