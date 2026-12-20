"""CES adapter: Kaggle kernel ruchibahl18/customer-classification (E70, 03.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's
submitted model re-expressed as an imblearn Pipeline; the notebook is not executed.
Cell numbers are those of customer-classification.ipynb.

  outliers — on the training table only: every feature value above the column's 0.99
             quantile becomes a gap (cells 17, 21, 23, 28), then each column of
             [TARGET, ID, features] in that order takes one fill value
             round(random.uniform(min, max), 2) from Python's `random` (cell 34; builtin
             min/max as written, the draws of TARGET and ID consume the generator and fill
             nothing). The author's test rows pass untouched, only ID dropped (cell 60).
  smote    — SMOTE (regular) over the author's 80 % training rows,
             train_test_split(test_size 0.2, random_state 99) of the filled table
             (cells 38, 40, 48); the other 20 % only feed his printed accuracies.
  model    — RandomForestClassifier with the library defaults (cell 56); its labels
             (`rft.predict`) are the submission (cells 60–61), so they are the score here.

The author seeds neither `random`, SMOTE nor the forest; here the run's model seed is
given to all three (01.11/a). The frame goes to SMOTE as a DataFrame, as in cell 48,
so today's imbalanced-learn treats it as the original's cell does in the same
environment (20.10/7).

Not carried over: EDA and quartile printouts (cells 6–30, 35, 45, 49), the logistic
regression and the decision tree (cells 42–43, 52, 54), whose models no submission uses,
and the printed accuracies.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC of the submitted labels, predictions are labels at the training part's class
share (20.10/5) taken over those labels.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
import random
from pathlib import Path
from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ruchibahl18/customer-classification"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"
AUTHOR_SPLIT_SEED = 99

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class OutlierFill(BaseEstimator, TransformerMixin):
    """Cells 17–34 on the training table; cell 60 on the rows to predict."""

    def __init__(self, high: float = 0.99, random_state: int = 0) -> None:
        self.high = high
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OutlierFill":
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        train = pd.concat([pd.Series(y, index=X.index, name=TARGET), X], axis=1)
        quant = train.drop(columns=[TARGET, ID]).quantile([self.high])
        train_df = train.drop([ID, TARGET], axis=1)
        train_df = train_df.apply(lambda x: x[(x <= quant.loc[self.high, x.name])], axis=0)
        train_df = pd.concat([train.loc[:, ID], train_df], axis=1)
        train_df = pd.concat([train.loc[:, TARGET], train_df], axis=1)
        rng = random.Random(self.random_state)
        for col in train_df.columns:
            min_val = min(train_df[col])
            max_val = max(train_df[col])
            train_df[col] = train_df[col].fillna(round(rng.uniform(min_val, max_val), 2))
        return train_df.drop([TARGET, ID], axis=1)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop([ID], axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("outliers", OutlierFill()),
            ("smote", SMOTE(random_state=0)),
            ("model", RandomForestClassifier(random_state=0, n_jobs=N_JOBS)),
        ]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]
    # The author cleans the whole training table, then splits 80/20, then oversamples (cells 34, 40, 48).
    before = [s for s in steps if not hasattr(s, "fit_resample")]
    samplers = [s for s in steps if hasattr(s, "fit_resample")]

    train = frame.loc[~test].reset_index(drop=True)
    X, y = train.drop(columns=[TARGET]), train[TARGET]
    for step in before:
        X = step.fit_transform(X, y)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=AUTHOR_SPLIT_SEED)
    for sampler in samplers:
        X_train, y_train = sampler.fit_resample(X_train, y_train)
    model.fit(X_train, y_train)
    held = frame.loc[test].drop(columns=[TARGET])
    for step in before:
        held = step.transform(held)
    predicted = model.predict(held)
    metric = roc_auc_score(frame.loc[test, TARGET], predicted)
    labels = kaggle.labels_at_share(predicted, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
