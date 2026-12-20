"""CES adapter: Kaggle kernel funxexcel/base-solution-logistic-regression1 (E70, 05.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of base-solution-logistic-regression1.ipynb.

  prepare — every int64/float64 feature (cell 20: all ten after the row number "Id",
            the renamed "Unnamed: 0", and the target are dropped, cells 13, 19): gaps take
            the training median (SimpleImputer), then standard scaling (cell 25). The
            author fits the scaler on the raw training columns, before the imputer has
            filled them, and applies it to the filled ones: its means and deviations
            are those of the present values only (StandardScaler skips NaN in fit), and
            so they are here. Both are fitted on the training rows only.
  model   — LogisticRegression(max_iter 5000, random_state 42, class_weight
            'balanced'), library defaults otherwise (lbfgs, C 1), fitted on all
            training rows (cells 32–33); its probability of class 1 is the submission
            (cells 39, 44–46).

The lbfgs solver draws no random numbers, so the run's model seed, given to
random_state, changes nothing: the pipeline has no seed noise.

Not carried over: data checks and displays (cells 7–10, 14, 16–17, 21, 23–24, 26, 43),
the Tukey outlier count (cells 28–29; its drop is commented out in cell 30, nothing
uses the list), the 10-fold cross-validated ROC AUC (cells 35–36) and the ROC AUC on the
training rows (cells 39, 41), which are printed only, and the file write (cell 46).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "funxexcel/base-solution-logistic-regression1"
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
AUTHOR_SEED = 42


class ImputeThenScale(BaseEstimator, TransformerMixin):
    """Cell 25: imputer and scaler both fitted on the raw columns; scaling applied after filling."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ImputeThenScale":
        self.columns_ = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
        self.impute_ = SimpleImputer(strategy="median").fit(X[self.columns_])
        self.scale_ = StandardScaler().fit(X[self.columns_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out[self.columns_] = self.impute_.transform(X[self.columns_])
        out[self.columns_] = self.scale_.transform(out[self.columns_])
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
    return Pipeline([
        ("prepare", ImputeThenScale()),
        ("model", LogisticRegression(max_iter=5000, random_state=AUTHOR_SEED, class_weight="balanced")),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test]
    pipeline.fit(train.drop(columns=[ID, TARGET]), train[TARGET])
    probabilities = pipeline.predict_proba(frame.loc[test].drop(columns=[ID, TARGET]))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(np.asarray(probabilities), float(train[TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
