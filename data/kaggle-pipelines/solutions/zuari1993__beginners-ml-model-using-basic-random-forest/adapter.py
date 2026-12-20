"""CES adapter: Kaggle kernel zuari1993/beginners-ml-model-using-basic-random-forest (E70, 01.11.2026).

homesite-quote-conversion: whether a quoted customer buys the insurance plan. The
script's random forest re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of beginners-ml-model-using-basic-random-forest.py.

  features — the author's preparation, kept as written (lines 23–70): Original_Quote_Date
             dropped (lines 24–29); every column with a gap in the training part dropped
             from both parts (lines 32–40); every text column with three or more
             distinct training values dropped (lines 43–51); the remaining text columns
             one-hot encoded with drop_first, each part on its own (lines 54–62), and
             holdout columns the training part lacks dropped (line 66). Fitted on the
             training part, as the author fits on train.csv; QuoteNumber stays a
             feature, as in the author's X (line 70).
  model    — RandomForestClassifier with library defaults (100 trees, sqrt features;
             line 75) fitted on a stratified 80 % of the training part
             (train_test_split, test_size 0.2, random_state 42; line 73); the other
             20 % only feeds the author's accuracy printout.

The author seeds the forest nowhere (it draws from numpy's global generator, every run
its own); here it takes the model seed, so a repeat with the same seed is identical.
The author's split seed 42 is kept and is not the model seed. n_jobs -1 → CES_N_JOBS
(threads; the trees do not depend on it). The columns to one-hot encode are a set
(line 55), so the order of the four dummy columns (Field12, PropertyField30,
PropertyField37, PropertyField5 on this frame) follows the process's string hash seed
and changes which features the forest draws; here they are sorted by name, so that two
processes with the same seed agree. Not carried over: the train and validation accuracy
printouts (lines 78–79), the ROC and confusion plots (lines 81–85, imports on lines
12–15; plot_roc_curve and plot_confusion_matrix are gone from scikit-learn 1.9), the
submission file (lines 90–91), whose probabilities are what `run` scores.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65, 100 000 rows of
train.csv), cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "zuari1993/beginners-ml-model-using-basic-random-forest"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _text_columns(df: pd.DataFrame) -> set[str]:
    return set(df.columns) - set(df._get_numeric_data().columns)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 23–66: drop the date, gappy and many-valued text columns, one-hot the rest."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        df = X.drop(['Original_Quote_Date'], axis=1)
        gaps = df.isna().sum()
        self.gappy_ = list(gaps[gaps > 0].index)
        df = df.drop(self.gappy_, axis=1)
        self.many_valued_ = [c for c in _text_columns(df) if df.loc[:, c].nunique() >= 3]
        df = df.drop(self.many_valued_, axis=1)
        self.to_encode_ = sorted(_text_columns(df))
        self.columns_ = list(self._encode(df).columns)
        return self

    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.get_dummies(df, columns=self.to_encode_, drop_first=True)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(['Original_Quote_Date'], axis=1).drop(self.gappy_, axis=1)
        df = self._encode(df.drop(self.many_valued_, axis=1))
        return df.drop(list(set(df.columns) - set(self.columns_)), axis=1)


class SplitFit(ClassifierMixin, BaseEstimator):
    """Lines 73–76: the estimator is fitted on a stratified share of the rows it is given."""

    def __init__(self, estimator: Any = None, test_size: float = 0.2, split_seed: int = 42) -> None:
        self.estimator = estimator
        self.test_size = test_size
        self.split_seed = split_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "SplitFit":
        X_fit, _, y_fit, _ = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=self.split_seed
        )
        self.estimator_ = clone(self.estimator).fit(X_fit, y_fit)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestClassifier(n_jobs=N_JOBS, random_state=0)
    return Pipeline([("features", AuthorFeatures()), ("model", SplitFit(forest))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
