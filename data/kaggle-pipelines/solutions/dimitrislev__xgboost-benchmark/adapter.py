"""CES adapter: Kaggle kernel dimitrislev/xgboost-benchmark (E70, transfer of 06.11.2026).

homesite-quote-conversion: whether a quote is bought. The script's model re-expressed as
a scikit-learn Pipeline; the script is not executed. Line numbers are those of
original/xgboost-benchmark.py.

  features — the author's preprocessing, kept as written (lines 9–44): QuoteNumber
             dropped, Original_Quote_Date parsed and replaced by Year and Month (the
             first characters of the timestamp's text) and weekday, gaps filled with -1,
             and every text column label-encoded by a LabelEncoder fitted on the
             training and test values together (lines 38–44). Like the author's two
             tables it works on every row at once: the training part first, the holdout
             after; the text columns are those of the training part (line 39).
  model    — the mean of three XGBClassifier (500 trees, max_depth 6, learning rate
             0.015, subsample 0.85, colsample_bytree 0.65, seed k*100+22 for k = 0, 1, 2;
             lines 48–64), each fitted on the whole training part; probabilities averaged
             in the author's order and float32 arithmetic (p0/3, then += p1/3, += p2/3).

Seeds: the run's seed s is added to the author's seeds (k*100+22+s), so seed 0 is the
author's run. eval_metric="auc" (line 59) only names a metric for an evaluation set the
author never passes; xgboost 3 takes it on the estimator. silent=True is gone from
xgboost and changed nothing; nthread is CES_N_JOBS.

Not carried over: the print of text column names (line 40), the import of
train_test_split (never used), the submission file (lines 66–68).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the averaged probabilities, predictions are labels at the training part's
class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), 100000 rows,
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dimitrislev/xgboost-benchmark"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
# The boosters are built inside the bag's fit; mpfi moves these by name (PPS).
MODEL_PARAMS = ("max_depth", "n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _author_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop("QuoteNumber", axis=1)
    df["Date"] = pd.to_datetime(pd.Series(df["Original_Quote_Date"]))
    df = df.drop("Original_Quote_Date", axis=1)
    df["Year"] = df["Date"].apply(lambda x: int(str(x)[:4]))
    df["Month"] = df["Date"].apply(lambda x: int(str(x)[5:7]))
    df["weekday"] = df["Date"].dt.dayofweek
    df = df.drop("Date", axis=1)
    return df.fillna(-1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 9–44 over the training part (first `first_part` rows) and the holdout together."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # pandas 3 reads text as `str`; the author's pandas gave object columns, which
        # take the -1 of fillna next to the strings.
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train, test = _author_frame(X.iloc[:cut].copy()), _author_frame(X.iloc[cut:].copy())
        for f in train.columns:
            if train[f].dtype == "object":
                lbl = preprocessing.LabelEncoder()
                lbl.fit(list(train[f].values) + list(test[f].values))
                train[f] = lbl.transform(list(train[f].values))
                if len(test):
                    test[f] = lbl.transform(list(test[f].values))
        return pd.concat([train, test]) if len(test) else train


class SeedBag(ClassifierMixin, BaseEstimator):
    """Lines 48–64: three XGBoost models on the same rows, seeds k*100+22 (+ the run's seed)."""

    def __init__(self, n_models: int = 3, n_estimators: int = 500, max_depth: int = 6,
                 learning_rate: float = 0.015, subsample: float = 0.85,
                 colsample_bytree: float = 0.65, random_state: int = 0) -> None:
        self.n_models = n_models
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SeedBag":
        self.classes_ = np.unique(y)
        self.models_ = []
        for k in range(self.n_models):
            clf = xgb.XGBClassifier(n_estimators=self.n_estimators, n_jobs=N_JOBS,
                                    max_depth=self.max_depth, learning_rate=self.learning_rate,
                                    subsample=self.subsample,
                                    colsample_bytree=self.colsample_bytree,
                                    random_state=k * 100 + 22 + self.random_state,
                                    eval_metric="auc")
            clf.fit(X, y)
            self.models_.append(clf)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        pred_average: Any = None
        for clf in self.models_:
            preds = clf.predict_proba(X)[:, 1]
            if pred_average is None:
                pred_average = preds.copy() / 3.
            else:
                pred_average += preds / 3.
        return np.column_stack([1 - pred_average, pred_average])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", SeedBag())])


def scores(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int,
           split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The holdout mask and the averaged probabilities the author submits."""
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded, features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    return test, model.predict_proba(features.iloc[len(train):])[:, 1]


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test, probabilities = scores(pipeline, frame, model_seed, split_seed)
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
