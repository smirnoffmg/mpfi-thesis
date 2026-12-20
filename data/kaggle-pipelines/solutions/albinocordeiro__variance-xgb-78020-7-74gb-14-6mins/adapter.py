"""CES adapter: Kaggle kernel albinocordeiro/variance-xgb-78020-7-74gb-14-6mins (E70, 01.11.2026).

springleaf-marketing-response: whether a customer responds to a mailing. The author's
script (variance-xgb-78020-7-74gb-14-6mins.py) re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of the script.

  rows     — the first 10000 rows of the training file (train_row_count_limit, line 480;
             nrows of get_df, lines 57–75, 501–502): here the first 10000 rows of the
             training part, in its order. The holdout is read whole (line 404).
  read     — the author's read_csv as a step: the given rows are written as CSV and
             read back with the author's column list (1927 columns: ID, target and seven
             VARs left out, lines 78–355) and the fourteen date columns parsed with
             '%d%b%y:%H:%M:%S' (lines 63–71). The kinds of the columns are what read_csv
             infers from those rows, not the frame's: in the first 10000 training rows
             thirteen true/false columns have no gaps and come out bool, which none of
             the three selectors takes; where they have gaps they come out text.
             The step is fitted to nothing.
  encode   — the author's FeatureUnion (lines 427–466, 485–499): the date columns as
             float32 (NaT is int64 min) filtered by SelectPercentile(f_classif, 14);
             text columns with gaps as the string '-9.22337204e+18', hashed by
             FeatureHasher(input_type='string', 2**20 columns, value only, no column
             name) and filtered by VarianceThreshold(2); numeric columns, gaps as
             -9.22337204e+18, float32, filtered by SelectFpr(f_classif, alpha 0.02).
             Fitted on the 10000 rows (line 505), before the development split. The
             output is a sparse matrix, so its zeros are missing values for XGBoost,
             as in the author's run.
  model    — XGBClassifier binary:logistic, 300 trees, lr 0.05, max_depth 7,
             min_child_weight 0, gamma 0.2, max_delta_step 0, subsample 0.75,
             colsample_bytree 0.75 (lines 531–538), fitted on 75 % of the encoded rows
             and stopped early after one round without a better logloss on the other
             25 % (lines 526, 540–542); the score is predict_proba (line 420). The
             author's train_test_split has no seed: it is seeded with the model seed
             (decision of 01.11), as is XGBoost, whose seed the author leaves at the
             default 0.

Not carried over: the memory and timing prints and the garbage collector settings
(lines 6–29, gc calls throughout), the evaluation on the development rows (lines
374–395, 554–555; it only prints), batching of the test prediction (lines 398–424;
the batches are transformed one by one with the same fitted encoder, row by row
identical to one batch) and the submission file (lines 569–574).

Behaviour on today's libraries (20.10/7), as the E71 check gives the original:
read_csv takes date_format instead of the removed date_parser; text columns are
pandas 3 str and select_dtypes(include=['object']) still takes them; dates parse to
datetime64[us]; xgboost takes early stopping and the metric on the estimator, its
predict_proba uses the best iteration, and the author's "silent" only warns, so it is
not passed.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5). The
class share is that of the whole training part, which the shared rule fixes; the model
sees only its first 10000 rows.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load (sha256 cbe25b47d109b0bd2892d14e284e8be24aaa8acfb14a0d2c351f745d5179e797,
the same frame as mushtakovvv/notebooka2228eca7f).
"""

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_selection import SelectFpr, SelectPercentile, VarianceThreshold, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "albinocordeiro/variance-xgb-78020-7-74gb-14-6mins"
COMPETITION = "springleaf-marketing-response"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("VAR_1082", "VAR_1180", "VAR_1081")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TRAIN_ROWS = 10000
LEFT_OUT = {"VAR_0207", "VAR_0213", "VAR_0218", "VAR_0240", "VAR_0840", "VAR_0847", "VAR_1428"}
COLUMNS = [f"VAR_{i:04d}" for i in range(1, 1935) if f"VAR_{i:04d}" not in LEFT_OUT]
DATE_COLUMNS = ["VAR_0073", "VAR_0075",
                "VAR_0156", "VAR_0157", "VAR_0158", "VAR_0159",
                "VAR_0166", "VAR_0167", "VAR_0168", "VAR_0169",
                "VAR_0176", "VAR_0177", "VAR_0178", "VAR_0179"]
GAP = -9.22337204e+18


class AuthorRead(BaseEstimator, TransformerMixin):
    """get_X_df (lines 57–75, 78–355): the column kinds come from read_csv, not the frame."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorRead":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        text = io.StringIO()
        X.to_csv(text, index=False)
        text.seek(0)
        return pd.read_csv(text, usecols=COLUMNS, parse_dates=DATE_COLUMNS,
                           date_format="%d%b%y:%H:%M:%S")


class DTypeSelector(BaseEstimator, TransformerMixin):
    """Lines 427–466, without the garbage collection and prints."""

    def __init__(self, key: str = "number") -> None:
        self.key = key

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DTypeSelector":
        return self

    def transform(self, data_frame: pd.DataFrame) -> np.ndarray:
        if self.key == "object":
            return data_frame.select_dtypes(include=["object"]).fillna(GAP).values.astype(str)
        if self.key == "datetime":
            return data_frame.select_dtypes(include=["datetime64"]).values.astype("float32")
        return data_frame.select_dtypes(
            include=["number"], exclude=["datetime64"]).fillna(GAP).values.astype("float32")


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """Lines 526–542: a 25 % development split for early stopping, then the classifier."""

    def __init__(self, dev_size: float = 0.25, n_estimators: int = 300,
                 learning_rate: float = 0.05, max_depth: int = 7, min_child_weight: float = 0,
                 gamma: float = 0.2, max_delta_step: float = 0, subsample: float = 0.75,
                 colsample_bytree: float = 0.75, early_stopping_rounds: int = 1,
                 random_state: int = 0) -> None:
        self.dev_size = dev_size
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.max_delta_step = max_delta_step
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "EarlyStoppedXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        X_train, X_dev, y_train, y_dev = train_test_split(
            X, y, test_size=self.dev_size, random_state=self.random_state)
        self.model_ = xgb.XGBClassifier(
            n_jobs=N_JOBS, objective="binary:logistic", n_estimators=self.n_estimators,
            learning_rate=self.learning_rate, max_depth=self.max_depth,
            min_child_weight=self.min_child_weight, gamma=self.gamma,
            max_delta_step=self.max_delta_step, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree, eval_metric="logloss",
            early_stopping_rounds=self.early_stopping_rounds, random_state=self.random_state)
        self.model_.fit(X_train, y_train, eval_set=[(X_dev, y_dev)], verbose=False)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    encoder = FeatureUnion(transformer_list=[
        ("datetime", Pipeline([
            ("separator", DTypeSelector(key="datetime")),
            ("filter", SelectPercentile(f_classif, percentile=14)),
        ])),
        ("object", Pipeline([
            ("separator", DTypeSelector(key="object")),
            ("encoder", FeatureHasher(input_type="string")),
            ("filter", VarianceThreshold(threshold=2)),
        ])),
        ("number", Pipeline([
            ("separator", DTypeSelector(key="number")),
            ("filter", SelectFpr(f_classif, alpha=0.02)),
        ])),
    ])
    return Pipeline([("read", AuthorRead()), ("encode", encoder), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    fit_rows = features.loc[~test].iloc[:TRAIN_ROWS]
    pipeline.fit(fit_rows, frame.loc[fit_rows.index, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
