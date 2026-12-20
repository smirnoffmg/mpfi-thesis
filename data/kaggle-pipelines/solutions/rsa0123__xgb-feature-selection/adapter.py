"""CES adapter: Kaggle kernel rsa0123/xgb-feature-selection (E70, 03.11.2026).

homesite-quote-conversion: whether a quoted customer buys the insurance plan. The
script's XGBoost model with its random-forest column choice, re-expressed as a
scikit-learn Pipeline; the script is not executed. Line numbers are those of
xgb-feature-selection.py.

  features — the author's preparation, kept as written (lines 17–43, 66–72):
             QuoteNumber dropped (lines 66–67); Original_Quote_Date parsed and replaced
             by Date_Year and Date_Month (the first characters of the timestamp's text)
             and Date_Weekday, appended after the other columns (lines 17–24); every gap
             filled with -1, text columns included, so a text column with gaps holds
             strings and the integer -1, which the encoder sees as text, '-1' (line 31);
             each text column label encoded (lines 32–35); columns with zero standard
             deviation dropped (lines 37–39); every column standardized by its mean and
             population standard deviation (line 41), the encoded text columns a second
             time (line 42). Each part is processed on its own, as the author processes
             train and test apart (lines 69–72): the holdout gets its own codes, its own
             constant columns and its own means and deviations.
  patch    — (decision 02.11 (e), the same line in the original's E71 run) the holdout
             is reindexed to the training part's columns after line 72: GeographicField10B
             is constant in our holdout only, so the author's own drop left the holdout one
             column short, and the forest's positions (line 78) ran out of bounds
             (IndexError) or would have shifted onto other columns. The column comes back
             empty (NaN), which is also what the author's standardization gives a constant
             column (0/0); xgboost treats it as missing.
  select   — RandomForestClassifier() with the library's defaults fitted on the prepared
             training part, and the positions of the 250 columns with the LOWEST
             importances (np.argsort ascending, [:250]) kept (lines 46–52, 74); the same
             positions are taken from the holdout's own columns (line 78), as the
             author's integer key x_test[feature_indxs] did in the pandas of 2015.
  model    — XGBClassifier: 25 trees, learning_rate 0.25, max_depth 6, min_child_weight
             3, subsample 0.83, colsample_bytree 0.77, binary:logistic, scale_pos_weight 1,
             seed 42 (lines 82–94); predict_proba of class 1 (line 95).

Seeds (decision 01.11 (a)): the author's forest has no seed; here, as the booster, it
takes the run's model seed (the author's booster seed is 42). The forest's n_jobs →
CES_N_JOBS (its trees do not depend on it). Behaviour on today's libraries (20.10/7):
RandomForestClassifier() now grows 100 trees where the author's sklearn grew 10, and
today's xgboost grows trees by histogram where the author's grew them exactly; version
drift, the same in the E71 check of the original. Strings are object columns, as pandas
read them in 2015; the integer column key is positional, as old pandas took it.
Not carried over: imports of matplotlib and train_test_split/roc_auc_score (unused), the
printouts (lines 13–14, 80), the timer, the empty lists sorting_fields and groups
(lines 61–62), the submission file (lines 96–99).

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
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rsa0123/xgb-feature-selection"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
N_SELECTED = 250

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _date_processing(X: pd.DataFrame) -> pd.DataFrame:
    X['Date'] = pd.to_datetime(X['Original_Quote_Date'])
    X = X.drop('Original_Quote_Date', axis=1)
    X['Date_Year'] = X['Date'].apply(lambda x: int(str(x)[:4]))
    X['Date_Month'] = X['Date'].apply(lambda x: int(str(x)[5:7]))
    X['Date_Weekday'] = X['Date'].dt.dayofweek
    return X.drop('Date', axis=1)


def _feature_processing(X: pd.DataFrame) -> pd.DataFrame:
    le = preprocessing.LabelEncoder()
    X = X.fillna(-1)
    x_cat = X.select_dtypes(include=['object'])
    for cols in x_cat.columns:
        le.fit(list(X[cols].values))
        X[cols] = le.transform(list(X[cols].values))
    for cols in X.columns:
        if X[cols].std() == 0:
            X = X.drop(cols, axis=1)
    x_numeric = X.select_dtypes(exclude=['object'])
    X[x_numeric.columns] = X[x_numeric.columns].apply(lambda col: (col - np.mean(col)) / np.std(col))
    X[x_cat.columns] = X[x_cat.columns].apply(lambda col: (col - np.mean(col)) / np.std(col))
    return X


def _prepare(X: pd.DataFrame) -> pd.DataFrame:
    X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
    X = X.drop(columns=['QuoteNumber'])
    return _feature_processing(_date_processing(X))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 17–43 and 66–72 on whatever part it is given, on its own; the training part's columns kept."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.columns_ = _prepare(X).columns
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        prepared = _prepare(X)
        self.columns_ = prepared.columns
        return prepared

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Patch 02.11 (e), the same in the original: our holdout has one more constant
        # column than the training part, so its own drop shifts the forest's positions.
        return _prepare(X).reindex(columns=self.columns_)


class LeastImportantColumns(BaseEstimator, TransformerMixin):
    """Lines 46–52, 74–78: positions of the least important columns of a default forest."""

    def __init__(self, n_selected: int = N_SELECTED, random_state: int = 0) -> None:
        self.n_selected = n_selected
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "LeastImportantColumns":
        model_rf = RandomForestClassifier(random_state=self.random_state, n_jobs=N_JOBS)
        model_rf.fit(X, y)
        self.indxs_ = np.argsort(model_rf.feature_importances_)[:self.n_selected]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.iloc[:, self.indxs_]


PARAMS = {
    'learning_rate': 0.25,
    'n_estimators': 25,
    'max_depth': 6,
    'min_child_weight': 3,
    'subsample': 0.83,
    'colsample_bytree': 0.77,
    'objective': 'binary:logistic',
    'scale_pos_weight': 1,
}


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = xgb.XGBClassifier(**PARAMS, random_state=42, n_jobs=N_JOBS)
    return Pipeline([("features", AuthorFeatures()), ("select", LeastImportantColumns()),
                     ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    probabilities = pipeline.predict_proba(held.drop(columns=[TARGET]))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), np.asarray(labels))
