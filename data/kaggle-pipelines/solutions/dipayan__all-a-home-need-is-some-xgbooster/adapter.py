"""CES adapter: Kaggle kernel dipayan/all-a-home-need-is-some-xgbooster (E70, 03.11.2026).

homesite-quote-conversion: whether a quoted customer buys the insurance plan. The
script's XGBoost model re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of all-a-home-need-is-some-xgbooster.py.

  features — the author's preparation, kept as written (lines 31–105): Original_Quote_Date
             parsed and replaced by weekday, Year and Month (the first characters of the
             timestamp's text), appended after the other columns (lines 31–54); gaps of
             seven text columns filled with 'N' or 'Y' (lines 56–74), every other gap
             with -1, text columns included (lines 77–78); every text column of the
             training part label encoded over the values of the training and test parts
             together — a text column with gaps then holds strings and the integer -1,
             which the encoder sees as text, '-1' (lines 82–88); columns 1–297 by
             position (lines 98, 101): QuoteNumber is left out, and so are Year and Month,
             which sit past position 297 — kept, 296 columns of the table and weekday.
             Like the author's train/test pair, it is fitted on every row at once: the
             training part first, the holdout after (`first_part` rows); the joint codes
             are the author's and kept.
  select   — SelectKBest(f_classif, k=290) fitted on the training part (lines 102–105).
  model    — XGBClassifier, binary:logistic, 125 trees, max_depth 6, subsample 0.9,
             colsample_bytree 0.85, eta 0.3 by default, fitted on the whole training part
             (lines 107–144; target of lines 91–92, 99); predict_proba of class 1 (line 145).

The author's booster seed is 0 ('seed': 0, line 140; `seed = 1718` on line 112 is never
used); here the run's model seed. The author sets no thread count (all cores) → CES_N_JOBS
(threads; the trees do not depend on it). 'silent' (line 116) dropped (logging; xgboost 3 ignores it).
eval_metric 'auc' is kept: with no evaluation set it scores nothing. Today's xgboost
grows trees by histogram where the author's grew them exactly; version drift (20.10/7).
Not carried over: the unused imports (sklearn.cross_validation is gone, matplotlib,
DecisionTreeClassifier, classification_report), the printout of the encoded columns
(line 84), the unused num_round and the commented-out cross validation (lines 148–154),
the submission file (lines 155–159).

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
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dipayan/all-a-home-need-is-some-xgbooster"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FILL_N = ('PersonalField7', 'PropertyField3', 'PropertyField4', 'PropertyField36', 'PropertyField38')
FILL_Y = ('PropertyField32', 'PropertyField34')


def _prepare(part: pd.DataFrame) -> pd.DataFrame:
    part['Date'] = pd.to_datetime(pd.Series(part['Original_Quote_Date']))
    del part['Original_Quote_Date']
    part['weekday'] = part['Date'].dt.dayofweek
    part['Year'] = part['Date'].apply(lambda x: int(str(x)[:4]))
    part['Month'] = part['Date'].apply(lambda x: int(str(x)[5:7]))
    del part['Date']
    for column in FILL_N:
        part[column] = part[column].fillna('N')
    for column in FILL_Y:
        part[column] = part[column].fillna('Y')
    return part.fillna(-1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 31–101 over every row; the codes are fitted on both parts, as the author's are."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train, test = _prepare(X.iloc[:cut].copy()), _prepare(X.iloc[cut:].copy())
        for f in train.columns:
            if train[f].dtype == 'object':
                lbl = preprocessing.LabelEncoder()
                lbl.fit(list(train[f].values) + list(test[f].values))
                train[f] = lbl.transform(list(train[f].values))
                if len(test):
                    test[f] = lbl.transform(list(test[f].values))
        both = pd.concat([train, test]) if len(test) else train
        return both.iloc[:, 1:298]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = xgb.XGBClassifier(n_estimators=125, max_depth=6, subsample=0.9, colsample_bytree=0.85,
                              objective='binary:logistic', eval_metric='auc', n_jobs=N_JOBS,
                              random_state=0)
    return Pipeline([("features", AuthorFeatures()),
                     ("select", SelectKBest(f_classif, k=290)),
                     ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, rest = pipeline[:1], pipeline[1:]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    rest.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = rest.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), np.asarray(labels))
