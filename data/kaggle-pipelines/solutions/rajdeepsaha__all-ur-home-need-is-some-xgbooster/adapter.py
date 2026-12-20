"""CES adapter: Kaggle kernel rajdeepsaha/all-ur-home-need-is-some-xgbooster (E70, 04.11.2026).

homesite-quote-conversion: whether a quote is bought. The script's XGBoost model
re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers are
those of original/all-ur-home-need-is-some-xgbooster.py.

  features — the author's preparation, kept as written (lines 45–107):
             Original_Quote_Date split into Month, weekday and Year (lines 45–66);
             PersonalField84 and PropertyField29 dropped and seven text columns filled
             with the author's hand-typed 'N'/'Y' (lines 72–90); every text column
             label encoded with codes fitted on the training and test values together
             (lines 97–103). Like the author, the encoder sees every row at once: `run`
             passes the training part and the holdout through it together.
  select   — columns 1 to 294 by position (lines 115, 118): every column but QuoteNumber
             and the three date columns, which sit after them ("no date" of the title).
             The selection is positional as the author wrote it.
  model    — xgb.train with objective binary:logistic and the library's defaults for
             40 rounds (lines 122–127); xgboost's default seed 0 replaced by the run seed.

Not carried over: the unused imports (matplotlib, train_test_split, DecisionTreeClassifier,
classification_report, SelectKBest), the printed column names (line 99) and the
submission file (lines 133–134).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are object columns, as pandas read them in 2015, so the author's
`dtype=='object'` test still finds them; xgboost 3 trains with its current defaults
(tree_method hist).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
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

NAME = "rajdeepsaha/all-ur-home-need-is-some-xgbooster"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4, kaggle.mss_columns
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_boost_round", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FILLS = (
    ("PersonalField7", "N"), ("PropertyField3", "N"), ("PropertyField4", "N"),
    ("PropertyField32", "Y"), ("PropertyField34", "Y"), ("PropertyField36", "N"),
    ("PropertyField38", "N"),
)
DROPPED = ("PersonalField84", "PropertyField29")


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 45–118 over every row passed at once, the training part and the holdout."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        df['Date'] = pd.to_datetime(pd.Series(df['Original_Quote_Date']))
        del df['Original_Quote_Date']
        df['Month'] = df['Date'].apply(lambda x: int(str(x)[5:7]))
        df['weekday'] = df['Date'].dt.dayofweek
        df['Year'] = df['Date'].apply(lambda x: int(str(x)[:4]))
        del df['Date']
        for column, value in FILLS:
            df[column] = df[column].fillna(value)
        for column in DROPPED:
            del df[column]
        for f in df.columns:
            if df[f].dtype == 'object':
                lbl = preprocessing.LabelEncoder()
                lbl.fit(list(df[f].values))
                df[f] = lbl.transform(list(df[f].values))
        return df.iloc[:, 1:295]


class XGBooster(ClassifierMixin, BaseEstimator):
    """Lines 122–127: xgb.train on a DMatrix, binary:logistic, library defaults."""

    def __init__(self, num_boost_round: int = 40, max_depth: int = 6, random_state: int = 0) -> None:
        self.num_boost_round = num_boost_round
        self.max_depth = max_depth  # xgboost's default, named so that PPS can move it
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XGBooster":
        self.classes_ = np.unique(y)
        params = {"objective": "binary:logistic", "max_depth": self.max_depth,
                  "seed": self.random_state, "nthread": N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X, np.asarray(y)), self.num_boost_round)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X))
        return np.column_stack([1 - positive, positive])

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
    return Pipeline([("features", AuthorFeatures()), ("model", XGBooster())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
