"""CES adapter: Kaggle kernel kilojoules/test-script (E70, 03.11.2026).

homesite-quote-conversion: whether a customer buys the quoted home insurance plan.
The script's model re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of test-script.py.

  prepare — QuoteNumber dropped from the training rows (line 15); Year, Month and Week
            (the day, as the author names it) cut from Original_Quote_Date, which is
            then dropped (lines 18–27); every gap filled with -1 (lines 30–31); every
            text column label-encoded on the sorted values of the training and test
            rows together (lines 34–39), so the gap -1 joins the codes as the text "-1".
            Like the author's encoder, it sees the table being predicted: that table is
            given to the step before fitting (`held`).
  sample  — a fifth of the training rows drawn by Python's `random.sample` and set
            aside (lines 42–44); the model never sees them. The author's draw is
            unseeded; here it is seeded with the run's model seed (decision 01.11 a).
  model   — BaggingClassifier over KNeighborsClassifier, defaults otherwise (10
            neighbour models on bootstrap samples, 5 neighbours each), on
            the unscaled codes and numbers (lines 47–49, 62–65). The author's bagging is
            unseeded; here random_state is the model seed (decision 01.11 a). The
            author's n_jobs 4 becomes CES_N_JOBS; the bootstrap draws do not depend on it.

Strings are read as object columns, as pandas did when the script was written (20.10/7).

The author submits `predict` labels (lines 65, 72–73). Here the bagged neighbours' share
of the positive class is kept for the metric; the label of `predict` is that share
above one half.

Not carried over: the accuracy on the set-aside fifth (lines 75–80), the commented-out
ExtraTrees, gradient boosting and xgboost alternatives (lines 63, 67–70, 82–89),
unused imports (OneClassSVM, svm, RandomForest, xgboost), the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the positive share, predictions are labels at the training part's class
share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kilojoules/test-script"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "4"))


def _dates_and_gaps(df: pd.DataFrame) -> pd.DataFrame:
    df = df.astype({c: object for c in df.columns if pd.api.types.is_string_dtype(df[c])})
    df = df.drop(columns=['QuoteNumber'], errors='ignore').copy()
    df['Year'] = df['Original_Quote_Date'].apply(lambda x: int(str(x)[:4]))
    df['Month'] = df['Original_Quote_Date'].apply(lambda x: int(str(x)[5:7]))
    df['Week'] = df['Original_Quote_Date'].apply(lambda x: int(str(x)[8:10]))
    df = df.drop(['Original_Quote_Date'], axis=1)
    return df.fillna(-1)


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 15–39: dates, gaps, and text codes fitted on training and test rows together."""

    def __init__(self, held: Any = None) -> None:
        self.held = held

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        train = _dates_and_gaps(X)
        test = _dates_and_gaps(self.held) if self.held is not None else train
        self.encoders_ = {}
        for f in train.columns:
            if train[f].dtype == 'object':
                lbl = preprocessing.LabelEncoder()
                lbl.fit(np.unique(list(train[f].values) + list(test[f].values)))
                self.encoders_[f] = lbl
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _dates_and_gaps(X)
        for f, lbl in self.encoders_.items():
            df[f] = lbl.transform(list(df[f].values))
        return df


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = BaggingClassifier(KNeighborsClassifier(), n_jobs=N_JOBS, random_state=0)
    return Pipeline([("prepare", AuthorEncode()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test].drop(columns=[TARGET])
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__held=held)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X = prepare.fit_transform(train.drop(columns=[TARGET])).reset_index(drop=True)
    y = train[TARGET].reset_index(drop=True)
    # Lines 42-44: the author's rows are numbered from 0, as read_csv numbers them.
    rows = random.Random(model_seed).sample(list(X.index), int(0.2 * X.index.size))
    model.fit(X.drop(rows), y.drop(rows))
    probabilities = model.predict_proba(prepare.transform(held))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
