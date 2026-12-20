"""CES adapter: Kaggle kernel kknest/myscrip-with-feature-selection (E70).

homesite-quote-conversion: whether a quote is converted into a purchase. The script's
model re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers
are those of original/myscrip-with-feature-selection.py.

  prepare — lines 24–46: month and weekday of Original_Quote_Date as zero-padded strings
            ('%m', '%w'), the date itself dropped; every gap filled with -1; each text
            column (object in the training part) label-encoded over the values of training
            and test rows together, as the author fits the encoder on train + test. The
            author's np.unique over a list of strings and -1 makes numpy cast the list to
            text, so -1 is encoded as the string '-1'; the adapter does the same.
            QuoteNumber is dropped (line 50); the columns keep the author's order.
  select  — lines 55–85: a RandomForestClassifier with default settings (today 100 trees)
            fitted on all features; the features whose importance exceeds the mean
            importance are kept, in column order.
  model   — lines 100–105: RandomForestClassifier(n_estimators=500) on the kept features.

Seeds: the author seeds neither forest; both take the run's seed (01.11 a). Both forests
fit on CES_N_JOBS threads and predict on one (ces_runner.adapter).
Not carried over: the printed shapes, the commented-out ranking and plot (lines 70–77,
90–97), the unused std of the trees' importances (line 63) and the submission file.
The author submits rf.predict labels to a ROC AUC competition; the adapter scores the
forest's probabilities (labels at the class share for churn, 20.10/5).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), ROC AUC.
Data: the competition's training frame as check-data built it (E65, 100 000 rows),
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kknest/myscrip-with-feature-selection"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
MODEL_PARAMS = ("model__min_samples_leaf", "model__max_features")
SPLIT_SEED = kaggle.SPLIT_SEED
DATE = "Original_Quote_Date"
KEY = "QuoteNumber"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Lines 24–50 over training and test rows together; text columns judged on the first part."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if _text(X[c])})
        typed = pd.to_datetime(df[DATE])
        df["month"] = typed.apply(lambda x: x.strftime("%m"))
        df["day_of_week"] = typed.apply(lambda x: x.strftime("%w"))
        df = df.drop(columns=[DATE, KEY]).fillna(-1)
        first = df.iloc[: self.first_part or len(df)]
        for f in df.columns:
            if first[f].dtype == object:
                values = df[f].map(str)
                df[f] = np.searchsorted(np.unique(values.to_numpy()), values.to_numpy())
        return df


class MeanImportanceSelector(BaseEstimator, TransformerMixin):
    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "MeanImportanceSelector":
        clf = RandomForestClassifier(random_state=self.random_state, n_jobs=N_JOBS).fit(X, y)
        importances = clf.feature_importances_
        self.columns_ = [c for c, v in zip(X.columns, importances) if v > importances.mean()]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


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
        ("prepare", AuthorPrepare()),
        ("select", MeanImportanceSelector()),
        ("model", RandomForestClassifier(n_estimators=500, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.set_params(prepare__first_part=len(train))
    features = pipeline[:1].fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[: len(train)], features.iloc[len(train):]
    pipeline[1:].fit(fit_rows, train[TARGET].to_numpy())
    probabilities = pipeline[1:].predict_proba(held_rows)[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
