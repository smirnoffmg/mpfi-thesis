"""CES adapter: Kaggle kernel alexxanderlarko/extratreesclassifier (E70, 04.11.2026).

homesite-quote-conversion: whether a quote is bought. The author's script re-expressed
as a scikit-learn Pipeline; the script is not executed. Line numbers are those of
original/extratreesclassifier.py.

  sample   — 40 000 training rows drawn with replacement from numpy's global generator,
             unseeded in the original (lines 15–16); here seeded with the model seed
             (decision 01.11 a), in run(): a row draw, not a step of the Pipeline.
  features — Original_Quote_Date parsed into Year, Month and weekday and dropped
             (lines 21–39), gaps filled with -1 (lines 43–44), every text column label
             encoded with a LabelEncoder fitted on the sampled training rows and the test
             rows together (lines 48–54), QuoteNumber dropped (lines 58–59). As in the
             author's code the encoder sees the test part: the step is fitted on the
             sampled training rows and the holdout at once (`first_part` training rows).
  model    — ExtraTreesClassifier(n_estimators=580, max_features=168, criterion='entropy',
             min_samples_split=3, max_depth=30, min_samples_leaf=8) fitted on all sampled
             rows (lines 61–66); the positive-class probability of the holdout (line 70).

`X = train.ix[:, 0:299]` (line 61) takes all 299 feature columns. The train_test_split
of line 62 is never used: the model is fitted on the whole sample. Not carried over: the
printed column names and the submission file (lines 71–73).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2015; the label encoder takes the
-1 of a filled gap next to the strings and codes it first; n_jobs is CES_N_JOBS (the
forest does not depend on it). The run is the original's with np.random.seed and
random_state equal to the model seed, so at the same seed both draw the same rows.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "alexxanderlarko/extratreesclassifier"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
SAMPLE_ROWS = 40000

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 21–59 over the sampled training rows and the holdout together."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        df = df.copy()
        df['Date'] = pd.to_datetime(pd.Series(df['Original_Quote_Date']))
        df = df.drop('Original_Quote_Date', axis=1)
        df['Year'] = df['Date'].apply(lambda x: int(str(x)[:4]))
        df['Month'] = df['Date'].apply(lambda x: int(str(x)[5:7]))
        df['weekday'] = df['Date'].dt.dayofweek
        df = df.drop('Date', axis=1)
        df = df.fillna(-1)
        for f in df.columns:
            if df[f].dtype == 'object':
                df[f] = LabelEncoder().fit_transform(list(df[f].values))
        return df.drop('QuoteNumber', axis=1)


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
        ("features", AuthorFeatures()),
        ("model", ExtraTreesClassifier(n_estimators=580, max_features=168, criterion='entropy',
                                       min_samples_split=3, max_depth=30, min_samples_leaf=8,
                                       n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    rng = np.random.RandomState(model_seed)
    sample = train.loc[rng.choice(train.index.values, SAMPLE_ROWS)]
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([sample, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(sample)], sample[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(sample):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
