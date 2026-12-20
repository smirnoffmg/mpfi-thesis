"""CES adapter: Kaggle kernel titericz/giba-countvectorizer-d-lb-1-43 (E70, 04.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of giba-countvectorizer-d-lb-1-43.ipynb.

  strings — train and test rows joined (cell 1, `train.append(test)`), ID and target
            dropped; every value becomes round(log1p(x), 3) (cell 2) and then text,
            "0.0" as empty, the columns of a row joined into one string (cell 3): the
            first column without a separator, every next one followed by a space (so
            the first two columns run together — kept). The author's pandas sorted the
            columns when it appended a test frame whose columns came in another order
            (pandas 0.23: concat and append sort a non-aligned axis, as its release notes
            state; the author's pandas version is not recorded, unverified for his
            image), so the columns are taken in sorted order.
  counts  — CountVectorizer(lowercase, unigrams, max_df 0.99, min_df 2) over the train and
            test strings together (cell 4); its default token pattern splits a number at
            the point and drops one-character pieces — kept.
  model   — RandomForestRegressor(2222 trees, squared error, max_depth 10, max_features
            0.51) on log1p of the target (cells 1, 5); prediction expm1, cast to int as
            the submission does (cell 6).

Like the author's concatenation, the strings and the vectorizer are fitted on every row
at once, the training part first and the holdout after. The author fits the forest on
`train[:4459,:]`, the size of Kaggle's train; here on the rows of the training part (the
same patch in the E71 original, 02.11 e). The author sets no seed for the forest; the
run's model seed goes to it (01.11 a). `criterion='mse'` is today's 'squared_error' and
`np.int` is int (20.10/7). Not carried over: printing, gc calls and the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSLE
(the competition's), predictions are the submitted values.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "titericz/giba-countvectorizer-d-lb-1-43"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The forest sits inside the log-target wrapper, out of mpfi's own reach.
MODEL_PARAMS = ("regressor__max_depth", "regressor__max_features")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorStrings(BaseEstimator, TransformerMixin):
    """Cells 1–3: a row of rounded log values as one string."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorStrings":
        return self

    def transform(self, X: pd.DataFrame) -> pd.Series:
        train = X.drop(columns=["ID", TARGET], errors="ignore")
        train = train[sorted(train.columns)].reset_index(drop=True)
        for i in train.columns:
            train[i] = np.round(np.log1p(train[i]), decimals=3)
        tmp = train[train.columns[0]].apply(str)
        tmp[tmp == '0.0'] = ''
        CV = pd.DataFrame()
        CV['features'] = tmp
        for feat in train.columns[1:]:
            tmp = train[feat].apply(str)
            tmp[tmp == '0.0'] = ''
            CV['features'] = CV['features'] + tmp + ' '
        return CV['features']


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestRegressor(n_estimators=2222, criterion='squared_error', max_depth=10,
                                   max_features=0.51, n_jobs=N_JOBS, random_state=0)
    model = TransformedTargetRegressor(regressor=forest, func=np.log1p, inverse_func=np.expm1,
                                       check_inverse=False)
    return Pipeline([
        ("strings", AuthorStrings()),
        ("counts", CountVectorizer(lowercase=True, ngram_range=(1, 1), max_df=0.99, min_df=2)),
        ("model", model),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[:len(train), :], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):, :]).astype(int)
    metric = np.sqrt(mean_squared_log_error(held[TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
