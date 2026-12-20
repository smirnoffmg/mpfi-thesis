"""CES adapter: Kaggle kernel rahulpawade/allstate-claims-severity-xgboost-regression (E70, 26.10.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of allstate-claims-severity-xgboost-regression.ipynb.

  encode — training and test rows together without id and loss (cells 6–7); every
           string column coded by a LabelEncoder fitted on all those rows, then the
           numeric columns after them (cells 9–13). Fitted on every row at once,
           training part first, as in `run`.
  model  — XGBRegressor with the library's defaults on the training rows' loss
           (cells 14–19).

Not carried over: head/shape cells (2, 3, 5, 10, 16, 21), the heatmap of gaps (8; there
are none), the submission file (20).

The author sets no seed (0 by default); here the run's model seed. With the defaults
(no subsampling) the seed changes nothing. Today's xgboost and pandas (20.10/7): the
defaults are those of xgboost 3.4.1 (hist trees), strings are read as str columns,
which select_dtypes(include=object) still selects.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rahulpawade/allstate-claims-severity-xgboost-regression"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Cells 6–13 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=["id"])
        df_obj = df.select_dtypes(include=["object", "str"]).copy()
        for i in df_obj.columns:
            df_obj[i] = LabelEncoder().fit_transform(df_obj[i])
        df_num = df.select_dtypes(include=np.number)
        return pd.concat([df_obj, df_num], axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncode()), ("model", XGBRegressor(n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
