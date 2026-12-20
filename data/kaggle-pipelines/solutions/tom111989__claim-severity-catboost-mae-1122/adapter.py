"""CES adapter: Kaggle kernel tom111989/claim-severity-catboost-mae-1122 (E70, 04.11.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's final model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of claim-severity-catboost-mae-1122.ipynb.

  types — the author's reduce_mem_usage (cells 1–2), applied to each table apart as the
          author reads train and test apart: integers to the smallest int type, floats to
          float16 where the column's range fits (cont1–cont14 do), text to category; id
          dropped (cell 2).
  model — the final model (cells 56–63): the training rows' loss through the same
          reduction (float16 if it fits, float32 otherwise), log1p (cell 9); rows with
          log1p(loss) < 1 dropped (cell 12, a filter on the training part's target, 02.11 c);
          CatBoostRegressor(iterations=5000, loss_function='MAE', random_seed) with
          cat1–cat116 as categorical features (cells 13, 59–61), fitted on all remaining
          training rows; predictions expm1 of the model's output (cell 63).

Not carried over: shape, null, describe, skew and plot cells (3, 4, 6, 8, 10, 14, 15, 25,
28, 52, 55, 65); the two validation models of cells 17–30 and 46–53 (fitted on a random
four fifths, scored on the rest, then discarded: the final model of cell 61 does not use
them); the commented-out tuning (32–40, 49); the model file (62) and the submission (64–66).
Cell 44 would replace categories found only in train or only in test by 'null', but it
selects columns of dtype object and reduce_mem_usage has made them category, so it selects
none and changes nothing (the same in the E71 run of the original); not carried over.
The author's test frame keeps an all-NaN loss column after the 130 features (cells 42, 57,
63); the model reads its features by position, so predicting without it is the same.

Processing unit: the author trains with task_type='GPU' (Kaggle GPU kernel). The CES
runner and the E71 check have no GPU, so both the adapter and the original train on CPU,
CatBoost's default. CatBoost's documented CPU/GPU differences under its defaults
(border_count 254 vs 128, bootstrap MVS with subsample 0.8 vs Bayesian, model_size_reg on
vs off, CTR types) are listed in original-env/patches.md.

The author's seed (random_seed=101) is the run's model seed. Today's pandas (20.10/7):
strings are read as str columns; they are made object first, as the author's pandas read
them, so that reduce_mem_usage turns them into category.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tom111989/claim-severity-catboost-mae-1122"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The CatBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("iterations", "depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 1, without its prints."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        else:
            df[col] = df[col].astype('category')
    return df


class AuthorTypes(BaseEstimator, TransformerMixin):
    """Cells 1–2 over the table given: the author reduces train and test each on its own."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorTypes":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        return reduce_mem_usage(df.copy()).drop(columns=["id"], errors="ignore")


class LogLossCatBoost(RegressorMixin, BaseEstimator):
    """Cells 9, 12, 13 and 59–63: CatBoost on log1p(loss) without the rows below 1, expm1 out."""

    def __init__(self, iterations: int = 5000, depth: int = 6, random_state: int = 0) -> None:
        self.iterations = iterations
        self.depth = depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "LogLossCatBoost":
        loss = reduce_mem_usage(pd.DataFrame({TARGET: np.asarray(y)}))[TARGET]
        log_loss = np.log1p(loss).to_numpy()
        keep = ~(log_loss < 1)
        cat_var = [c for c in X.columns if not pd.api.types.is_float_dtype(X[c])]
        self.model_ = CatBoostRegressor(iterations=self.iterations, depth=self.depth,
                                        random_seed=self.random_state, loss_function='MAE',
                                        thread_count=N_JOBS, verbose=0, allow_writing_files=False)
        self.model_.fit(X[keep], log_loss[keep].astype(np.float64), cat_features=cat_var)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.expm1(self.model_.predict(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("types", AuthorTypes()), ("model", LogLossCatBoost())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
