"""CES adapter: Kaggle kernel darisdzakwanhoesien2/loan-default-prediction-imperial-college-london (E70, 01.11.2026).

loan-default-prediction: the loss on a loan, 0–100, scored by MAE. The notebook's
XGBoost regressor re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of loan-default-prediction-imperial-college-london.ipynb.

  prepare — the author's preparation, kept as written and applied to each part apart, as
            the author does train (cells 4–8, 26) and test (cells 12–23, 26) apart:
            reduce_mem_usage (cell 2) narrows every numeric column by the part's own
            minimum and maximum — integers to int8/16/32, floats to float16 where they
            fit (lossy, kept); the text columns (the huge integers of f137, f138, …,
            which pandas reads as object, cells 6, 15) become float64 (cells 8, 23); gaps
            are filled with the part's own column means (cell 26: the holdout with its
            own means, as the author's test — kept); id is dropped (cell 27). Stateless:
            the training part is prepared once, whole, before the split below.
  split   — the first nine tenths of the prepared training rows, in their order, are
            fitted; the last tenth is the author's validation, used only for early
            stopping (cell 27). Done in `run`, since a Pipeline step cannot drop rows.
  model   — XGBRegressor(max_depth=10, n_estimators=1000, min_child_weight=0.5,
            colsample_bytree=0.8, subsample=0.8, eta=0.1, seed 42), eval_metric rmse,
            early stopping after 20 rounds on the last eval set, the validation tenth
            (cell 28; the training rows are the first eval set, as the author passes
            them); predict uses the best iteration (cell 29).
  float32 — a compatibility step, not the author's (20.10/7): the matrix as float32,
            which xgboost makes of it anyway, with +-inf as +-FLT_MAX. xgboost 3 refuses
            values past float32 (f391 and f627 reach 9e41 in all the competition's
            data; the holdout's float16 means overflow to inf, see below); xgboost
            1.1.1 and 1.2.1 take them as +inf and split above every finite value, and
            FLT_MAX keeps that order. The E71 original has the same patch.

Not carried over: the listing of input files (cell 0), info/head/NA prints (cells 3, 5,
7, 9, 11, 13–22, 24), the validation predictions Y_pred, which nothing reads (cell 29),
the submission file (cell 30) and the commented-out plots (cell 32). `train.fillna(-1)`
and `test.fillna(-1)` (cells 8, 23) are not assigned and change nothing; the loops that
set 'NA' strings of f137/f276 to -1 (cells 8, 23) find none, since read_csv already reads
NA as a gap — both carried over as nothing.

The author's code as written, on our parts: pandas averages a float16 column in float16,
so a part of more than 65504 rows (the training part, 80000) counts inf and fills its
gaps with 0 or leaves them (mean NaN), and the holdout (20000 rows) fills 190 columns with
inf (sum overflow) — kept, as the author's train and test had it at their sizes. The
author's 'NA' loops of cells 8 and 23 catch a read_csv artifact (gaps left as text in
mixed chunks of the huge-integer columns); in the E71 original 2 rows of f137 become -1,
the adapter's frame has gaps there, which moves f137's fill mean — no effect on the
predictions (E71). f419 is read as numbers in the author's holdout and narrowed to
float32; here it is text cast to float64 — the same after the float32 step.

On today's libraries (20.10/7): xgboost takes eval_metric and early_stopping_rounds on
the estimator, not in fit; the author's `seed=42` is random_state 42, and `eta` is
learning_rate (the same booster parameters); hist trees are xgboost 3's default. The
frame keeps the huge integers as str columns; they are taken as object, as the
author's pandas read them.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`,
regression, not stratified), metric MAE, as the competition scores it; predictions are
the predicted losses, as submitted.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load; its 19 columns of integers too large for int64
are kept as text (the same frame as rajvidoshi/loan-default-prediction-with-pca).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "darisdzakwanhoesien2/loan-default-prediction-imperial-college-london"
COMPETITION = "loan-default-prediction"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("f465", "f530", "f658")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 2, without the print."""
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    for col in df.columns:
        col_type = df[col].dtypes
        if col_type in numerics:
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
    return df


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 2, 4–8, 12–23 and 26 on the rows given, by their own statistics."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        df = reduce_mem_usage(df.copy())
        for col in df.dtypes[df.dtypes == object].index.values:
            df[col] = df[col].astype(np.float64)
        df = df.fillna(df.mean())
        return df.drop(columns=["id"], errors="ignore")


def float32_range(X: pd.DataFrame) -> pd.DataFrame:
    # xgboost 3 refuses values past float32 (f391, f627 reach 9e41; the holdout's float16
    # means overflow to inf); xgboost 1.1-1.2 took them as +-inf and split above every
    # finite value. +-FLT_MAX keeps that order, so the same trees can be grown.
    big = float(np.finfo(np.float32).max)
    return X.astype(np.float32).clip(lower=-big, upper=big)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    # Integers past 2**64 (f137, f138, …) are read as Python ints, which parquet cannot
    # hold; they are kept as their text.
    for column in frame.columns[frame.dtypes == object]:
        frame[column] = frame[column].map(lambda v: v if pd.isna(v) else str(v)).astype("str")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("prepare", AuthorPrepare()),
        ("float32", FunctionTransformer(float32_range)),
        ("model", XGBRegressor(max_depth=10, n_estimators=1000, min_child_weight=0.5,
                               colsample_bytree=0.8, subsample=0.8, learning_rate=0.1,
                               eval_metric="rmse", early_stopping_rounds=20,
                               random_state=AUTHOR_SEED, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(train.drop(columns=[TARGET]))
    loss = train[TARGET].to_numpy()
    cut = len(train) * 9 // 10
    x_fit, x_val = features.iloc[:cut], features.iloc[cut:]
    y_fit, y_val = loss[:cut], loss[cut:]
    model.fit(x_fit, y_fit, eval_set=[(x_fit, y_fit), (x_val, y_val)], verbose=False)
    predicted = model.predict(prepare.transform(held.drop(columns=[TARGET])))
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), np.asarray(predicted))
