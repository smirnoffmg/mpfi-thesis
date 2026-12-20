"""CES adapter: Kaggle kernel guyko81/just-an-easy-solution (E70, 31.10.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of just-an-easy-solution.ipynb.

  encode — training and test rows together, every column but id and loss in the order of
           the table (cell 1); each string column replaced by its category codes,
           categories sorted over all those rows (cell 6). Fitted on every row at once,
           training part first, as in `run`.
  model  — xgboost on ln(loss) (cell 3, first line), predictions exp(·) (cell 12): eta
           0.01, subsample 0.5, colsample_bytree 0.5, max_depth 6, min_child_weight 3,
           1000 rounds, seed 0 (cell 8). The author's xgb.train is XGBRegressor here,
           the log and exp a TransformedTargetRegressor around it.

Not carried over: listing ../input (cell 1), the histogram and normal fit of ln(loss)
(cell 3 after its first line; plots only), feature importance and its plots (cell 10),
the submission file (cell 12; the predictions are returned instead).

The author's seed 0 is the run's model seed here; with subsample and colsample_bytree
0.5 the seed changes the trees. Today's xgboost (20.10/7): `reg:linear` is
`reg:squarederror`, its new name; the defaults are those of xgboost 3.4.1 (hist trees).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "guyko81/just-an-easy-solution"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The xgboost settings sit inside the target transform; mpfi moves them by path (PPS).
MODEL_PARAMS = ("regressor__max_depth", "regressor__min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Cells 1 and 6 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=["id", TARGET], errors="ignore").reset_index(drop=True)
        text = [c for c in out.columns if not pd.api.types.is_numeric_dtype(out[c])]
        for column in text:
            out[column] = out[column].astype("category").cat.codes
        return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    booster = XGBRegressor(
        learning_rate=0.01, subsample=0.5, colsample_bytree=0.5,
        objective="reg:squarederror", max_depth=6, min_child_weight=3,
        n_estimators=1000, random_state=0, n_jobs=N_JOBS,
    )
    model = TransformedTargetRegressor(
        regressor=booster, func=np.log, inverse_func=np.exp, check_inverse=False
    )
    return Pipeline([("encode", AuthorEncode()), ("model", model)])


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
