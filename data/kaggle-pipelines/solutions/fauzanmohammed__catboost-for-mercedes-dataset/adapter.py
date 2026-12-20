"""CES adapter: Kaggle kernel fauzanmohammed/catboost-for-mercedes-dataset (E70, 31.10.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of catboost-for-mercedes-dataset.ipynb.

  encode — ID dropped (cell 15); the eight text columns X0–X6, X8 replaced in place by
           OrdinalEncoder codes (unknown values -1), fitted on the training rows only
           (cell 17); the other columns keep their order.
  model  — CatBoostRegressor with every setting at its default (cell 22): 1000
           iterations, RMSE, learning rate chosen by CatBoost from the data size.

The author sets no seed; CatBoost's default random_seed is 0, so his runs repeat. Here
the run's model seed is given as random_seed. Threads: CES_N_JOBS (the author's default
is all cores). Training log and catboost_info files are switched off; they do not touch
the model.

Not carried over: the walk over /kaggle/input (cell 3), `pip install pyforest` and its
lazy imports (cell 5; nothing of it reaches the model), the display of the tables
(cells 6–7), model.best_score_ (cell 23, no validation set) and the submission file
(cells 25–28). Libraries are today's (20.10/7); the author's versions are not recorded.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "fauzanmohammed/catboost-for-mercedes-dataset"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"
CATEGORICAL_COLS = ['X0', 'X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X8']

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorEncoding(BaseEstimator, TransformerMixin):
    """Cells 15 and 17: ID out, the text columns as ordinal codes in their own places."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncoding":
        self.ohe_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.ohe_.fit(X[CATEGORICAL_COLS])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=[ID], errors="ignore").copy()
        codes = self.ohe_.transform(X[CATEGORICAL_COLS])
        for i, col in enumerate(CATEGORICAL_COLS):
            X[col] = codes[:, i]
        return X


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = CatBoostRegressor(random_seed=0, thread_count=N_JOBS, logging_level='Silent',
                              allow_writing_files=False)
    return Pipeline([("encode", AuthorEncoding()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params()
              if k.endswith(("random_state", "random_seed"))}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = np.asarray(pipeline.predict(held.drop(columns=[TARGET])))
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
