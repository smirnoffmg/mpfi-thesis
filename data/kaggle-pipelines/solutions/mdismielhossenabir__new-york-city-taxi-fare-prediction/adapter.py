"""CES adapter: Kaggle kernel mdismielhossenabir/new-york-city-taxi-fare-prediction (E70, 05.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of new-york-city-taxi-fare-prediction.ipynb.

  columns — on the training rows (fit): gaps in dropoff_longitude and dropoff_latitude
            filled with the training rows' medians (cell 6), then key, pickup_datetime
            and the target dropped (cell 8). On the rows predicted (transform): key
            dropped and the text columns left out by select_dtypes(exclude=object)
            (cell 12), which drops pickup_datetime; the test rows are not filled, a gap
            goes to xgboost as missing. Five columns stay: the four coordinates and
            passenger_count.
  model   — XGBRegressor with the library's defaults (cell 10), fitted on 80 % of the
            training rows; the other 20 % are held out by train_test_split with the
            author's fixed random_state 42 (cell 9) and only scored by the author.

Not carried over: the listing of input files and head/dtypes/isnull cells (0–5, 7), the
sample submission read only for display (3), the MSE and R² the author prints on the 20 %
split (11), the submission file (12).

The author sets no model seed: xgboost's default seed (0) is replaced by the run seed.
With the defaults (no subsampling) the seed changes nothing. Today's libraries (20.10/7):
xgboost 3.4.1 defaults (hist trees); pandas 3 reads text as str columns, which
select_dtypes(exclude=object) still leaves out.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mdismielhossenabir/new-york-city-taxi-fare-prediction"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FILLED = ("dropoff_longitude", "dropoff_latitude")


class AuthorColumns(BaseEstimator, TransformerMixin):
    """Cells 6 and 8 on the training rows, cell 12 on the rows predicted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorColumns":
        self.medians_ = {c: X[c].median() for c in FILLED}
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        self.fit(X)
        df = X.copy()
        for column, median in self.medians_.items():
            df[column] = df[column].fillna(median)
        return df.drop(["key", "pickup_datetime"], axis=1)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop("key", axis=1).select_dtypes(exclude=["object", "str"])


class AuthorSplitXGB(RegressorMixin, BaseEstimator):
    """Cells 9–10: XGBRegressor on the 80 % of train_test_split(random_state=42)."""

    def __init__(self, split_seed: int = 42, random_state: int = 0) -> None:
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorSplitXGB":
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=self.split_seed)
        self.model_ = XGBRegressor(random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("columns", AuthorColumns()), ("model", AuthorSplitXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline = pipeline.set_params(model__random_state=model_seed)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(np.sqrt(mean_squared_error(held[TARGET], predicted)))
    return RunResult(metric, held.index.to_numpy(), predicted)
