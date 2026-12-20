"""CES adapter: Kaggle kernel alexandermelde/code-template-for-simple-regression-prediction (E70).

tmdb-box-office-prediction: a film's box-office revenue. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of code-template-for-simple-regression-prediction.ipynb.

  features — cell 4, kept as written: `prepare_data` on the training part and on the
             holdout apart (id as index; budget, original_language, popularity, runtime,
             status; pd.get_dummies; fillna(0)), then the two tables aligned with an outer
             join and fill 0, so a language or status seen only in the holdout becomes an
             all-zero column of the training rows. Like the author's two calls, it sees
             every row at once: the training part first, the holdout after (`first_part`).
  model    — cell 6: the training rows split in halves by train_test_split(test_size=0.5,
             random_state=56), the author's fixed seed; StandardScaler fitted on the first
             half; the target log-transformed and MinMax-scaled to (0, 1) on that half;
             KNeighborsRegressor with its defaults (5 neighbours, uniform weights) fitted on
             it; predictions inverted by the MinMax scaler and exp. The second half is only
             the author's validation (`val_rmsle_`, printed by the notebook).

Not transferred: the head() displays (cells 2, 4, 8) and the read-back of submission.csv
(cell 8); the submission is the predicted revenue of every holdout row (cell 8).

The model has no random step: the split seed is the author's and stays fixed, and the
nearest-neighbour search is exact, so the run's model seed changes nothing.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSLE
as the competition scores it, predictions are the revenue predicted for each holdout row.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "alexandermelde/code-template-for-simple-regression-prediction"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The neighbour count lives inside the wrapper; mpfi moves it by name (PPS).
MODEL_PARAMS = ("n_neighbors",)
SPLIT_SEED = kaggle.SPLIT_SEED

COLUMNS = ['budget', 'original_language', 'popularity', 'runtime', 'status']


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.set_index('id')
    df = df[COLUMNS]
    df = pd.get_dummies(df)
    return df.fillna(0)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cell 4: each part prepared apart, then aligned on the union of their columns."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        if cut >= len(X):
            return prepare_data(X)
        train, test = prepare_data(X.iloc[:cut]), prepare_data(X.iloc[cut:])
        train, test = train.align(test, join='outer', axis=1, fill_value=0)
        return pd.concat([train, test])


class HalfSplitKNN(RegressorMixin, BaseEstimator):
    """Cell 6: KNN on log revenue, fitted on the first half of a fixed split."""

    def __init__(self, n_neighbors: int = 5, val_size: float = 0.5, split_seed: int = 56) -> None:
        self.n_neighbors = n_neighbors
        self.val_size = val_size
        self.split_seed = split_seed

    def _inverse(self, y: np.ndarray) -> np.ndarray:
        return np.exp(self.y_scaler_.inverse_transform(np.reshape(y, (-1, 1))))

    def fit(self, X: Any, y: Any) -> "HalfSplitKNN":
        X_train, X_val, y_train, y_val = train_test_split(
            np.asarray(X), np.asarray(y).reshape(-1, 1), test_size=self.val_size,
            random_state=self.split_seed,
        )
        self.x_scaler_ = StandardScaler()
        X_train_scaled = self.x_scaler_.fit_transform(X_train)
        self.y_scaler_ = MinMaxScaler((0, 1))
        y_train_scaled = self.y_scaler_.fit_transform(np.log(y_train)).ravel()
        self.model_ = KNeighborsRegressor(n_neighbors=self.n_neighbors).fit(X_train_scaled, y_train_scaled)
        y_val_pred = self._inverse(self.model_.predict(self.x_scaler_.transform(X_val)))
        self.val_rmsle_ = float(np.sqrt(np.mean((np.log1p(y_val_pred) - np.log1p(y_val)) ** 2)))
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self._inverse(self.model_.predict(self.x_scaler_.transform(np.asarray(X)))).ravel()


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", HalfSplitKNN())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
