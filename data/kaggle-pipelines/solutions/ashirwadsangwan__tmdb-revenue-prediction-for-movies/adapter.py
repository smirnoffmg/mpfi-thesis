"""CES adapter: Kaggle kernel ashirwadsangwan/tmdb-revenue-prediction-for-movies (E70).

tmdb-box-office-prediction: a film's worldwide revenue. The notebook's random forest
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of tmdb-revenue-prediction-for-movies.ipynb.

  prepare — runtime gaps filled forward from the previous row (cell 8 on train, cell 14
            on test, each part on its own and in its row order); status replaced by the
            first column of its one-hot table (cell 11 on train, cell 14 on test, each
            part encoded on its own: "Released" while that value is present); the four
            columns runtime, budget, popularity, status (cell 13).
  model   — RandomForestRegressor with library defaults (cell 16), fitted on the 90 %
            the author keeps after train_test_split(test_size=0.1, random_state=1)
            (cell 13); that split seed stays fixed, the forest takes the run seed.
            The test features are selected as runtime, popularity, budget, status
            (cell 14), so at prediction budget and popularity sit in each other's
            places; the author's scikit-learn matched columns by position, and this
            is kept.

The notebook writes three submissions — linear regression (cell 14), k-NN (cell 15) and
the forest (cell 16) — and names none as chosen; the last one is carried over (21.10/1).
Not carried over: EDA and plots (cells 4–7, 9, 10), the validation scores, the
submission files.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`fillna(method='ffill')` is `ffill()`; assigning the two-column one-hot table to status
takes its first column, as the author's pandas did (unverified, the same assumption as
the accepted skooch/xgboost); the forest predicts on a bare matrix, since scikit-learn
now refuses feature names in another order; RandomForestRegressor() has 100 trees now.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, the competition's own.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ashirwadsangwan/tmdb-revenue-prediction-for-movies"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FEATURES = ["runtime", "budget", "popularity", "status"]
TEST_ORDER = ["runtime", "popularity", "budget", "status"]


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 8, 11, 13 and 14: each part is prepared on its own, so nothing is fitted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["runtime"] = out["runtime"].ffill()
        out["status"] = pd.get_dummies(out["status"]).iloc[:, 0]
        return out[FEATURES]


class AuthorForest(RegressorMixin, BaseEstimator):
    """Cells 13 and 16: the forest on the author's 90 % split, predicting by position."""

    def __init__(self, valid_seed: int = 1, random_state: int = 0) -> None:
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorForest":
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.1, random_state=self.valid_seed)
        self.forest_ = RandomForestRegressor(random_state=self.random_state, n_jobs=N_JOBS)
        self.forest_.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest_.predict(X[TEST_ORDER].to_numpy(dtype=float))


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.square(np.log1p(y) - np.log1p(y0)))))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", AuthorPrepare()), ("model", AuthorForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = rmsle(frame.loc[test, TARGET].to_numpy(), predicted)
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
