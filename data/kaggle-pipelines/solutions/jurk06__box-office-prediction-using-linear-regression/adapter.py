"""CES adapter: Kaggle kernel jurk06/box-office-prediction-using-linear-regression (E70).

tmdb-box-office-prediction: a film's worldwide revenue. The notebook's linear regression
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of box-office-prediction-using-linear-regression.ipynb.

  select — budget, popularity and runtime (cells 11, 17).
  fill   — gaps filled with the column means of the table being filled (cells 5, 8): the
           training part with its own means, the holdout with the holdout's own means, as
           the author fills train and test apart.
  model  — LinearRegression with default settings (cells 13–14), fitted on 65 % of the
           training rows: the author's train_test_split(test_size=0.35) (cell 12) is
           unseeded and here takes the run's model seed (01.11 a). The other 35 % only feed
           the author's printed MAE and MSE (cells 15, 21–22), not the submitted model.
  submit — predictions for the test rows (cells 18–20, submission.csv).

Not carried over: the directory listing, head/info/isnull prints and the correlation
heatmap (cells 0–4, 6, 9, 16); the validation MAE/MSE (cells 15, 21–22); the second
submission (cells 23–29), a LogisticRegression fitted on the revenue as class labels and
written to submission1.csv. The kernel is titled "Using Linear Regression", so the model
the author named is the one carried over (21.10/1), as skooch/xgboost carried over the
model its title names.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`); RMSLE on the
predictions clipped at zero (the linear model can go below zero; RMSLE is undefined
there), the predictions themselves returned unclipped, as the author submits them.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jurk06/box-office-prediction-using-linear-regression"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
FEATURES = ["budget", "popularity", "runtime"]


class Select(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "Select":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[FEATURES]


class OwnMeanFill(BaseEstimator, TransformerMixin):
    """Cells 5 and 8: each table filled with its own column means, nothing learnt in fit."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMeanFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(X.mean())


class SplitLinearRegression(RegressorMixin, BaseEstimator):
    """Cells 12–14: LinearRegression on the 65 % that train_test_split keeps for training."""

    def __init__(self, test_size: float = 0.35, random_state: int = 0) -> None:
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SplitLinearRegression":
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        self.model_ = LinearRegression().fit(X_train, y_train)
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
    return Pipeline([
        ("select", Select()),
        ("fill", OwnMeanFill()),
        ("model", SplitLinearRegression()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    truth = frame.loc[test, TARGET].to_numpy()
    metric = np.sqrt(metrics.mean_squared_log_error(truth, np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
