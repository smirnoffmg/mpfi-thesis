"""CES adapter: Kaggle kernel funxexcel/p1-base-solution-linear-regression-yt (E70, 04.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's linear regression re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of p1-base-solution-linear-regression-yt.ipynb.

  outliers — training rows with y above Q3 + 1.5·IQR of the training target dropped
             (cells 10–13); the whisker is computed on the training part, as the author
             computes it on his train (02.11 c: a filter from the training target).
  split    — ID and y off (cell 16); 80/20 train_test_split with the author's fixed
             random_state 42 (cell 18); the model sees the 80 %, as the author's does.
  encode   — OrdinalEncoder on the text columns, unknown categories NaN, fitted on the
             80 % and written back in place, so the column order stays (cells 20–25).
  impute   — SimpleImputer(median) fitted on the 80 % (cells 27–28).
  scale    — StandardScaler (cells 30–31).
  select   — SelectKBest(mutual_info_regression, k 30) (cells 33–34). The author leaves
             mutual_info_regression unseeded (its jitter of continuous features draws
             from a fresh generator); here it takes the run's model seed (01.11 a).
  model    — LinearRegression (cells 36–39), its prediction on the holdout is the
             submission's y (cell 43).

Not carried over: listing of /kaggle/input (cell 1), head/info/box plot (cells 6–9, 14),
printing of the whisker and outlier index (cells 10–11), R² on the author's train and
validation part (cells 39, 41: only printed), writing the submission file (cell 45).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "funxexcel/p1-base-solution-linear-regression-yt"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
VALID_SEED = 42


class InPlaceOrdinal(BaseEstimator, TransformerMixin):
    """Cells 24–25: text columns replaced by their codes where they stand."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "InPlaceOrdinal":
        self.columns_ = X.select_dtypes(exclude="number").columns
        self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        self.encoder_.fit(X[self.columns_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out[self.columns_] = self.encoder_.transform(X[self.columns_])
        return out


class MutualInfoTopK(BaseEstimator, TransformerMixin):
    """Cells 33–34: SelectKBest on mutual information, with the run's seed for its jitter."""

    def __init__(self, k: int = 30, random_state: int = 0) -> None:
        self.k = k
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "MutualInfoTopK":
        score = partial(mutual_info_regression, random_state=self.random_state)
        self.selector_ = SelectKBest(score, k=self.k).fit(X, y)
        return self

    def transform(self, X: Any) -> Any:
        return self.selector_.transform(X)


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
        ("encode", InPlaceOrdinal()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", MutualInfoTopK(k=30)),
        ("model", LinearRegression()),
    ])


def _without_outliers(train: pd.DataFrame) -> pd.DataFrame:
    q1, q3 = train[TARGET].quantile(0.25), train[TARGET].quantile(0.75)
    upper_whisker = q3 + 1.5 * (q3 - q1)
    return train.drop(train[train[TARGET] > upper_whisker].index)


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = _without_outliers(frame.loc[~test]), frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    X, y = train.drop(columns=[TARGET, "ID"]), train[TARGET]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=VALID_SEED)
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(held.drop(columns=[TARGET, "ID"]))
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
