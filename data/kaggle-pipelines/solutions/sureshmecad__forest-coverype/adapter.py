"""CES adapter: Kaggle kernel sureshmecad/forest-coverype (E70, 04.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook fits six
models and writes one submission, from XGBoost (cells 180–181); that model is
re-expressed here as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of forest-coverype.ipynb.

  scale — kept as written, with the author's slips (cells 120, 125, 127, 129, 130):
          dist_hydr = sqrt(VDH² + HDH²) is added to the training rows; a StandardScaler
          is fitted on the first eleven columns (Id … Horizontal_Distance_To_Fire_Points)
          plus dist_hydr, and its first ten output columns are written into columns 1–10
          — one place to the right, so Elevation holds the scaled Id, Aspect the scaled
          Elevation, …, Horizontal_Distance_To_Fire_Points the scaled Hillshade_3pm — and
          dist_hydr is overwritten by the scaled Horizontal_Distance_To_Fire_Points
          (output column 10). Id stays raw and is a feature.
          The rows predicted on are not scaled at all (the author scales only `cover`);
          their dist_hydr is the training rows' unscaled dist_hydr, matched by row
          position (cell 120 assigns `cover`'s column to `test`, pandas aligns the
          index: test row i gets training row i, NaN past the training rows).
  model — XGBClassifier(max_depth=7), library defaults otherwise (cell 157), fitted on
          80 % of the training rows, train_test_split(test_size 0.2, random_state 4)
          (cell 133); the other fifth only feeds the author's printed accuracy.
          xgboost 3 takes classes 0…6: the labels are encoded before the fit and decoded
          after the prediction (old xgboost did the same inside, 20.10/7).

The author's split seed (4) stays fixed; xgboost's default seed (0) is replaced by the
run's model seed, which with the default subsample and colsample (1) changes nothing.

Not carried over: the EDA, skewness checks and plots (cells 0–119, 121–124, 128, 131),
the logistic regression, decision tree, random forest, KNN and naive Bayes models and
their scores (cells 134–155, 159–178), whose results the submission does not use; the
submission file (cell 181) and the hypothesis tests after it (cells 183–197).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sureshmecad/forest-coverype"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
# The booster is built inside the wrapper's fit; mpfi moves its depth by name (PPS).
MODEL_PARAMS = ("max_depth",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _dist_hydr(X: pd.DataFrame) -> pd.Series:
    return np.sqrt(X['Vertical_Distance_To_Hydrology']**2 + X['Horizontal_Distance_To_Hydrology']**2)


class AuthorScale(BaseEstimator, TransformerMixin):
    """Cells 120–130: the training rows are scaled (shifted one column), the predicted rows are not."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorScale":
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        cover = X.copy()
        cover['dist_hydr'] = _dist_hydr(cover)
        self.train_dist_ = cover['dist_hydr'].to_numpy()
        cover_new = cover.iloc[:, :11].copy()
        cover_new['dist_hydr'] = cover['dist_hydr']
        cover_new = StandardScaler().fit(cover_new).transform(cover_new)
        columns = cover.columns[1:11]
        cover = cover.astype({c: float for c in columns})
        cover[columns] = cover_new[:, 0:10]
        cover['dist_hydr'] = cover_new[:, 10]
        return cover

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        test = X.copy()
        aligned = np.full(len(test), np.nan)
        n = min(len(test), len(self.train_dist_))
        aligned[:n] = self.train_dist_[:n]
        test['dist_hydr'] = aligned
        return test


class AuthorXGB(ClassifierMixin, BaseEstimator):
    """Cells 133 and 157: XGBoost on the author's 80 % of the training rows."""

    def __init__(self, max_depth: int = 7, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=4)
        self.encoder_ = LabelEncoder().fit(y_train)
        self.classes_ = self.encoder_.classes_
        self.model_ = XGBClassifier(max_depth=self.max_depth, random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(X_train, self.encoder_.transform(y_train))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.encoder_.inverse_transform(self.model_.predict(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("scale", AuthorScale()), ("model", AuthorXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
