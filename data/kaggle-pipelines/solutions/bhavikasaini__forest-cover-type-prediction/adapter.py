"""CES adapter: Kaggle kernel bhavikasaini/forest-cover-type-prediction (E70, 03.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of forest-cover-type-prediction.ipynb.

  drop  — Id (and the target) dropped from the features (cell 3, cell 5 for test).
  model — RandomForestClassifier(n_estimators=90), otherwise library defaults, fitted on
          75 % of the training rows, train_test_split(random_state=42) with the default
          test size (cell 3); the other 25 % only feed the author's printed score (cell 4).

The author sets no seed for the forest, so his own runs differ; here the run's model
seed is given to it (decision 01.11 (a)).

Not carried over: listing of the input folder (cell 0), describe() (cell 2), the printed
score on the author's 25 % (cell 4), the submission file (cells 6–7; its Id is the test
row number plus 15121, which is right only for Kaggle's test.csv).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "bhavikasaini/forest-cover-type-prediction"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class DropId(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropId":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=["Id"])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("drop", DropId()),
                     ("model", RandomForestClassifier(n_estimators=90, random_state=0, n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    X, y = frame.loc[~test].drop(columns=[TARGET]), frame.loc[~test, TARGET]
    x_train, _, y_train, _ = train_test_split(X, y, random_state=AUTHOR_SPLIT_SEED)
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(frame.loc[test].drop(columns=[TARGET]))
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
