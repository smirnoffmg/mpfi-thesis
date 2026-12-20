"""CES adapter: Kaggle kernel dparas01/forest-cover-prediction (E70, 20.10.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's model
re-expressed as an imblearn Pipeline; the notebook is not executed. Cell numbers are
those of forest-cover-prediction.ipynb.

  scale — StandardScaler on the seven distance and terrain columns, the rest (Id among
          them) passed after them (cells 9–22); the author fits the scaler on whatever
          table he predicts, the training rows when training and the test rows when
          predicting (cell 35), and so does this step.
  smote — SMOTE() over every training row (cells 23–25).
  model — RandomForestClassifier() with the library defaults on 80 % of the
          oversampled rows, train_test_split(test_size 0.2, random_state 100) (cells
          29–30); the rest only feeds the author's printed accuracy.

The author sets no seed for SMOTE or the forest, so his own runs differ; here the run's
model seed is given to both.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dparas01/forest-cover-prediction"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUMERIC = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
           "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points"]


class OwnScale(BaseEstimator, TransformerMixin):
    """Cells 15–21 and 35: the scaler is fitted on the very table it scales."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnScale":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        scaled = pd.DataFrame(StandardScaler().fit_transform(X[NUMERIC]), columns=NUMERIC, index=X.index)
        return pd.concat([scaled, X.drop(columns=NUMERIC)], axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("scale", OwnScale()), ("smote", SMOTE(random_state=0)),
                     ("model", RandomForestClassifier(random_state=0, n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    X, y = frame.loc[~test].drop(columns=[TARGET]), frame.loc[~test, TARGET]
    held = frame.loc[test].drop(columns=[TARGET])
    for _, step in pipeline.steps[:-1]:
        if hasattr(step, "fit_resample"):
            X, y = step.fit_resample(X, y)
        else:
            X, held = step.fit_transform(X, y), step.transform(held)
    x_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=100)
    model = pipeline.steps[-1][1]
    model.fit(x_train, y_train)
    predicted = model.predict(held)
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
