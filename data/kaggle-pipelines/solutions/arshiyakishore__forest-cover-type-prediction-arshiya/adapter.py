"""CES adapter: Kaggle kernel arshiyakishore/forest-cover-type-prediction-arshiya (E70, 03.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's last
submission re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of forest-cover-type-prediction-arshiya.ipynb.

  scale — Id dropped (cells 8–9), StandardScaler fitted on every training row and
          applied to them (cells 10–13). The author predicts the test table with Id
          dropped and not scaled (cell 27), so the forest trained on scaled columns
          sees the raw ones at prediction; this step does the same: its transform
          leaves the rows it is given unscaled.
  model — RandomForestClassifier(n_estimators=90), otherwise library defaults (cell 25),
          fitted on 70 % of the scaled training rows, train_test_split(test_size 0.3,
          random_state 101) (cell 14); the other 30 % only feeds the author's printed
          scores (cells 18–20, 26).

The notebook writes two submissions to the same file, k-nearest neighbours with k = 1
(cells 17, 22–24) and then the forest (cells 25, 27–29); the last one is carried over
(21.10/1). Not carried over: data inspection (cells 0, 2–6), the search over k and its
plot (cells 15–16), the neighbours model and its report (cells 17–24), the submission
file. The author seeds neither the forest nor anything else, so his own runs differ;
here the run's model seed is given to the forest (decision 01.11 (a)).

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
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "arshiyakishore/forest-cover-type-prediction-arshiya"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class ScaleTrainingOnly(BaseEstimator, TransformerMixin):
    """Cells 9–13 and 27: training rows are scaled, rows to predict are only stripped of Id."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ScaleTrainingOnly":
        self.scaler_ = StandardScaler().fit(X.drop(columns=["Id"]))
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        features = X.drop(columns=["Id"])
        self.scaler_ = StandardScaler().fit(features)
        return pd.DataFrame(self.scaler_.transform(features), columns=features.columns)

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
    return Pipeline([("scale", ScaleTrainingOnly()),
                     ("model", RandomForestClassifier(n_estimators=90, random_state=0, n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test].reset_index(drop=True)
    X, y = train.drop(columns=[TARGET]), train[TARGET]
    held = frame.loc[test].drop(columns=[TARGET])
    for _, step in pipeline.steps[:-1]:
        X, held = step.fit_transform(X, y), step.transform(held)
    x_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=101)
    model = pipeline.steps[-1][1]
    model.fit(x_train, y_train)
    predicted = model.predict(held)
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
