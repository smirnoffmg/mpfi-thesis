"""CES adapter: Kaggle kernel priyanshupadhi/forest-cover-type (E70, 03.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of forest-cover-type.ipynb.

  drop_id — Id dropped from the features (cell 1, `drop(columns=['Id', 'Cover_Type'])`
            for training, `drop(columns=['Id'])` for the test rows).
  model   — RandomForestClassifier(n_estimators 100, random_state 42) fitted on 80 % of
            the training rows, train_test_split(test_size 0.2, random_state 42) (cell 1);
            the other 20 % are never used (the author prints no score on them).

The author seeds the forest (42) and the split (42); here the run's model seed replaces
the forest's seed, the split keeps the author's 42.

Not carried over: the listing of /kaggle/input (cell 0) and the submission file (cell 1).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "priyanshupadhi/forest-cover-type"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def drop_id(X: pd.DataFrame) -> pd.DataFrame:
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
    return Pipeline([
        ("drop_id", FunctionTransformer(drop_id)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    X, y = frame.loc[~test].drop(columns=[TARGET]), frame.loc[~test, TARGET]
    x_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(frame.loc[test].drop(columns=[TARGET]))
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
