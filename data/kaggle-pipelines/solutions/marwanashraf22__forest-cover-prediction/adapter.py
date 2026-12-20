"""CES adapter: Kaggle kernel marwanashraf22/forest-cover-prediction (E70, 04.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of forest-cover-prediction.ipynb.

  features — every column but Id and the target (cells 7, 11).
  model    — RandomForestClassifier() with the library defaults (cell 9), fitted on
             75 % of the training rows, train_test_split(random_state 10) with the
             default test_size 0.25 (cell 8); the other 25 % only feed the author's
             printed accuracy (cell 10).

The author seeds the split (10, kept) but not the forest, so his own runs differ; here
the run's model seed is given to the forest (decision 01.11 a).

Not carried over: listing of input files and the looks at the tables (cells 0, 2–5),
the sample submission (cells 3–4), the unused imports of other models (cell 6), the
validation score (cell 10), the submission file (cells 12–15).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "marwanashraf22/forest-cover-prediction"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SPLIT_SEED = 10


def drop_id(X: pd.DataFrame) -> pd.DataFrame:
    """Cells 7 and 11."""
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
    return Pipeline([("features", FunctionTransformer(drop_id)),
                     ("model", RandomForestClassifier(random_state=0, n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    X, y = frame.loc[~test].drop(columns=[TARGET]), frame.loc[~test, TARGET]
    x_train, _, y_train, _ = train_test_split(X, y, random_state=AUTHOR_SPLIT_SEED)
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(frame.loc[test].drop(columns=[TARGET]))
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
