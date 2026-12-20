"""CES adapter: Kaggle kernel joydeb28/forest-cover-type-prediction (E70, 05.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The script's model
re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers are
those of forest-cover-type-prediction.py.

  features — Id dropped, every other column of the table kept in its order (lines 11, 13).
  model    — RandomForestClassifier() with the library defaults, refitted on the whole
             training table (line 26), whose predictions are the submission (lines 27–31).

The author's sklearn still had `sklearn.cross_validation` (line 4), so it predates 0.20,
when the forest's default was 10 trees; the default became 100 in 0.22. Under 20.10/7 the
default of today's library (100) is taken, in the adapter and in the original alike.
The author seeds neither the forest nor the split; here the run's model seed goes to the
forest (01.11 a). The forest fits on CES_N_JOBS threads and predicts on one, so that two
runs of one seed sum the trees in the same order.

Not carried over: the 90/10 train_test_split, the forest fitted on its 90 % and the
classification report and accuracy on its 10 % (lines 16, 19–23): they only print, and
the refit of line 26 starts from scratch; the submission file (lines 30–31).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "joydeb28/forest-cover-type-prediction"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def drop_id(X: pd.DataFrame) -> pd.DataFrame:
    """Lines 11 and 13."""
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
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    pipeline.set_params(model__n_jobs=1)
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
