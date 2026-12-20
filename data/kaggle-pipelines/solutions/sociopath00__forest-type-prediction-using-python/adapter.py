"""CES adapter: Kaggle kernel sociopath00/forest-type-prediction-using-python (E70, 05.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of forest-type-prediction-using-python.ipynb.

  features — Id dropped (cells 4, 14); every other column of the training table goes to
             the model as read, no scaling, encoding or filling.
  model    — RandomForestClassifier(n_estimators 300, class_weight 'balanced',
             random_state 42; cell 17), refitted on every training row (cell 22) and
             predicting the test rows (cell 23), which the submission writes (cells 25–26).

The author seeds the forest with 42; here the run's model seed replaces it. The author's
n_jobs=2 becomes CES_N_JOBS for fitting; the forest predicts on one thread (the runner's
`predict_forests_on_one_thread`), which only fixes the order of the trees' sum.

Not carried over: the listing of ../input (cell 1), the column list, describe and
null counts (cells 3, 5, 6), the plots (cells 8, 10, 12), and the 70/30 split with
random_state 42, its fit and printed accuracy (cells 16–20): the same forest object is
refitted on all rows in cell 22, so nothing of the first fit reaches the submission.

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

NAME = "sociopath00/forest-type-prediction-using-python"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def drop_id(data: pd.DataFrame) -> pd.DataFrame:
    """Cell 14."""
    return data.drop(columns=['Id'])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestClassifier(n_estimators=300, class_weight='balanced', n_jobs=N_JOBS, random_state=42)
    return Pipeline([("features", FunctionTransformer(drop_id)), ("model", forest)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
