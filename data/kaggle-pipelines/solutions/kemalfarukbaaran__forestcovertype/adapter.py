"""CES adapter: Kaggle kernel kemalfarukbaaran/forestcovertype (E70, 01.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's one
submission (cells 9–16) re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of forestcovertype.ipynb.

  features — Id dropped, every other column of train.csv kept in its order (cell 4).
  model    — RandomForestClassifier(n_estimators 70), the rest library defaults
             (cell 9), fitted on 75 % of the training rows,
             train_test_split(random_state 40), default test share 0.25 (cells 8, 10);
             the other quarter only feeds the author's printed accuracy (cell 11).
             The submission predicts the test rows with this model (cell 13).

The author sets no seed for the forest, so his own runs differ; here the run's model
seed is given to it, as for dparas01/forest-cover-prediction.

Not carried over: the listing of the input directory and the sample submission
(cells 0–1), the correlations with the target (cell 3, printed only), the comparison of
nine default classifiers on an 80/20 split (cells 5–7: printed table, the submission
does not use it), the printed accuracy on the author's quarter (cell 11) and the
submission file (cells 14–16).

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

NAME = "kemalfarukbaaran/forestcovertype"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SPLIT_SEED = 40


def drop_id(data: pd.DataFrame) -> pd.DataFrame:
    """Cell 4."""
    return data.drop(columns=["Id"])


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
        ("features", FunctionTransformer(drop_id)),
        ("model", RandomForestClassifier(n_estimators=70, random_state=0, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    x_train, _, y_train, _ = train_test_split(
        features.loc[~test], frame.loc[~test, TARGET], random_state=AUTHOR_SPLIT_SEED
    )
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
