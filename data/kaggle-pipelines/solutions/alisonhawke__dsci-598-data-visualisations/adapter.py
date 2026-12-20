"""CES adapter: Kaggle kernel alisonhawke/dsci-598-data-visualisations (E70, 01.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's one model
and submission (cells 42–46) re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of dsci-598-data-visualisations.ipynb.

  features — Id dropped, every other column of train.csv kept in its order (cell 30,
             `train.iloc[:, 1:]`; cell 42 takes Cover_Type off; cell 42 drops Id from
             test.csv).
  model    — RandomForestClassifier(n_estimators 1000, bootstrap True, oob_score True),
             the rest library defaults (cell 44), fitted on every training row (cell 42
             names them X_test, y_test, but they are train.csv). The submission predicts
             the test rows with it (cell 46); the author reads test.csv as strings
             (cell 3) and predicts on `test_df.values`, which the forest casts to
             float32, the same values as the numbers here.

The author sets no seed for the forest, so his own runs differ; here the run's model
seed is given to it (decision of 01.11 (a), as for dparas01/forest-cover-prediction).

Not carried over: the shape, head, class count, gap and describe printouts (cells 4,
6–17, 23, 25), the correlation listing and plot (cells 19, 21), the commented-out
attempt to undo the one-hot encoding (cells 24, 26), the scatter plots, histograms and
bar charts (cells 31–39), the forest's training accuracy and OOB score (cell 45, printed
only), the submission file (cell 46) and the impurity and permutation importances
(cells 48–52, printed and plotted, the model is not refitted on them).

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

NAME = "alisonhawke/dsci-598-data-visualisations"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def drop_id(data: pd.DataFrame) -> pd.DataFrame:
    """Cells 30 and 42."""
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
        ("model", RandomForestClassifier(n_estimators=1000, bootstrap=True, oob_score=True,
                                         random_state=0, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
