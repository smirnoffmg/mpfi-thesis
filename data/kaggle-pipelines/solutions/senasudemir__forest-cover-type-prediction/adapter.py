"""CES adapter: Kaggle kernel senasudemir/forest-cover-type-prediction (E70, 03.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook compares
seven classifiers, then writes two submissions: a random forest (submission1.csv,
cells 32–39) and a Keras network (submission2.csv, cells 40–59). Its conclusion
(cell 60) names the random forest "the most effective model", so the forest is carried
over (21.10/1; the network is also outside the protocol's libraries). It is re-expressed
here as an imblearn Pipeline; the notebook is not executed. Cell numbers are those of
forest-cover-type-prediction.ipynb.

  outliers — training rows whose Horizontal_Distance_To_Fire_Points is above the 0.97
             quantile of the training table are dropped, the bound itself kept
             (cells 23–24); the lower bound of cell 23 is never used. Test rows are kept.
  split    — the forest is fitted on 80 % of the kept rows,
             train_test_split(test_size 0.2, random_state 42) on Id-less features
             (cells 28, 32); the other fifth is not used by the submission.
  model    — RandomForestClassifier() with the library defaults (cell 32), predicting
             the test table without Id (cells 36–37).

The author does not seed the forest, so his own runs differ; here the run's model seed
is given to it (decision of 01.11 (a)). The split keeps the author's random_state 42.

Not carried over: EDA and plots (cells 7–20, 25–26), the comparison of seven
classifiers on the author's split (cells 29–30), whose results the submission does not
use; the Keras network and its submission (cells 40–59), not a model of the protocol's
libraries; reading sampleSubmission.csv and writing the submission (cells 34–35, 38–39).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "senasudemir/forest-cover-type-prediction"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
OUTLIER_COLUMN = "Horizontal_Distance_To_Fire_Points"


def drop_outliers(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Cells 23–24: the bound is the 0.97 quantile of the table being trained on."""
    kept = X[OUTLIER_COLUMN] <= X[OUTLIER_COLUMN].quantile(q=.97)
    return X.loc[kept], y.loc[kept]


def author_split(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Cell 32: the forest sees the first part of the author's 80/20 split."""
    x_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    return x_train, y_train


def drop_id(X: pd.DataFrame) -> pd.DataFrame:
    """Cells 28 and 36."""
    return X.drop(columns=['Id'])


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
        ("outliers", FunctionSampler(func=drop_outliers, validate=False)),
        ("features", FunctionTransformer(drop_id)),
        ("split", FunctionSampler(func=author_split, validate=False)),
        ("model", RandomForestClassifier(random_state=0, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
