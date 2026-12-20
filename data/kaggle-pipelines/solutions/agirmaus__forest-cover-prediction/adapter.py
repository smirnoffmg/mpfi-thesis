"""CES adapter: Kaggle kernel agirmaus/forest-cover-prediction (E70, 01.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of forest-cover-prediction.ipynb.

  prepare — Id dropped (cell 4); StandardScaler on the ten continuous columns (cells 10,
            30–32), followed by the forty soil types (cells 15, 33): the four wilderness
            areas are not in the author's table and the model never sees them. The
            author fits the scaler on whatever table he predicts, every training row when
            training (cell 30) and the test rows when predicting (cell 54), and so does
            this step.
  model   — KNeighborsClassifier(n_neighbors=6) on 80 % of the training rows,
            train_test_split(test_size 0.2, random_state 100) (cells 37, 48); the rest
            only feeds the author's printed reports. The submission (cells 55–59) is
            predicted by the last fitted `knn`, the six-neighbour one of cell 48, although
            the markdown of cell 49 says "We will take K = 1": the model carried over is
            the one the submission uses.

Not carried over: the EDA and plots (cells 5–28), the one-neighbour fits and reports
(cells 39–43, 47), the search over k (cells 45–46, its result only plotted), the
submission file (cells 56–59).

No randomness: the split's seed is the author's own and fixed, the neighbours have none,
so the model seed changes nothing.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "agirmaus/forest-cover-prediction"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

CONTINUOUS = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
              "Horizontal_Distance_To_Roadways", "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
              "Horizontal_Distance_To_Fire_Points"]
SOIL = [f"Soil_Type{i}" for i in range(1, 41)]


class OwnScale(BaseEstimator, TransformerMixin):
    """Cells 30–33 and 53–54: the scaler is fitted on the very table it scales."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnScale":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        present = [c for c in CONTINUOUS if c in X.columns]
        scaled = pd.DataFrame(StandardScaler().fit_transform(X[present]), columns=present, index=X.index)
        return pd.concat([scaled, X[[c for c in SOIL if c in X.columns]]], axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", OwnScale()), ("model", KNeighborsClassifier(n_neighbors=6))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    X, held = frame.loc[~test].drop(columns=[TARGET]), frame.loc[test].drop(columns=[TARGET])
    for _, step in pipeline.steps[:-1]:
        X, held = step.fit_transform(X), step.transform(held)
    model = pipeline.steps[-1][1]
    x_train, _, y_train, _ = train_test_split(X, frame.loc[~test, TARGET], test_size=0.2, random_state=100)
    model.fit(x_train, y_train)
    predicted = model.predict(held)
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
