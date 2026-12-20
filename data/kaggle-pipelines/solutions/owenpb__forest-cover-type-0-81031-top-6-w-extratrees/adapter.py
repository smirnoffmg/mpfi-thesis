"""CES adapter: Kaggle kernel owenpb/forest-cover-type-0-81031-top-6-w-extratrees (E70, 05.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's submitted
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of forest-cover-type-0-81031-top-6-w-extratrees.ipynb.

  features — Id dropped (cell 10) and the nine arithmetic features of cell 43 (total
             distance to hydrology, sums and differences of elevation, hydrology, fire
             points and roadways), the same formulas the author applies to the test
             table in cell 94; nothing is fitted.
  model    — ExtraTreesClassifier(n_estimators=400, criterion='entropy',
             max_depth=None, min_samples_leaf=1) on every training row, unscaled
             (cell 93), predicting the classes (cell 94).

The submission (cell 98) is etc_best_model_2_predictions.csv, which the author made
"on local machine with ExtraTreesClassifier" and loaded from a dataset; the notebook
writes the file of that name from etc_best_model_2 (cells 93–95), so that model is
carried over (21.10/1, 05.11 x). The author seeds no forest; the run's model seed is
the forest's random_state (01.11 a).

Not carried over, none of it reaching the submission: EDA and plots (cells 6–41), the
30 % validation split, the scaler and the ten grid searches in nine sections (logistic
regression, SVC, KNN, decision tree, random forest, XGBoost, AdaBoost, LightGBM, two
ExtraTrees grids; cells 48–85) whose winner's settings the author typed into cell 93, and
the scaled ExtraTrees of cells 89–91 (a submission file the author did not submit).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet (sha256 f51ed26f85fc4099ea80898291ee5f67a534e6476cc1614c3b7c09bc6134d9b3).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "owenpb/forest-cover-type-0-81031-top-6-w-extratrees"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 10 and 43 (cell 94 for the test table)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(["Id"], axis=1)
        df['Total_Distance_To_Hydrology'] = (df['Vertical_Distance_To_Hydrology']**2 + df['Horizontal_Distance_To_Hydrology']**2)**0.5
        df['Elevation_Plus_Vertical_Hydrology'] = df['Elevation'] + df['Vertical_Distance_To_Hydrology']
        df['Elevation_Minus_Vertical_Hydrology'] = df['Elevation'] - df['Vertical_Distance_To_Hydrology']
        df['Hydrology_Plus_Fire_Points'] = df['Horizontal_Distance_To_Hydrology'] + df['Horizontal_Distance_To_Fire_Points']
        df['Hydrology_Minus_Fire_Points'] = df['Horizontal_Distance_To_Hydrology'] - df['Horizontal_Distance_To_Fire_Points']
        df['Hydrology_Plus_Roadways'] = df['Horizontal_Distance_To_Hydrology'] + df['Horizontal_Distance_To_Roadways']
        df['Hydrology_Minus_Roadways'] = df['Horizontal_Distance_To_Hydrology'] - df['Horizontal_Distance_To_Roadways']
        df['Fire_Points_Plus_Roadways'] = df['Horizontal_Distance_To_Fire_Points'] + df['Horizontal_Distance_To_Roadways']
        df['Fire_Points_Minus_Roadways'] = df['Horizontal_Distance_To_Fire_Points'] - df['Horizontal_Distance_To_Roadways']
        return df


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
        ("features", AuthorFeatures()),
        ("model", ExtraTreesClassifier(n_estimators=400, criterion='entropy', max_depth=None,
                                       min_samples_leaf=1, random_state=0, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    # On threads the trees' sum of probabilities differs in the last bit between two runs of one seed.
    pipeline.set_params(model__n_jobs=1)
    predicted = pipeline.predict(features.loc[test])
    metric = accuracy_score(frame.loc[test, TARGET], predicted)
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
