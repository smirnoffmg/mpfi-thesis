"""CES adapter: Kaggle kernel sanjusrivatsa9/capstone-project (E70, 06.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook grid-searches
eight models on its own 80/20 split (cells 27–55), then fits one ExtraTrees with the
settings the author picked from them on all training rows twice — on scaled columns
(cells 60–63, et_best_model_1_predictions.csv) and on the raw columns (cells 64–66,
et_best_model_2_predictions.csv). The author names the extra trees with 200 trees and
one sample per leaf as his choice (cell 58); both submissions are that model, so the
last one, on the raw columns, is carried over (21.10/1). It is re-expressed here as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
capstone-project.ipynb.

  features — Id dropped (cell 8; cell 65 for the test rows); the nine sums, differences
             and the Euclidean distance to hydrology of cell 22, added to training and
             test rows alike (cell 65).
  model    — ExtraTreesClassifier(n_estimators=200, criterion='entropy', max_depth=None,
             min_samples_leaf=1) fitted on every training row (cell 64), predict on the
             test rows (cell 65). The author sets no seed; here the run's model seed is
             given to it (01.11 a).

Not carried over: the EDA and plots (cells 5–18), the split, scaling and the grid
searches of logistic regression, decision tree, random forest, k-NN, SVC, XGBoost and
two extra-trees searches with their validation scores (cells 25–57) — their results reach
neither submission, the final settings are typed in by hand (cell 60/64); the scaled
extra trees and its submission (cells 60–63); the feature importances (cells 62, 65) and
the submission file (cell 66).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet (sha256 f51ed26f85fc4099ea80898291ee5f67a534e6476cc1614c3b7c09bc6134d9b3).
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sanjusrivatsa9/capstone-project"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def add_features(forest_df: pd.DataFrame) -> pd.DataFrame:
    """Cells 8 and 22 (cell 65 for the test rows)."""
    forest_df = forest_df.drop(columns=["Id"])
    forest_df['Total_Distance_To_Hydrology'] = (forest_df['Vertical_Distance_To_Hydrology']**2 + forest_df['Horizontal_Distance_To_Hydrology']**2)**0.5

    forest_df['Elevation_Plus_Vertical_Hydrology'] = forest_df['Elevation'] + forest_df['Vertical_Distance_To_Hydrology']
    forest_df['Elevation_Minus_Vertical_Hydrology'] = forest_df['Elevation'] - forest_df['Vertical_Distance_To_Hydrology']

    forest_df['Hydrology_Plus_Fire_Points'] = forest_df['Horizontal_Distance_To_Hydrology'] + forest_df['Horizontal_Distance_To_Fire_Points']
    forest_df['Hydrology_Minus_Fire_Points'] = forest_df['Horizontal_Distance_To_Hydrology'] - forest_df['Horizontal_Distance_To_Fire_Points']

    forest_df['Hydrology_Plus_Roadways'] = forest_df['Horizontal_Distance_To_Hydrology'] + forest_df['Horizontal_Distance_To_Roadways']
    forest_df['Hydrology_Minus_Roadways'] = forest_df['Horizontal_Distance_To_Hydrology'] - forest_df['Horizontal_Distance_To_Roadways']

    forest_df['Fire_Points_Plus_Roadways'] = forest_df['Horizontal_Distance_To_Fire_Points'] + forest_df['Horizontal_Distance_To_Roadways']
    forest_df['Fire_Points_Minus_Roadways'] = forest_df['Horizontal_Distance_To_Fire_Points'] - forest_df['Horizontal_Distance_To_Roadways']
    return forest_df


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    trees = ExtraTreesClassifier(n_estimators=200, criterion='entropy', max_depth=None, min_samples_leaf=1,
                                 random_state=0, n_jobs=N_JOBS)
    return Pipeline([("features", FunctionTransformer(add_features)), ("model", trees)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
