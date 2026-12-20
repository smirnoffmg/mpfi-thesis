"""CES adapter: Kaggle kernel nehabhandari1/forest-prediction-final (E70, 26.10.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook grid-searches
a logistic regression, a random forest, XGBoost and extra trees and writes one
submission (cells 67–74), from the extra trees the last search chose. That model is
re-expressed here as an imblearn Pipeline; the notebook is not executed. Cell numbers
are those of forest-prediction-final.ipynb.

  outliers — training rows whose Horizontal_Distance_To_Fire_Points lies outside
             (Q1 − 3·IQR, Q3 + 3·IQR) of the training table are dropped, strict
             inequalities (cells 16, 20, 49); the test rows are kept whole.
  features — the nine sums and differences of elevation and distances, added to
             training and test rows alike (cells 50–51); Id dropped (cell 52).
  model    — ExtraTreesClassifier(500 trees, entropy, random_state 0) chosen by
             GridSearchCV over min_samples_leaf {1, 4, 7} × max_depth {34, 38, 32},
             5-fold, accuracy, on the kept training rows (cell 65), and refitted on
             them (cell 67). The author's one-step Pipeline around the trees only
             renames the grid's parameters and is left out. The search is part of the
             model, as with the Optuna study of artem2121/molecules: the submission
             takes whatever it chooses.

The author seeds the trees (0), so his runs repeat; here the run's model seed replaces
it, and the search's folds (unshuffled) do not depend on it.

Not carried over: the EDA and plots (cells 7–14, 17, 23–47), the logistic regression,
random forest and XGBoost searches and their cross-validation (cells 54–63) and the
cross-validation of the chosen trees (cell 66), whose results the submission does not
use; the submission file (cells 68–74).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nehabhandari1/forest-prediction-final"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
OUTLIER_COLUMN = "Horizontal_Distance_To_Fire_Points"
GRID = {"min_samples_leaf": [1, 4, 7], "max_depth": [34, 38, 32]}


def drop_outliers(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Cells 16 and 20: limits from the quartiles of the table being trained on."""
    first, third = np.percentile(X[OUTLIER_COLUMN], 25), np.percentile(X[OUTLIER_COLUMN], 75)
    iqr = third - first
    kept = (X[OUTLIER_COLUMN] > first - 3 * iqr) & (X[OUTLIER_COLUMN] < third + 3 * iqr)
    return X.loc[kept], y.loc[kept]


def add_feature(data: pd.DataFrame) -> pd.DataFrame:
    """Cells 50–52."""
    data = data.copy()
    data['Ele_minus_VDtHyd'] = data.Elevation-data.Vertical_Distance_To_Hydrology
    data['Ele_plus_VDtHyd'] = data.Elevation+data.Vertical_Distance_To_Hydrology
    data['Distanse_to_Hydrolody'] = (data['Horizontal_Distance_To_Hydrology']**2+data['Vertical_Distance_To_Hydrology']**2)**0.5
    data['Hydro_plus_Fire'] = data['Horizontal_Distance_To_Hydrology']+data['Horizontal_Distance_To_Fire_Points']
    data['Hydro_minus_Fire'] = data['Horizontal_Distance_To_Hydrology']-data['Horizontal_Distance_To_Fire_Points']
    data['Hydro_plus_Road'] = data['Horizontal_Distance_To_Hydrology']+data['Horizontal_Distance_To_Roadways']
    data['Hydro_minus_Road'] = data['Horizontal_Distance_To_Hydrology']-data['Horizontal_Distance_To_Roadways']
    data['Fire_plus_Road'] = data['Horizontal_Distance_To_Fire_Points']+data['Horizontal_Distance_To_Roadways']
    data['Fire_minus_Road'] = data['Horizontal_Distance_To_Fire_Points']-data['Horizontal_Distance_To_Roadways']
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
    trees = ExtraTreesClassifier(n_estimators=500, random_state=0, criterion='entropy', n_jobs=N_JOBS)
    return Pipeline([
        ("outliers", FunctionSampler(func=drop_outliers, validate=False)),
        ("features", FunctionTransformer(add_feature)),
        ("model", GridSearchCV(trees, GRID, cv=5, refit=True)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
