"""CES adapter: Kaggle kernel leela2299/eda-feature-engineering-classification (E70, 03.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of eda-feature-engineering-classification.ipynb.

  features — fixed transforms of training and test rows alike: Slope → sqrt(1 + Slope)
             (cells 16–17); dist_hydr = sqrt(1 + sqrt(V² + H²)) of the vertical and the
             raw horizontal distance to hydrology (cells 20, 23);
             Horizontal_Distance_To_Hydrology → sqrt(1 + x) (cell 26);
             Horizontal_Distance_To_Fire_Points → log(1 + x) (cell 51).
             StandardScaler fitted on the training rows' ten columns after Id and
             dist_hydr, and applied to both (cells 53–60); Id dropped (cells 61–62); the
             three sums Soil_Type38 + Soil_Type39, Soil_Type38 + Wilderness_Area1,
             Soil_Type39 + Wilderness_Area1 (cell 67). Column order is the author's:
             the competition's columns, dist_hydr, then the three sums.
  model    — RandomForestClassifier() with the library defaults, fitted on every
             training row (cell 81), which the author names as his final model.

The author seeds no forest; here the run's model seed is given to it (decision 01.11 a).
The three sums were chosen by reading correlations the notebook prints (cell 66); they
are fixed formulas of the input columns, no target enters them.

Not carried over: the EDA and plots (cells 3–15, 18–19, 21–22, 24–25, 27–50, 57, 63–66,
69), the 75/25 validation split and the six validation models whose accuracies are only
plotted (cells 70, 72–80), the submission file (cell 82).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "leela2299/eda-feature-engineering-classification"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
SCALED = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
          "Horizontal_Distance_To_Roadways", "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
          "Horizontal_Distance_To_Fire_Points", "dist_hydr"]


def _transform(data: pd.DataFrame) -> pd.DataFrame:
    """Cells 16–17, 20, 23, 26, 51."""
    data = data.copy()
    data['Slope'] = np.sqrt(data.Slope + 1)
    data['dist_hydr'] = np.sqrt(data['Vertical_Distance_To_Hydrology']**2 + data['Horizontal_Distance_To_Hydrology']**2)
    data['dist_hydr'] = np.sqrt(1 + data['dist_hydr'])
    data['Horizontal_Distance_To_Hydrology'] = np.sqrt(1 + data.Horizontal_Distance_To_Hydrology)
    data['Horizontal_Distance_To_Fire_Points'] = np.log(1 + data.Horizontal_Distance_To_Fire_Points)
    return data


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 16–67: the scaler is fitted on the training rows (cell 56)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.scaler_ = StandardScaler().fit(_transform(X)[SCALED])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = _transform(X)
        data[SCALED] = self.scaler_.transform(data[SCALED])
        data = data.drop(columns=['Id'])
        data['soil_type38,39'] = data['Soil_Type38'] + data['Soil_Type39']
        data['soil_38_Wilde_area_1'] = data['Soil_Type38'] + data['Wilderness_Area1']
        data['soil_39_Wilde_area_1'] = data['Soil_Type39'] + data['Wilderness_Area1']
        return data


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()),
                     ("model", RandomForestClassifier(random_state=0, n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
