"""CES adapter: Kaggle kernel jianyu/my-first-submission (E70, 05.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The author's script
re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers are
those of my-first-submission.py.

  fill     — preprocess() (lines 13–25), applied to each table apart (lines 74–75): a
             RandomForestRegressor() with the library defaults is fitted on the rows of
             the table whose Hillshade_3pm is not 0, on every other column but Id, and
             its rounded predictions replace the zeros. On the training table "every
             other column" includes the target Cover_Type (the author's column list
             only drops Hillshade_3pm and Id); on the test table, which has no target,
             the regressor is fitted on that table's own rows. Here likewise: the
             training part with its target when fitting, the holdout alone when
             predicting.
  features — feature_engineering() (lines 29–61): nine sums and differences of
             elevation and distances, Soil and Wilderness_Area as the index of their
             one-hot columns; get_features() (lines 63–67) keeps 21 columns.
  model    — ExtraTreesClassifier(max_features 0.3, 500 trees) (line 108), fitted on
             every training row (line 109) and predicting the test rows (lines 113–117;
             the author's chunks of 10000 rows only bound memory, the prediction is
             row-wise).

The author seeds neither regressor nor the trees; here the run's model seed is given
to all three (01.11 a). Under pandas 3 Copy-on-Write the author's chained assignment
on line 24 (`data.Hillshade_3pm.loc[...] = ...`) writes nothing; it is written as one
.loc assignment, in the original's E71 run too (20.10/7).

Not carried over: the printed chunk count and progress (lines 93, 106, 111, 124) and
the submission file (lines 121–122).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jianyu/my-first-submission"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def get_features() -> list[str]:
    return ['Elevation','Aspect','Slope','Horizontal_Distance_To_Hydrology','Vertical_Distance_To_Hydrology',
    'Horizontal_Distance_To_Roadways','Hillshade_9am','Hillshade_Noon','Hillshade_3pm','Horizontal_Distance_To_Fire_Points',
    'Ele_minus_VDtHyd','Ele_plus_VDtHyd','Distanse_to_Hydrolody','Hydro_plus_Fire','Hydro_minus_Fire','Hydro_plus_Road',
    'Hydro_minus_Road','Fire_plus_Road','Fire_minus_Road','Soil','Wilderness_Area']


class OwnHillshadeFill(BaseEstimator, TransformerMixin):
    """Lines 13–25: the regressor is fitted on the very table it fills."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnHillshadeFill":
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        if y is None:
            return self.transform(X)
        # The training table, as the author reads it, carries its target as the last column.
        return self._fill(X.assign(**{TARGET: np.asarray(y)})).drop(columns=[TARGET])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._fill(X)

    def _fill(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()
        feature_cols_for_filling_missing = [col for col in data.columns if col not in ['Hillshade_3pm', 'Id']]
        X_train = data[feature_cols_for_filling_missing][data.Hillshade_3pm != 0]
        y_train = data['Hillshade_3pm'][data.Hillshade_3pm != 0]
        X_test = data[feature_cols_for_filling_missing][data.Hillshade_3pm == 0]
        rfg = RandomForestRegressor(random_state=self.random_state, n_jobs=N_JOBS)
        rfg.fit(X_train, y_train)
        rfg.n_jobs = 1  # a sum over trees on threads differs in the last bit between runs
        data.loc[data.Hillshade_3pm == 0, 'Hillshade_3pm'] = np.around(rfg.predict(X_test))
        return data


def feature_engineering(data2: pd.DataFrame) -> pd.DataFrame:
    data = data2.copy()
    data['Ele_minus_VDtHyd'] = data.Elevation-data.Vertical_Distance_To_Hydrology
    data['Ele_plus_VDtHyd'] = data.Elevation+data.Vertical_Distance_To_Hydrology
    data['Distanse_to_Hydrolody'] = (data['Horizontal_Distance_To_Hydrology']**2+data['Vertical_Distance_To_Hydrology']**2)**0.5
    data['Hydro_plus_Fire'] = data['Horizontal_Distance_To_Hydrology']+data['Horizontal_Distance_To_Fire_Points']
    data['Hydro_minus_Fire'] = data['Horizontal_Distance_To_Hydrology']-data['Horizontal_Distance_To_Fire_Points']
    data['Hydro_plus_Road'] = data['Horizontal_Distance_To_Hydrology']+data['Horizontal_Distance_To_Roadways']
    data['Hydro_minus_Road'] = data['Horizontal_Distance_To_Hydrology']-data['Horizontal_Distance_To_Roadways']
    data['Fire_plus_Road'] = data['Horizontal_Distance_To_Fire_Points']+data['Horizontal_Distance_To_Roadways']
    data['Fire_minus_Road'] = data['Horizontal_Distance_To_Fire_Points']-data['Horizontal_Distance_To_Roadways']
    data['Soil'] = 0
    for i in range(1, 41):
        data['Soil'] = data['Soil']+i*data['Soil_Type'+str(i)]
    data['Wilderness_Area'] = 0
    for i in range(1, 5):
        data['Wilderness_Area'] = data['Wilderness_Area']+i*data['Wilderness_Area'+str(i)]
    return data[get_features()]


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
        ("fill", OwnHillshadeFill()),
        ("features", FunctionTransformer(feature_engineering)),
        ("model", ExtraTreesClassifier(max_features=0.3, n_estimators=500, random_state=0, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    # The trees predict on one thread: ces_runner.adapter.load patches every forest so.
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
