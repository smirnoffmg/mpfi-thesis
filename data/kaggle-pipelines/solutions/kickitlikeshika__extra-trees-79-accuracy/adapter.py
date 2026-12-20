"""CES adapter: Kaggle kernel kickitlikeshika/extra-trees-79-accuracy (E70, 04.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of extra-trees-79-accuracy.ipynb.

  features — Id dropped (cell 3), then the author's row-wise features in his column
             order (cells 17–28): Distance_To_Hydrology, Horizontal_distance,
             average_hillshade, Aspect_hillshade, slope_hillshade, Elevation replaced by
             floor(Elevation / 50) in place (cell 20, before EHDtH reads it), EHDtH,
             Distanse_to_Hydrolody, Hydro_Fire_1/2, Hydro_Road_1/2, Fire_Road_1/2. The
             author computes them on train and test concatenated (cell 5); every one is a
             formula of its own row, so the concatenation changes nothing.
  scale    — RobustScaler fitted on the training rows, applied to both (cell 35).
  model    — ExtraTreesClassifier(n_estimators=400), otherwise library defaults, fitted
             on every training row (cell 43), which is what the submission (cell 44)
             predicts with.

The author sets no seed for the trees; the run's model seed goes to random_state
(01.11 a). The column drop of cell 9 (Soil_Type7, Soil_Type15) acts on df_train after
all_data was built from it (cell 5), and every later step reads all_data, so the two
columns reach the model; kept that way. The constants of the features (/50, 0.2, /255)
are typed in by the author.

Not carried over: the input-file listing (cell 0), EDA and plots (cells 6–14, 29, 36,
37), the unused list num_labels (cell 30), the commented-out outlier clipping (cell 33),
the 90/10 validation split, the fit on its 90 % and the printed accuracy and
cross-validation on its 10 % (cells 39–42; the submission refits on all rows), the
submission file (cell 44).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kickitlikeshika/extra-trees-79-accuracy"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Cells 3 and 17–28."""
    all_data = data.drop(columns=['Id'])
    a = all_data['Horizontal_Distance_To_Hydrology']
    b = all_data['Vertical_Distance_To_Hydrology']
    all_data['Distance_To_Hydrology'] = np.sqrt(np.power(a, 2) + np.power(b, 2))
    all_data['Horizontal_distance'] = (all_data['Horizontal_Distance_To_Hydrology'] +
                                       all_data['Horizontal_Distance_To_Roadways'] +
                                       all_data['Horizontal_Distance_To_Fire_Points']) / 3
    all_data['average_hillshade'] = (all_data['Hillshade_3pm'] +
                                     all_data['Hillshade_Noon'] +
                                     all_data['Hillshade_9am']) / 3
    all_data['Aspect_hillshade'] = (all_data['Aspect'] * all_data['Hillshade_9am']) / 255
    all_data['slope_hillshade'] = (all_data['Slope'] * all_data['Hillshade_Noon']) / 255
    all_data['Elevation'] = [math.floor(v / 50.0) for v in all_data['Elevation']]
    all_data['EHDtH'] = all_data['Elevation'] - all_data['Horizontal_Distance_To_Hydrology'] * 0.2
    all_data['Distanse_to_Hydrolody'] = (all_data['Horizontal_Distance_To_Hydrology'] ** 2 +
                                         all_data['Vertical_Distance_To_Hydrology'] ** 2) ** 0.5
    all_data['Hydro_Fire_1'] = (all_data['Horizontal_Distance_To_Hydrology'] +
                                all_data['Horizontal_Distance_To_Fire_Points'])
    all_data['Hydro_Fire_2'] = abs(all_data['Horizontal_Distance_To_Hydrology'] -
                                   all_data['Horizontal_Distance_To_Fire_Points'])
    all_data['Hydro_Road_1'] = abs(all_data['Horizontal_Distance_To_Hydrology'] +
                                   all_data['Horizontal_Distance_To_Roadways'])
    all_data['Hydro_Road_2'] = abs(all_data['Horizontal_Distance_To_Hydrology'] -
                                   all_data['Horizontal_Distance_To_Roadways'])
    all_data['Fire_Road_1'] = abs(all_data['Horizontal_Distance_To_Fire_Points'] +
                                  all_data['Horizontal_Distance_To_Roadways'])
    all_data['Fire_Road_2'] = abs(all_data['Horizontal_Distance_To_Fire_Points'] -
                                  all_data['Horizontal_Distance_To_Roadways'])
    return all_data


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
        ("features", FunctionTransformer(add_features)),
        ("scale", RobustScaler()),
        ("model", ExtraTreesClassifier(n_estimators=400, random_state=0, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
