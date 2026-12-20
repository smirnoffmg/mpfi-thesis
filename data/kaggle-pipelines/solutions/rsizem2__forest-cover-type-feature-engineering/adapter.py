"""CES adapter: Kaggle kernel rsizem2/forest-cover-type-feature-engineering (E70, 03.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's last
submission (features_submission, cell 36; 21.10/1) re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  features — the author's feature code, kept as written and applied to each table on its
             own, as the author does to train and test (every step is row by row):
             misc_features (cells 11–12): float columns to float64, the log of the road
             distance and fifteen sums, differences and products of elevation and the
             distances, gaps filled with 0, then integer and float columns downcast;
             categorical_encoding (cells 16–17): the forty Soil_Type columns folded into
             one ordinal Soil_Type; Climatic_Zone and Geologic_Zone, the first and the
             second digit of the soil's ELU code (cells 14, 19–23); Surface_Cover and
             Rock_Size from the soil description (cells 25–29); eleven soil and
             wilderness interactions, gaps filled with 0 (cells 31–32); the forty
             original Soil_Type columns dropped (cell 34); Id and the target left out of
             the features (cell 36). The column order is the author's, which matters:
             each split draws 14 of the columns by position.
  model    — train_model (cell 7): StratifiedKFold(12, shuffle, random_state RANDOM_SEED
             0) over the training rows; in each fold an ExtraTreesClassifier(n_estimators
             118, min_samples_split 2, max_features 14, random_state 0) fitted on the
             other eleven folds; the test prediction is the argmax of the summed
             predict_proba of the twelve forests. The target is label encoded 0–6 (cell 5)
             and decoded back (cell 36). The run's model seed goes to the folds and to the
             forests, both of which the author seeds with RANDOM_SEED.

The ELU codes (cell 14) and the surface-cover and rock-size groups (cells 25, 28) are
facts the author typed in from the dataset's documentation (covtype.info, the USDA soil
reference), not from any data or label; they are kept as constants of the features step.
A row with no soil type (Soil_Type 0) has no ELU code and raises KeyError, as the
author's lambda does; on the competition's data every row has one soil type.

Not carried over: the baseline submission on the raw columns (cells 8–9; the last
submission replaces it, 21.10/1), the out-of-fold accuracy, timings and the 0.5 s sleep
per fold of train_model (printing only), unused imports (cell 3).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rsizem2/forest-cover-type-feature-engineering"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
# The twelve forests are built inside fit, out of mpfi's reach; these settings reach all of them.
MODEL_PARAMS = ("n_estimators", "max_features")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

ELU_CODE = {
    1: 2702, 2: 2703, 3: 2704, 4: 2705, 5: 2706, 6: 2717, 7: 3501, 8: 3502, 9: 4201,
    10: 4703, 11: 4704, 12: 4744, 13: 4758, 14: 5101, 15: 5151, 16: 6101, 17: 6102,
    18: 6731, 19: 7101, 20: 7102, 21: 7103, 22: 7201, 23: 7202, 24: 7700, 25: 7701,
    26: 7702, 27: 7709, 28: 7710, 29: 7745, 30: 7746, 31: 7755, 32: 7756, 33: 7757,
    34: 7790, 35: 8703, 36: 8707, 37: 8708, 38: 8771, 39: 8772, 40: 8776,
}
SOIL_FEATURES = [f"Soil_Type{i}" for i in range(1, 41)]


def _misc_features(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    for col, dtype in df.dtypes.items():
        if dtype.name.startswith('float'):
            df[col] = df[col].astype('float64')
    df['Horizontal_Distance_To_Roadways_Log'] = [math.log(v + 1) for v in df['Horizontal_Distance_To_Roadways']]
    df['Water Elevation'] = df['Elevation'] - df['Vertical_Distance_To_Hydrology']
    df['Hydro_Fire_1'] = df['Horizontal_Distance_To_Hydrology'] + df['Horizontal_Distance_To_Fire_Points']
    df['Hydro_Fire_2'] = abs(df['Horizontal_Distance_To_Hydrology'] - df['Horizontal_Distance_To_Fire_Points'])
    df['Hydro_Road_1'] = abs(df['Horizontal_Distance_To_Hydrology'] + df['Horizontal_Distance_To_Roadways'])
    df['Hydro_Road_2'] = abs(df['Horizontal_Distance_To_Hydrology'] - df['Horizontal_Distance_To_Roadways'])
    df['Fire_Road_1'] = abs(df['Horizontal_Distance_To_Fire_Points'] + df['Horizontal_Distance_To_Roadways'])
    df['Fire_Road_2'] = abs(df['Horizontal_Distance_To_Fire_Points'] - df['Horizontal_Distance_To_Roadways'])
    df['EHiElv'] = df['Horizontal_Distance_To_Roadways'] * df['Elevation']
    df['EVDtH'] = df.Elevation - df.Vertical_Distance_To_Hydrology
    df['EHDtH'] = df.Elevation - df.Horizontal_Distance_To_Hydrology * 0.2
    df['Elev_3Horiz'] = df['Elevation'] + df['Horizontal_Distance_To_Roadways'] + df['Horizontal_Distance_To_Fire_Points'] + df['Horizontal_Distance_To_Hydrology']
    df['Elev_Road_1'] = df['Elevation'] + df['Horizontal_Distance_To_Roadways']
    df['Elev_Road_2'] = df['Elevation'] - df['Horizontal_Distance_To_Roadways']
    df['Elev_Fire_1'] = df['Elevation'] + df['Horizontal_Distance_To_Fire_Points']
    df['Elev_Fire_2'] = df['Elevation'] - df['Horizontal_Distance_To_Fire_Points']
    df.fillna(0, inplace=True)
    for col, dtype in df.dtypes.items():
        if dtype.name.startswith('int'):
            df[col] = pd.to_numeric(df[col], downcast='integer')
        elif dtype.name.startswith('float'):
            df[col] = pd.to_numeric(df[col], downcast='float')
    return df


def _categorical_encoding(input_df: pd.DataFrame) -> pd.DataFrame:
    data = input_df.copy()
    data['Soil_Type'] = 0
    for i in range(1, 41):
        data['Soil_Type'] += i * data[f'Soil_Type{i}']
    return data


def _climatic_zone(input_df: pd.DataFrame) -> pd.DataFrame:
    df = input_df.copy()
    df['Climatic_Zone'] = input_df['Soil_Type'].apply(lambda x: int(str(ELU_CODE[x])[0]))
    return df


def _geologic_zone(input_df: pd.DataFrame) -> pd.DataFrame:
    df = input_df.copy()
    df['Geologic_Zone'] = input_df['Soil_Type'].apply(lambda x: int(str(ELU_CODE[x])[1]))
    return df


def _surface_cover(input_df: pd.DataFrame) -> pd.DataFrame:
    no_desc = [7, 8, 14, 15, 16, 17, 19, 20, 21, 23, 35]
    stony = [6, 12]
    very_stony = [2, 9, 18, 26]
    extremely_stony = [1, 22, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40]
    rubbly = [3, 4, 5, 10, 11, 13]
    surface_cover = {i: 0 for i in no_desc}
    surface_cover.update({i: 1 for i in stony})
    surface_cover.update({i: 2 for i in very_stony})
    surface_cover.update({i: 3 for i in extremely_stony})
    surface_cover.update({i: 4 for i in rubbly})
    df = input_df.copy()
    df['Surface_Cover'] = input_df['Soil_Type'].apply(lambda x: surface_cover[x])
    return df


def _rock_size(input_df: pd.DataFrame) -> pd.DataFrame:
    no_desc = [7, 8, 14, 15, 16, 17, 19, 20, 21, 23, 35]
    stones = [1, 2, 6, 9, 12, 18, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40]
    boulders = [22]
    rubble = [3, 4, 5, 10, 11, 13]
    rock_size = {i: 0 for i in no_desc}
    rock_size.update({i: 1 for i in stones})
    rock_size.update({i: 2 for i in boulders})
    rock_size.update({i: 3 for i in rubble})
    df = input_df.copy()
    df['Rock_Size'] = input_df['Soil_Type'].apply(lambda x: rock_size[x])
    return df


def _soiltype_interactions(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    df['Soil_12_32'] = df['Soil_Type32'] + df['Soil_Type12']
    df['Soil_Type23_22_32_33'] = df['Soil_Type23'] + df['Soil_Type22'] + df['Soil_Type32'] + df['Soil_Type33']
    df['Soil29_Area1'] = df['Soil_Type29'] + df['Wilderness_Area1']
    df['Soil3_Area4'] = df['Wilderness_Area4'] + df['Soil_Type3']
    df['Climate_Area2'] = df['Wilderness_Area2'] * df['Climatic_Zone']
    df['Climate_Area4'] = df['Wilderness_Area4'] * df['Climatic_Zone']
    df['Rock_Area1'] = df['Wilderness_Area1'] * df['Rock_Size']
    df['Rock_Area3'] = df['Wilderness_Area3'] * df['Rock_Size']
    df['Surface_Area1'] = df['Wilderness_Area1'] * df['Surface_Cover']
    df['Surface_Area2'] = df['Wilderness_Area2'] * df['Surface_Cover']
    df['Surface_Area4'] = df['Wilderness_Area4'] * df['Surface_Cover']
    df.fillna(0, inplace=True)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 11–34 and the feature list of cell 36."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _misc_features(X)
        df = _categorical_encoding(df)
        df = _climatic_zone(df)
        df = _geologic_zone(df)
        df = _surface_cover(df)
        df = _rock_size(df)
        df = _soiltype_interactions(df)
        df = df.drop(columns=SOIL_FEATURES)
        return df[[x for x in df.columns if x not in ['Id', 'Cover_Type']]]


class FoldExtraTrees(ClassifierMixin, BaseEstimator):
    """Cell 7: one ExtraTrees per stratified fold, test probabilities summed over the folds."""

    def __init__(self, n_splits: int = 12, n_estimators: int = 118, min_samples_split: int = 2,
                 max_features: int = 14, random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.n_estimators = n_estimators
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldExtraTrees":
        self.encoder_ = LabelEncoder()
        y_temp = pd.Series(self.encoder_.fit_transform(np.asarray(y)), index=X.index)
        self.classes_ = self.encoder_.classes_
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.models_ = []
        for train_idx, _ in skf.split(X, y_temp):
            model = ExtraTreesClassifier(
                n_estimators=self.n_estimators,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                random_state=self.random_state,
                n_jobs=N_JOBS,
            )
            model.fit(X.iloc[train_idx], y_temp.iloc[train_idx])
            self.models_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        test_preds = np.zeros((X.shape[0], len(self.classes_)))
        for model in self.models_:
            test_preds += model.predict_proba(X)
        return test_preds

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.encoder_.inverse_transform(np.argmax(self.predict_proba(X), axis=1))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldExtraTrees())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = accuracy_score(frame.loc[test, TARGET], predicted)
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
