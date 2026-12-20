"""CES adapter: Kaggle kernel aaron95629/forest-cover-type-prediction (E70, 31.10.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook writes one
submission, from a CatBoost classifier (cell 29); that model is re-expressed here as an
imblearn Pipeline; the notebook is not executed. Cell numbers are those of
forest-cover-type-prediction.ipynb.

  union    — cells 0, 1 and 19, which the author runs on train and test concatenated
             (`data`, cell 0): the one-hot columns with exactly two values in the
             concatenation become the categories Wilderness_Area and Soil_Type
             (idxmax, the number after "_Area" / "_Type", categories sorted as strings);
             one-hot columns constant in the concatenation stay as they are (Soil_Type7
             and Soil_Type15 in this competition); Fire_Cut = LabelEncoder over
             qcut(Horizontal_Distance_To_Fire_Points, 5) of the concatenation. The step
             is given the rows it will predict (`unlabeled`, set by `run`) and computes
             on the training rows plus them, as the author does.
  outliers — training rows only (cell 20): Horizontal_Distance_To_Fire_Points outside
             [Q1 − 3·IQR, Q3 + 3·IQR] of the whole training table, then rows with
             Hillshade_Noon or Hillshade_9am zero, or Hillshade_3pm zero with Aspect > 133
             or Slope < 35; the test rows are kept whole.
  features — the nine sums and differences of cell 21 (Distance_To_Hydrology takes
             Horizontal_Distance_To_Roadways, as the author wrote it); one-hot of
             Wilderness_Area and Soil_Type over their categories, Aspect, Slope, Id and
             the two categories dropped (cell 23); training matrix as in cell 25.
  model    — CatBoostClassifier(depth 12, iterations 3000, learning_rate 0.1, silent)
             in the author's one-step make_pipeline, fitted on every kept training row
             (cell 29). The one-step pipeline only wraps the model and is left out.

The author sets no seed; CatBoost's default seed is 0, so his runs repeat. Here the run's
model seed is given as random_seed. Threads: CES_N_JOBS (the author's default, all cores).

Not carried over: imports of unused models (cell 0), the EDA, plots and tests (cells 2–17,
22), the commented-out cross-validation of a forest and of CatBoost (cells 26–28); the
submission file (cell 29). The sample submission read in cell 0 only supplies the test Id.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import FunctionTransformer, LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "aaron95629/forest-cover-type-prediction"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "-1"))


def author_categories(data: pd.DataFrame) -> pd.DataFrame:
    """Cells 1 and 19 on the concatenation of training and test rows."""
    data = data.copy()
    cat_col = [x for x in data.columns if len(data[x].unique()) == 2]
    data[cat_col] = data[cat_col].astype('category')
    cat_feature = list(data.select_dtypes(include='category').columns)
    wild_feature = cat_feature[0:4]
    soil_feature = cat_feature[4:]
    data[wild_feature] = data[wild_feature].astype(int)
    data[soil_feature] = data[soil_feature].astype(int)
    data['Wilderness_Area'] = data[wild_feature].idxmax(axis=1)
    data['Soil_Type'] = data[soil_feature].idxmax(axis=1)
    data['Soil_Type'] = data['Soil_Type'].str.split('_Type', expand=True)[1].astype('category')
    data['Wilderness_Area'] = data['Wilderness_Area'].str.split('_Area', expand=True)[1].astype('category')
    data.drop(wild_feature + soil_feature, axis=1, inplace=True)
    data['Fire_Cut'] = LabelEncoder().fit_transform(pd.qcut(data['Horizontal_Distance_To_Fire_Points'], q=5))
    return data


class Union(BaseEstimator, TransformerMixin):
    """Cells 0, 1, 19: computed on the training rows together with the rows to predict."""

    def __init__(self, unlabeled: pd.DataFrame | None = None) -> None:
        self.unlabeled = unlabeled

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Union":
        self.train_ = X
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        self.fit(X)
        return self._part(X, self.unlabeled, first=True)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._part(self.train_, X, first=False)

    @staticmethod
    def _part(train: pd.DataFrame, other: pd.DataFrame | None, first: bool) -> pd.DataFrame:
        data = pd.concat([train] if other is None else [train, other], axis=0).reset_index(drop=True)
        data = author_categories(data)
        part = data.iloc[: len(train)] if first else data.iloc[len(train):]
        return part.set_axis(train.index if first else other.index, axis=0)  # type: ignore[union-attr]


def detect_outlier(data: pd.DataFrame, feature: str) -> tuple[float, float, int]:
    """Cell 20."""
    lower_q = np.percentile(data[feature], 25)
    upper_q = np.percentile(data[feature], 75)
    IQR = upper_q - lower_q
    upper_limit = upper_q + IQR * 3
    lower_limit = lower_q - IQR * 3
    outlier_cnt = len(data.loc[(data[feature] > upper_limit) | (data[feature] < lower_limit)])
    return lower_limit, upper_limit, outlier_cnt


def drop_outliers(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Cell 20: training rows only; limits from the whole training table."""
    lower_limit, upper_limit, _ = detect_outlier(X, 'Horizontal_Distance_To_Fire_Points')
    fire = X['Horizontal_Distance_To_Fire_Points']
    X = X.loc[~((fire > upper_limit) | (fire < lower_limit))]
    outliers = (X['Hillshade_Noon'] == 0) | (X['Hillshade_9am'] == 0) | (
        (X['Hillshade_3pm'] == 0) & ((X['Aspect'] > 133) | (X['Slope'] < 35)))
    X = X.loc[~outliers]
    return X, y.loc[X.index]


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Cells 21 and 23."""
    data = data.copy()
    data['Distance_To_Hydrology'] = np.sqrt(data['Vertical_Distance_To_Hydrology'] ** 2 + data['Horizontal_Distance_To_Roadways'] ** 2)
    data['Road_Plus_Fire'] = data['Horizontal_Distance_To_Roadways'] + data['Horizontal_Distance_To_Fire_Points']
    data['Road_Minus_Fire'] = data['Horizontal_Distance_To_Roadways'] - data['Horizontal_Distance_To_Fire_Points']
    data['Ele_Plus_Hyd'] = data['Elevation'] + data['Vertical_Distance_To_Hydrology']
    data['Ele_Minus_Hyd'] = data['Elevation'] - data['Vertical_Distance_To_Hydrology']
    data['Hyd_Plus_Fire'] = data['Horizontal_Distance_To_Hydrology'] + data['Horizontal_Distance_To_Fire_Points']
    data['Hyd_Minus_Fire'] = data['Horizontal_Distance_To_Hydrology'] - data['Horizontal_Distance_To_Fire_Points']
    data['Hyd_Plus_Road'] = data['Horizontal_Distance_To_Hydrology'] + data['Horizontal_Distance_To_Roadways']
    data['Hyd_Minus_Road'] = data['Horizontal_Distance_To_Hydrology'] - data['Horizontal_Distance_To_Roadways']
    cat_dummies = pd.get_dummies(data[['Wilderness_Area', 'Soil_Type']], dtype=int)
    data = pd.concat([data, cat_dummies], axis=1)
    drop_col = ['Aspect', 'Wilderness_Area', 'Soil_Type', 'Id', 'Slope']
    return data.drop(drop_col, axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = CatBoostClassifier(depth=12, iterations=3000, learning_rate=0.1, logging_level='Silent',
                               random_seed=0, thread_count=N_JOBS)
    return Pipeline([
        ("union", Union()),
        ("outliers", FunctionSampler(func=drop_outliers, validate=False)),
        ("features", FunctionTransformer(add_features)),
        ("model", model),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params()
                              if k.endswith(("random_state", "random_seed"))}
    features = frame.drop(columns=[TARGET])
    held = features.loc[test]
    pipeline = pipeline.set_params(union__unlabeled=held, **seeded)
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = np.asarray(pipeline.predict(held)).reshape(-1)
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
