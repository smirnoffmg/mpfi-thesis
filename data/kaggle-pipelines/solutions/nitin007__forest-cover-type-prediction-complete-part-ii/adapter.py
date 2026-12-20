"""CES adapter: Kaggle kernel nitin007/forest-cover-type-prediction-complete-part-ii (E70, 05.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's only
submission (cells 21–24, XGBoost) re-expressed as a scikit-learn Pipeline; the notebook
is not executed. Cell numbers are those of forest-cover-type-prediction-complete-part-ii.ipynb.

  columns — Soil_Type7, Soil_Type15, Soil_Type8, Soil_Type25 and Id dropped (cell 3:
            `iloc[:, 1:]` drops the first column, which is Id in our frame); the
            remaining columns keep their order (cells 5–7 concatenate the first ten and
            the rest back in the same order, as a bare matrix).
  model   — XGBClassifier(n_estimators 641, learning_rate 0.2, max_depth 10, gamma 0.5,
            reg_alpha 0.05, reg_lambda 0.35, max_delta_step 1, subsample 0.83,
            colsample_bytree 0.6) fitted on 70 % of the training rows,
            train_test_split(test_size 0.3, random_state 123), early stopping after 100
            rounds on merror of the other 30 % (cells 21–22), and predicting the test
            rows (cell 23).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost takes early stopping and the metric on the estimator, not in fit; it needs the
classes as 0–6, so they are encoded before fit and decoded after predict (the old
xgboost encoded them itself); predict is today's, which stops at the best iteration of
early stopping (user decision 05.11 (s): current versions only, no imitation of an
older default such as predicting with every fitted tree).
`silent=1` is a parameter today's xgboost ignores and is left out. The library default
seed of the booster (0) is replaced by the run seed; the split seed 123 stays the author's.

Not carried over, because the submission does not use them: the random-forest grid
search on an unseeded 70 % split (cells 9–11), the forest refitted on all rows whose
prediction is commented out (cell 12), its learning curve (cells 14–15), the randomized
search for XGBoost that is constructed but never fitted (cells 17–20), the printed
accuracy of cell 22 and the submission file (cell 24).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nitin007/forest-cover-type-prediction-complete-part-ii"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
# The booster is built inside the wrapper's fit; mpfi moves these by name (PPS).
MODEL_PARAMS = ("max_depth", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ["Soil_Type7", "Soil_Type15", "Soil_Type8", "Soil_Type25", "Id"]
XGB_PARAMS = {"n_estimators": 641, "gamma": 0.5, "reg_alpha": 0.05, "reg_lambda": 0.35,
              "max_delta_step": 1, "subsample": 0.83, "colsample_bytree": 0.6}


def drop_columns(X: pd.DataFrame) -> np.ndarray:
    """Cells 3, 5–7."""
    return np.asarray(X.drop(columns=DROPPED))


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """Cells 21–23: the booster stops early on a fixed 30 % of the rows it is given."""

    def __init__(self, max_depth: int = 10, learning_rate: float = 0.2, valid_seed: int = 123,
                 random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "EarlyStoppedXGB":
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        x_data, x_test_data, y_data, y_test_data = train_test_split(
            X, np.asarray(y), test_size=0.3, random_state=self.valid_seed
        )
        self.model_ = XGBClassifier(
            max_depth=self.max_depth, learning_rate=self.learning_rate, random_state=self.random_state,
            n_jobs=N_JOBS, early_stopping_rounds=100, eval_metric="merror", **XGB_PARAMS
        )
        self.model_.fit(x_data, self.encoder_.transform(y_data),
                        eval_set=[(x_test_data, self.encoder_.transform(y_test_data))], verbose=False)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.encoder_.inverse_transform(self.model_.predict(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("columns", FunctionTransformer(drop_columns)), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
