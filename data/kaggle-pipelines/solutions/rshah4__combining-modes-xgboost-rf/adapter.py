"""CES adapter: Kaggle kernel rshah4/combining-modes-xgboost-rf (E70, 03.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property.
The script's model re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of combining-modes-xgboost-rf.py.

  encode — training and test rows together without Id and Hazard (lines 17–24), turned
           into one object matrix; every column, numeric ones too, coded by a
           LabelEncoder fitted on the values of all those rows, then cast to float
           (lines 29–37). Fitted on every row at once, training part first, as in `run`.
  model  — the sum of three predictions (lines 90–91):
           a RandomForestRegressor chosen by GridSearchCV over n_estimators 15 and 25
           with the library's default folds and score, refitted on all training rows
           (lines 39–49);
           two xgboost boosters (xgb.train; reg:linear, eta 0.01, min_child_weight 5,
           subsample 0.8, colsample_bytree 0.8, scale_pos_weight 1, max_depth 7, up to
           100 rounds), each stopping after 5 rounds without gain on 5000 held-back
           rows: the first 5000 training rows for the first booster (lines 51–76), the
           first 5000 of the reversed rows, i.e. the last 5000, for the second
           (lines 78–88). Both predict with the library's default iteration range.

Not carried over: the printing of the grid search's best parameters and score
(lines 45–48), the submission file (lines 92–94).

Seeds (decision 01.11/a): the author's forest has no random_state, so here it takes the
run's model seed; the boosters take the library's default seed 0 in the script, here the
model seed (0 at the author's seed). The grid search's folds are unshuffled.

Today's libraries (20.10/7), the same as the E71 check gives the original:
`sklearn.grid_search` is `sklearn.model_selection`, whose GridSearchCV defaults to five
folds (three in the author's scikit-learn); xgboost 3.4.1 takes the parameter list as
written, `silent` is an unused parameter and `reg:linear` is the name of
`reg:squarederror`; trees are xgboost 3's default (hist).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini (the competition's), predictions are the summed hazard scores.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rshah4/combining-modes-xgboost-rf"
COMPETITION = "liberty-mutual-group-property-inspection-prediction"
TASK = "regression"
TARGET = "Hazard"
METRIC = "normalized_gini"
MSS_COLUMNS = ("T1_V2", "T1_V1", "T1_V11")  # 20.10/4
# The forest and boosters are built in fit, out of reach; mpfi moves these by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 17–37 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=["Id"])
        values = np.array(df)
        for i in range(values.shape[1]):
            lbl = preprocessing.LabelEncoder()
            lbl.fit(list(values[:, i]))
            values[:, i] = lbl.transform(values[:, i])
        return pd.DataFrame(values.astype(float), columns=df.columns, index=df.index)


def _normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    def gini(actual: np.ndarray, pred: np.ndarray) -> float:
        rows = np.asarray(np.c_[actual, pred, np.arange(len(actual))], dtype=float)
        rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
        total = rows[:, 0].cumsum().sum() / rows[:, 0].sum()
        return float((total - (len(actual) + 1) / 2) / len(actual))

    return gini(y, p) / gini(y, y)


class ForestAndBoosters(RegressorMixin, BaseEstimator):
    """Lines 39–91: a grid-searched forest plus two early-stopped boosters, summed."""

    def __init__(self, max_depth: int = 7, min_child_weight: int = 5, num_rounds: int = 100,
                 offset: int = 5000, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.num_rounds = num_rounds
        self.offset = offset
        self.random_state = random_state

    def _params(self) -> list[tuple[str, Any]]:
        params: dict[str, Any] = {}
        params["objective"] = "reg:linear"
        params["eta"] = 0.01
        params["min_child_weight"] = self.min_child_weight
        params["subsample"] = 0.8
        params["colsample_bytree"] = 0.8
        params["scale_pos_weight"] = 1.0
        params["silent"] = 1
        params["max_depth"] = self.max_depth
        params["seed"] = self.random_state
        params["nthread"] = N_JOBS
        return list(params.items())

    def _booster(self, train: np.ndarray, labels: np.ndarray) -> xgb.Booster:
        offset = self.offset
        xgtrain = xgb.DMatrix(train[offset:, :], label=labels[offset:])
        xgval = xgb.DMatrix(train[:offset, :], label=labels[:offset])
        watchlist = [(xgtrain, 'train'), (xgval, 'val')]
        return xgb.train(self._params(), xgtrain, self.num_rounds, watchlist,
                         early_stopping_rounds=5, verbose_eval=False)

    def fit(self, X: pd.DataFrame, y: Any) -> "ForestAndBoosters":
        train = np.asarray(X, dtype=float)
        labels = np.asarray(y)
        param_grid = {'n_estimators': [15, 25]}
        forest = RandomForestRegressor(random_state=self.random_state, n_jobs=N_JOBS)
        self.forest_ = GridSearchCV(forest, param_grid).fit(train, labels)
        self.booster1_ = self._booster(train, labels)
        self.booster2_ = self._booster(train[::-1, :], labels[::-1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test = np.asarray(X, dtype=float)
        predsrf = self.forest_.predict(test)
        xgtest = xgb.DMatrix(test)
        return self.booster1_.predict(xgtest) + self.booster2_.predict(xgtest) + predsrf


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncode()), ("model", ForestAndBoosters())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    metric = _normalized_gini(held[TARGET].to_numpy(), predicted)
    return RunResult(metric, held.index.to_numpy(), predicted)
