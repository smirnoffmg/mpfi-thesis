"""CES adapter: Kaggle kernel devinanzelmo/xgboost-benchmark-0-38019 (E70, 05.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property,
scored by normalized Gini. The author's script re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of xgboost-benchmark-0-38019.py.

  encode — Id is the index, not a feature (lines 19–20, index_col=0); Hazard is the
             target (lines 22–23). Every column whose value in the second training row
             is a str is label encoded on the training and test values together (lines
             29–38), then everything is cast to float (lines 40–41). Like the author,
             it is fitted on every row at once: the training part first, the holdout after.
  model    — two xgboost boosters (xgb.train, reg:linear, eta 0.01, min_child_weight 5,
             subsample 0.8, scale_pos_weight 1.0, max_depth 7, up to 2000 rounds; lines
             43–57): the first trained on the training rows after the first 5000 and
             stopped early after 5 rounds on those 5000 (lines 60–67), the second the same
             on the rows in reverse order (lines 71–79); the prediction is the sum of the
             two (line 83), as the author submits it.

Not transferred: the submission file (lines 86–88). The parameter "silent" is passed as
written; xgboost ignores it today. xgboost's seed is the library default 0 in the author's
run; here it is the run's model seed. Hand-typed choices (04.11 j, k): the parameters, the
5000-row early-stopping offset and 5 stopping rounds; the script says it is based on
Abhishek's Caterpillar benchmark.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini, predictions are the summed scores.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "devinanzelmo/xgboost-benchmark-0-38019"
COMPETITION = "liberty-mutual-group-property-inspection-prediction"
TASK = "regression"
TARGET = "Hazard"
METRIC = "normalized_gini"
MSS_COLUMNS = ("T1_V2", "T1_V1", "T1_V11")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "Id"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorLabelEncode(BaseEstimator, TransformerMixin):
    """Lines 29–41 over every row given at once (training part first, as the author's train)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorLabelEncode":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        data = np.array(X.drop(columns=[KEY], errors="ignore"))
        for i in range(data.shape[1]):
            if type(data[1, i]) is str:
                lbl = preprocessing.LabelEncoder()
                lbl.fit(list(data[:, i]))
                data[:, i] = lbl.transform(data[:, i])
        return data.astype(float)


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


class TwoWayEarlyStoppedXGB(RegressorMixin, BaseEstimator):
    """Lines 43–83: two boosters stopped early on the first and on the last `offset` rows."""

    def __init__(self, eta: float = 0.01, min_child_weight: float = 5, subsample: float = 0.8,
                 max_depth: int = 7, offset: int = 5000, num_rounds: int = 2000,
                 early_stopping_rounds: int = 5, random_state: int = 0) -> None:
        self.eta = eta
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.max_depth = max_depth
        self.offset = offset
        self.num_rounds = num_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def _params(self) -> list[tuple[str, Any]]:
        params: dict[str, Any] = {}
        params["objective"] = "reg:linear"
        params["eta"] = self.eta
        params["min_child_weight"] = self.min_child_weight
        params["subsample"] = self.subsample
        params["scale_pos_weight"] = 1.0
        params["silent"] = 1
        params["max_depth"] = self.max_depth
        params["seed"] = self.random_state
        params["nthread"] = N_JOBS
        return list(params.items())

    def _train(self, X: np.ndarray, y: np.ndarray) -> xgb.Booster:
        xgtrain = xgb.DMatrix(X[self.offset:, :], label=y[self.offset:])
        xgval = xgb.DMatrix(X[:self.offset, :], label=y[:self.offset])
        watchlist = [(xgtrain, 'train'), (xgval, 'val')]
        return xgb.train(self._params(), xgtrain, self.num_rounds, watchlist,
                         early_stopping_rounds=self.early_stopping_rounds, verbose_eval=False)

    def fit(self, X: np.ndarray, y: Any) -> "TwoWayEarlyStoppedXGB":
        X, y = np.asarray(X), np.asarray(y)
        self.boosters_ = [self._train(X, y), self._train(X[::-1, :], y[::-1])]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        xgtest = xgb.DMatrix(np.asarray(X))
        preds1, preds2 = (booster.predict(xgtest) for booster in self.boosters_)
        return preds1 + preds2


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorLabelEncode()), ("model", TwoWayEarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):])
    metric = normalized_gini(held[TARGET].to_numpy(), predicted)
    return RunResult(float(metric), held.index.to_numpy(), predicted)
