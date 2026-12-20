"""CES adapter: Kaggle kernel ramarlina/test-test (E70, 06.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property,
scored by normalized Gini. The script's XGBoost benchmark (Devin's "xgboost benchmark
0.38019", itself after Abhishek's Caterpillar benchmark) re-expressed as a scikit-learn
Pipeline; the script is not executed. Line numbers are those of original/test-test.py.

  encode — every column (numeric ones too) label encoded by a LabelEncoder fitted on the
           training rows and the predicted rows together (lines 26–40), then cast to
           float. Like the author's train/test lists, it sees every row at once: the
           training part first, the holdout after.
  model  — two xgb.train boosters (reg:linear, eta 0.01, min_child_weight 5, subsample
           0.8, colsample_bytree 0.8, scale_pos_weight 1, silent 1, max_depth 5, up to
           2000 rounds; lines 42–57) on log(Hazard) (line 22). The first holds out the
           first 5000 training rows for early stopping after 5 rounds (lines 55–67); the
           second reverses the rows of the feature matrix but not the labels (line 72,
           `labels[::-1]` is never assigned), so its rows and labels are misaligned, and
           holds out the first 5000 reversed rows (lines 71–79). Prediction is the sum
           of both boosters' predictions (line 83), in log units: Gini needs only ranks.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost 3 predicts with every tree it built, the 5 rounds past the best one included.
xgboost's default seed (0) is replaced by the run seed; nthread is CES_N_JOBS.

Not carried over: the submission file (lines 85–88).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), normalized
Gini of the summed predictions against Hazard.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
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

NAME = "ramarlina/test-test"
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


class LabelEncodeAll(BaseEstimator, TransformerMixin):
    """Lines 26–40: one LabelEncoder per column over every row it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelEncodeAll":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        values = np.array(X.drop(columns=[KEY], errors="ignore"))
        for i in range(values.shape[1]):
            lbl = preprocessing.LabelEncoder()
            lbl.fit(list(values[:, i]))
            values[:, i] = lbl.transform(values[:, i])
        return values.astype(float)


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


class TwoWayXGB(RegressorMixin, BaseEstimator):
    """Lines 42–83: two early-stopped boosters, the second on reversed rows, summed."""

    def __init__(self, offset: int = 5000, num_rounds: int = 2000, eta: float = 0.01,
                 min_child_weight: float = 5, max_depth: int = 5, random_state: int = 0) -> None:
        self.offset = offset
        self.num_rounds = num_rounds
        self.eta = eta
        self.min_child_weight = min_child_weight
        self.max_depth = max_depth
        self.random_state = random_state

    def _params(self) -> list[tuple[str, Any]]:
        params: dict[str, Any] = {}
        params["objective"] = "reg:linear"
        params["eta"] = self.eta
        params["min_child_weight"] = self.min_child_weight
        params["subsample"] = 0.8
        params["colsample_bytree"] = 0.8
        params["scale_pos_weight"] = 1.0
        params["silent"] = 1
        params["max_depth"] = self.max_depth
        params["nthread"] = N_JOBS
        params["seed"] = self.random_state
        return list(params.items())

    def _train(self, train: np.ndarray, labels: np.ndarray) -> xgb.Booster:
        offset = self.offset
        xgtrain = xgb.DMatrix(train[offset:, :], label=labels[offset:])
        xgval = xgb.DMatrix(train[:offset, :], label=labels[:offset])
        watchlist = [(xgtrain, 'train'), (xgval, 'val')]
        return xgb.train(self._params(), xgtrain, self.num_rounds, watchlist,
                         early_stopping_rounds=5, verbose_eval=False)

    def fit(self, X: np.ndarray, y: Any) -> "TwoWayXGB":
        labels = np.log(np.asarray(y, dtype=float))
        self.models_ = [self._train(X, labels), self._train(X[::-1, :], labels)]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        xgtest = xgb.DMatrix(X)
        preds1, preds2 = (m.predict(xgtest) for m in self.models_)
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
    return Pipeline([("encode", LabelEncodeAll()), ("model", TwoWayXGB())])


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
