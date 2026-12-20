"""CES adapter: Kaggle kernel titericz/done-done-3 (E70, 01.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property,
scored by normalized Gini. The script's model re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of done-done-3.py.

  features — Hazard taken off (lines 21–22), T2_V10, T2_V7, T1_V13 and T1_V10 dropped
             (lines 23–31), every column label encoded over training and test rows
             together (lines 37–46), here fitted on every row at once, the training
             part first and the holdout after; a float matrix (lines 48–49). The Id
             column is the author's index (lines 18–19).
  model    — xgb.train with reg:linear, eta 0.01, min_child_weight 5, subsample 0.8,
             colsample_bytree 0.8, scale_pos_weight 1, max_depth 7 (lines 51–59), up to
             2000 rounds stopping after 4 on the first 5000 training rows in their order
             (lines 63–73), three times on Hazard (lines 74–81); then the rows reversed
             with log(Hazard), validated on the last 5000, seven times (lines 85–108).
             Each booster predicts with all its trees, as the author's model.predict
             does (no ntree_limit), and the ten predictions are summed (line 113).

The author calls xgb.train with the same parameters and data three and seven times; with
one seed these boosters are the same, and they are kept as ten calls, as written.
Not carried over: the submission file (lines 116–118); `columns` and `test_ind`
(lines 34–35) feed only that file.

The author sets no xgboost seed (0 by default); here the run's model seed, as `seed` of
all ten boosters. Today's libraries (20.10/7): reg:linear is still an alias of
reg:squarederror in xgboost 3.4.1, silent is no longer a parameter (it only silenced the
log) and is left out, trees are hist (the default of xgboost 3.4.1).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini (the competition's), predictions are the summed scores.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "titericz/done-done-3"
COMPETITION = "liberty-mutual-group-property-inspection-prediction"
TASK = "regression"
TARGET = "Hazard"
METRIC = "normalized_gini"
MSS_COLUMNS = ("T1_V2", "T1_V1", "T1_V11")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ["T2_V10", "T2_V7", "T1_V13", "T1_V10"]
OFFSET = 5000
NUM_ROUNDS = 2000
STOPPING = 4
# booster calls on the rows as given (Hazard), then on the rows reversed (log Hazard)
REPEATS = (3, 7)


class LabelEncodeAll(BaseEstimator, TransformerMixin):
    """Lines 18–49 over every row given: each column label encoded, as floats."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelEncodeAll":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        rows = np.array(X.drop(columns=["Id", *DROPPED]))
        for i in range(rows.shape[1]):
            rows[:, i] = LabelEncoder().fit_transform(list(rows[:, i]))
        return rows.astype(float)


class SummedEarlyStoppedXGB(RegressorMixin, BaseEstimator):
    """Lines 51–113: ten early-stopped boosters on two orders of the rows, summed."""

    def __init__(self, random_state: int = 0, max_depth: int = 7, min_child_weight: int = 5) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def _params(self) -> list[tuple[str, Any]]:
        return [("objective", "reg:linear"), ("eta", 0.01), ("min_child_weight", self.min_child_weight),
                ("subsample", 0.8), ("colsample_bytree", 0.8), ("scale_pos_weight", 1.0),
                ("max_depth", self.max_depth), ("seed", self.random_state), ("nthread", N_JOBS)]

    def fit(self, X: np.ndarray, y: Any) -> "SummedEarlyStoppedXGB":
        labels = np.asarray(y, dtype=float)
        views = ((X, labels), (X[::-1, :], np.log(labels[::-1])))
        self.boosters_ = []
        for (rows, target), times in zip(views, REPEATS):
            xgtrain = xgb.DMatrix(rows[OFFSET:, :], label=target[OFFSET:])
            xgval = xgb.DMatrix(rows[:OFFSET, :], label=target[:OFFSET])
            watchlist = [(xgtrain, "train"), (xgval, "val")]
            for _ in range(times):
                self.boosters_.append(xgb.train(self._params(), xgtrain, NUM_ROUNDS, watchlist,
                                                early_stopping_rounds=STOPPING, verbose_eval=False))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        xgtest = xgb.DMatrix(X)
        preds = self.boosters_[0].predict(xgtest)
        for booster in self.boosters_[1:]:
            preds = preds + booster.predict(xgtest)
        return preds


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", LabelEncodeAll()), ("model", SummedEarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    rows = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    n = len(train)
    model.fit(rows[:n], train[TARGET].to_numpy())
    predicted = model.predict(rows[n:])
    metric = normalized_gini(held[TARGET].to_numpy(), predicted)
    return RunResult(metric, held.index.to_numpy(), predicted)
